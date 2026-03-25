# -*- coding: utf-8 -*-
"""
실시간 버스 잔여좌석 예측 - GRU / LSTM 통합 학습 코드
(첫 번째 도착 예정 차량 vehId1만 사용한 정차 이벤트 기반 버전)
"""

import os
import glob
import zipfile
import random

import numpy as np
import pandas as pd
import holidays
import tensorflow as tf

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout, Masking
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================================================
# 0. 재현성
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================================
# 1. 설정
# =========================================================
ZIP_PATH = "data.zip"
EXTRACT_DIR = "data_unzipped"

TOTAL_SEATS = 45
SEQ_LEN = 8
EPOCHS = 50
BATCH_SIZE = 64
TOLERANCE = 3

# 정차 이벤트 추정용 설정
MAX_EVENT_GAP_MIN = 20          # 같은 차량-같은 정류소 관측을 하나의 이벤트로 묶는 최대 간격
PASS_WINDOW_MIN = 30            # 다음 정류소로 넘어갔는지 확인할 최대 시간 창
ETA_NEAR_THRESHOLD_SEC = 120    # 도착 임박 기준
MAX_VALID_ETA_SEC = 3600

USE_COLS = [
    "stId",          # 정류소 고유 ID
    "arsId",         # 정류소 번호
    "busRouteId",    # 노선 ID
    "mkTm",          # 제공시각
    "staOrd",        # 정류소 순번
    "vehId1",        # 첫번째 도착예정 버스 ID
    "exps1",         # 첫번째 도착예정 시간(초)
    "arrmsg1",       # 첫번째 도착메시지
    "reride_Num1",   # 현재 재차 인원
    "full1",         # 만차 여부
]

# 이벤트 기준 시퀀스는 "같은 노선-같은 정류소" 단위로 구성
FLOW_KEYS = ["busRouteId", "stId", "arsId"]
TARGET_COL = "next_remaining_seat"

FEATURE_COLS = [
    "route_enc",
    "stid_enc",
    "arsid_enc",
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "dayofweek",
    "is_weekend",
    "is_holiday",
    "is_peak",
    "month_sin", "month_cos",
    "day_sin", "day_cos",
    "hour_sin", "hour_cos",
    "minute_sin", "minute_cos",
    "dow_sin", "dow_cos",
    "obs_count",
    "min_eta",
    "near_arrival_flag",
    "passed_to_next_stop_flag",
    "event_confidence",
]

# =========================================================
# 2. 유틸 함수
# =========================================================
def to_int(series, fill_value=0):
    return pd.to_numeric(series, errors="coerce").fillna(fill_value).astype(int)

def to_float(series, fill_value=np.nan):
    return pd.to_numeric(series, errors="coerce").fillna(fill_value)

def cyclical_encode(series, max_value):
    angle = 2 * np.pi * series / max_value
    return np.sin(angle), np.cos(angle)

def load_and_merge_csv_from_zip(zip_path, extract_dir, use_cols):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ZIP 파일이 없습니다: {zip_path}")

    os.makedirs(extract_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    print("압축 해제 완료")

    csv_files = glob.glob(os.path.join(extract_dir, "**", "*.csv"), recursive=True)
    print("CSV 파일 개수:", len(csv_files))

    if len(csv_files) == 0:
        raise ValueError("data.zip 안에 CSV 파일이 없습니다.")

    df_list = []
    for file in csv_files:
        try:
            temp_df = pd.read_csv(file, usecols=use_cols, low_memory=False)
            df_list.append(temp_df)
            print(f"로드 성공: {file}, shape={temp_df.shape}")
        except Exception as e:
            print(f"에러 파일: {file}, 이유: {e}")

    if len(df_list) == 0:
        raise ValueError("읽을 수 있는 CSV가 하나도 없습니다. USE_COLS를 확인하세요.")

    df = pd.concat(df_list, ignore_index=True)
    print("전체 데이터 shape:", df.shape)
    return df

def normalize_arrmsg(text):
    if pd.isna(text):
        return ""
    return str(text).strip()

def is_near_arrival_msg(msg):
    msg = normalize_arrmsg(msg)
    keywords = ["곧 도착", "출발대기", "도착", "전", "잠시후"]
    return int(any(k in msg for k in keywords))

def preprocess_raw_snapshot(df):
    # 타입 정리
    for c in ["stId", "arsId", "busRouteId", "staOrd", "vehId1", "reride_Num1"]:
        df[c] = to_int(df[c], fill_value=0)

    df["exps1"] = pd.to_numeric(df["exps1"], errors="coerce")
    df["mkTm"] = pd.to_datetime(df["mkTm"], errors="coerce")

    df["full1"] = df["full1"].astype(str).str.strip()
    df["full_flag"] = df["full1"].isin(["1", "Y", "y", "True", "true"]).astype(int)

    df["arrmsg1"] = df["arrmsg1"].apply(normalize_arrmsg)

    # 1차 클리닝
    df = df[df["mkTm"].notna()].copy()
    df = df[df["stId"] > 0].copy()
    df = df[df["arsId"] > 0].copy()
    df = df[df["busRouteId"] > 0].copy()
    df = df[df["staOrd"] > 0].copy()
    df = df[df["vehId1"] > 0].copy()   # 첫번째 도착 차량만 사용

    df["exps1"] = df["exps1"].where((df["exps1"] >= 0) & (df["exps1"] <= MAX_VALID_ETA_SEC), np.nan)

    # 잔여 좌석 계산
    df["remaining_seat"] = (TOTAL_SEATS - df["reride_Num1"]).clip(lower=0, upper=TOTAL_SEATS)
    df.loc[df["full_flag"] == 1, "remaining_seat"] = 0

    # 중복 제거
    df = df.drop_duplicates(
        subset=["busRouteId", "stId", "arsId", "vehId1", "mkTm", "reride_Num1", "full_flag", "exps1"]
    ).copy()

    df = df.sort_values(["busRouteId", "vehId1", "mkTm", "staOrd"]).reset_index(drop=True)
    print("원본 스냅샷 클리닝 후 shape:", df.shape)

    return df

def split_snapshot_runs(snapshot_df, max_gap_min=20):
    """
    같은 busRouteId + vehId1 + stId + arsId 안에서
    시간 간격이 너무 길면 다른 이벤트(run)로 분리
    """
    df = snapshot_df.copy()
    df = df.sort_values(["busRouteId", "vehId1", "stId", "arsId", "mkTm"]).reset_index(drop=True)

    run_ids = []
    current_run = 0

    for _, g in df.groupby(["busRouteId", "vehId1", "stId", "arsId"], sort=False):
        g = g.sort_values("mkTm")
        prev_t = None
        local_run_ids = []

        for t in g["mkTm"]:
            if prev_t is None:
                current_run += 1
            else:
                gap_min = (t - prev_t).total_seconds() / 60.0
                if gap_min > max_gap_min:
                    current_run += 1
            local_run_ids.append(current_run)
            prev_t = t

        run_ids.extend(local_run_ids)

    df["event_run_id"] = run_ids
    return df

def build_stop_event_dataset(snapshot_df):
    """
    첫번째 도착 차량(vehId1)만 사용하여 정차 이벤트 후보 생성
    """
    df = split_snapshot_runs(snapshot_df, max_gap_min=MAX_EVENT_GAP_MIN)

    # 같은 차량-같은 정류소-event_run 단위로 묶기
    agg_df = (
        df.groupby(
            ["busRouteId", "vehId1", "stId", "arsId", "staOrd", "event_run_id"],
            as_index=False
        )
        .agg(
            first_seen=("mkTm", "min"),
            last_seen=("mkTm", "max"),
            min_eta=("exps1", "min"),
            mean_eta=("exps1", "mean"),
            last_reride=("reride_Num1", "last"),
            max_full_flag=("full_flag", "max"),
            obs_count=("mkTm", "count"),
            near_arrival_msg_flag=("arrmsg1", lambda s: int(any(is_near_arrival_msg(x) for x in s))),
        )
    )

    agg_df["remaining_seat"] = (TOTAL_SEATS - agg_df["last_reride"]).clip(lower=0, upper=TOTAL_SEATS)
    agg_df.loc[agg_df["max_full_flag"] == 1, "remaining_seat"] = 0

    # 차량 단위로 다음 정류소 관측 확인
    agg_df = agg_df.sort_values(["busRouteId", "vehId1", "first_seen", "staOrd"]).reset_index(drop=True)

    event_rows = []

    for (route_id, veh_id), g in agg_df.groupby(["busRouteId", "vehId1"], sort=False):
        g = g.sort_values(["first_seen", "staOrd"]).reset_index(drop=True)

        next_sta = g["staOrd"].shift(-1)
        next_first_seen = g["first_seen"].shift(-1)

        passed_flag = (
            next_sta.notna()
            & (next_sta > g["staOrd"])
            & (
                (next_first_seen - g["last_seen"]).dt.total_seconds()
                <= PASS_WINDOW_MIN * 60
            )
        ).astype(int)

        g["passed_to_next_stop_flag"] = passed_flag
        g["near_eta_flag"] = ((g["min_eta"].notna()) & (g["min_eta"] <= ETA_NEAR_THRESHOLD_SEC)).astype(int)

        # confidence 점수
        g["event_confidence"] = (
            g["near_arrival_msg_flag"]
            + g["near_eta_flag"]
            + g["passed_to_next_stop_flag"]
        )

        # 최소 2점 이상만 이벤트로 인정
        g = g[g["event_confidence"] >= 2].copy()

        if len(g) == 0:
            continue

        # 이벤트 시각 추정
        estimated_event_time = []
        for _, row in g.iterrows():
            if pd.notna(row["min_eta"]):
                event_time = row["last_seen"] + pd.to_timedelta(min(row["min_eta"], ETA_NEAR_THRESHOLD_SEC), unit="s")
            else:
                event_time = row["last_seen"]
            estimated_event_time.append(event_time)

        g["event_time"] = estimated_event_time
        g["near_arrival_flag"] = ((g["near_arrival_msg_flag"] == 1) | (g["near_eta_flag"] == 1)).astype(int)

        event_rows.append(g)

    if len(event_rows) == 0:
        raise ValueError("정차 이벤트가 하나도 생성되지 않았습니다. 조건을 완화해 보세요.")

    event_df = pd.concat(event_rows, ignore_index=True)

    # 날짜/시간 파생
    event_df["date"] = event_df["event_time"].dt.date
    event_df["year"] = event_df["event_time"].dt.year
    event_df["month"] = event_df["event_time"].dt.month
    event_df["day"] = event_df["event_time"].dt.day
    event_df["hour"] = event_df["event_time"].dt.hour
    event_df["minute"] = event_df["event_time"].dt.minute
    event_df["dayofweek"] = event_df["event_time"].dt.dayofweek

    event_df["is_weekend"] = (event_df["dayofweek"] >= 5).astype(int)

    years = sorted(event_df["year"].dropna().unique().tolist())
    kr_holidays = holidays.KR(years=years)
    event_df["is_holiday"] = event_df["date"].apply(lambda d: 1 if d in kr_holidays else 0)

    event_df["month_sin"], event_df["month_cos"] = cyclical_encode(event_df["month"], 12)
    event_df["day_sin"], event_df["day_cos"] = cyclical_encode(event_df["day"], 31)
    event_df["hour_sin"], event_df["hour_cos"] = cyclical_encode(event_df["hour"], 24)
    event_df["minute_sin"], event_df["minute_cos"] = cyclical_encode(event_df["minute"], 60)
    event_df["dow_sin"], event_df["dow_cos"] = cyclical_encode(event_df["dayofweek"], 7)

    event_df["is_peak"] = (
        ((event_df["hour"] >= 7) & (event_df["hour"] <= 9)) |
        ((event_df["hour"] >= 17) & (event_df["hour"] <= 20))
    ).astype(int)

    # 같은 정류소에서 "다음 정차 이벤트"를 타깃으로 생성
    event_df = event_df.sort_values(FLOW_KEYS + ["event_time"]).copy()
    event_df["next_remaining_seat"] = event_df.groupby(FLOW_KEYS)["remaining_seat"].shift(-1)
    event_df["next_time"] = event_df.groupby(FLOW_KEYS)["event_time"].shift(-1)
    event_df["time_to_next_sec"] = (event_df["next_time"] - event_df["event_time"]).dt.total_seconds()

    event_df = event_df[
        event_df["next_remaining_seat"].notna()
        & (event_df["time_to_next_sec"] > 0)
        & (event_df["time_to_next_sec"] <= 6 * 3600)
    ].copy()

    event_df["next_remaining_seat"] = event_df["next_remaining_seat"].clip(0, TOTAL_SEATS)

    # 인코딩
    route_le = LabelEncoder()
    stid_le = LabelEncoder()
    arsid_le = LabelEncoder()

    event_df["route_enc"] = route_le.fit_transform(event_df["busRouteId"].astype(str))
    event_df["stid_enc"] = stid_le.fit_transform(event_df["stId"].astype(str))
    event_df["arsid_enc"] = arsid_le.fit_transform(event_df["arsId"].astype(str))

    # feature 정리
    for c in FEATURE_COLS:
        event_df[c] = pd.to_numeric(event_df[c], errors="coerce")

    event_df[FEATURE_COLS] = event_df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    event_df[FEATURE_COLS] = event_df[FEATURE_COLS].fillna(0)

    print("정차 이벤트 데이터셋 shape:", event_df.shape)

    return event_df, route_le, stid_le, arsid_le

def make_sequence_dataset(data, flow_keys, feature_cols, target_col, seq_len=8):
    X_list = []
    y_list = []
    meta_list = []

    data = data.sort_values(flow_keys + ["event_time"]).copy()

    for _, g in data.groupby(flow_keys):
        g = g.sort_values("event_time").reset_index(drop=True)

        feature_array = g[feature_cols].values.astype(np.float32)
        target_array = g[target_col].values.astype(np.float32)

        for i in range(len(g)):
            start_idx = max(0, i - seq_len + 1)
            seq_x = feature_array[start_idx:i + 1]

            if len(seq_x) < seq_len:
                pad_len = seq_len - len(seq_x)
                pad = np.zeros((pad_len, feature_array.shape[1]), dtype=np.float32)
                seq_x = np.vstack([pad, seq_x])

            X_list.append(seq_x)
            y_list.append(target_array[i])

            meta_list.append({
                "busRouteId": g.loc[i, "busRouteId"],
                "stId": g.loc[i, "stId"],
                "arsId": g.loc[i, "arsId"],
                "vehId1_event_source": g.loc[i, "vehId1"],
                "current_time": g.loc[i, "event_time"],
                "next_time": g.loc[i, "next_time"],
                "obs_count": g.loc[i, "obs_count"],
                "event_confidence": g.loc[i, "event_confidence"],
                "target_next_remaining_seat": g.loc[i, target_col],
            })

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    meta_df = pd.DataFrame(meta_list)

    return X, y, meta_df

def split_and_scale(X, y, meta_df):
    meta_df = meta_df.reset_index(drop=True)
    order = np.argsort(pd.to_datetime(meta_df["current_time"]).values)

    X = X[order]
    y = y[order]
    meta_df = meta_df.iloc[order].reset_index(drop=True)

    split_idx = int(len(X) * 0.8)

    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_test = X[split_idx:]
    y_test = y[split_idx:]

    meta_train = meta_df.iloc[:split_idx].copy()
    meta_test = meta_df.iloc[split_idx:].copy()

    print("train:", X_train.shape, y_train.shape)
    print("test :", X_test.shape, y_test.shape)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("train/test 분할 결과가 비었습니다. 데이터 수를 확인하세요.")

    num_features = X_train.shape[2]

    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, num_features)
    X_test_2d = X_test.reshape(-1, num_features)

    X_train_scaled = scaler.fit_transform(X_train_2d).reshape(X_train.shape)
    X_test_scaled = scaler.transform(X_test_2d).reshape(X_test.shape)

    return (
        X_train_scaled, y_train,
        X_test_scaled, y_test,
        meta_train, meta_test,
        scaler, num_features
    )

def build_gru_model(seq_len, num_features):
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(seq_len, num_features)),
        GRU(64, return_sequences=True),
        Dropout(0.2),
        GRU(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

def build_lstm_model(seq_len, num_features):
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(seq_len, num_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

def evaluate_with_tolerance(y_true, y_pred, tolerance=3):
    abs_error = np.abs(y_true - y_pred)
    correct = abs_error <= tolerance
    accuracy = np.mean(correct)

    result = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
        "tolerance_accuracy": accuracy,
        "correct_count": int(correct.sum()),
        "total_count": int(len(correct)),
        "abs_error_mean": float(np.mean(abs_error)),
        "abs_error_median": float(np.median(abs_error)),
        "abs_error_max": float(np.max(abs_error)),
        "tolerance_detail": {t: float(np.mean(abs_error <= t)) for t in [1, 2, 3, 5, 10]},
    }
    return result

def train_and_evaluate_model(
    model_name,
    model,
    X_train, y_train,
    X_test, y_test,
    meta_test
):
    print("\n" + "=" * 60)
    print(f"{model_name} 모델 학습 시작")
    print("=" * 60)

    model.summary()

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        filepath=f"best_{model_name.lower()}_model.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    pred = model.predict(X_test).reshape(-1)
    pred = np.clip(pred, 0, TOTAL_SEATS)

    metrics = evaluate_with_tolerance(y_test, pred, tolerance=TOLERANCE)

    print("=" * 60)
    print(f"{model_name} Test MAE  : {metrics['mae']:.4f}")
    print(f"{model_name} Test RMSE : {metrics['rmse']:.4f}")
    print(f"{model_name} Test R2   : {metrics['r2']:.4f}")
    print(f"Tolerance (±{TOLERANCE}) Accuracy : {metrics['tolerance_accuracy']:.4f}")
    print("=" * 60)

    pred_df = meta_test.copy()
    pred_df["y_true_next_remaining_seat"] = y_test
    pred_df["y_pred_next_remaining_seat"] = pred
    pred_df["y_pred_round"] = np.rint(pred).astype(int).clip(0, TOTAL_SEATS)

    pred_df.to_csv(
        f"{model_name.lower()}_stop_event_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    model.save(f"{model_name.lower()}_stop_event_model.keras")

    print("\n예측 샘플:")
    print(pred_df.head(20))

    return history, pred_df, metrics

# =========================================================
# 3. 데이터 로드 및 전처리
# =========================================================
raw_df = load_and_merge_csv_from_zip(ZIP_PATH, EXTRACT_DIR, USE_COLS)
snapshot_df = preprocess_raw_snapshot(raw_df)

# 스냅샷 저장
snapshot_df.to_csv("bus_first_arrival_snapshot_cleaned.csv", index=False, encoding="utf-8-sig")

# 정차 이벤트 데이터 생성
event_df, route_le, stid_le, arsid_le = build_stop_event_dataset(snapshot_df)
event_df.to_csv("bus_stop_event_dataset.csv", index=False, encoding="utf-8-sig")

# =========================================================
# 4. 시퀀스 데이터 생성
# =========================================================
X, y, meta_df = make_sequence_dataset(
    data=event_df,
    flow_keys=FLOW_KEYS,
    feature_cols=FEATURE_COLS,
    target_col=TARGET_COL,
    seq_len=SEQ_LEN
)

print("=" * 60)
print("시퀀스 X shape:", X.shape)
print("타깃 y shape:", y.shape)
print("메타 shape:", meta_df.shape)
print("=" * 60)

if len(X) == 0:
    raise ValueError("생성된 시퀀스가 없습니다. 이벤트 생성 조건을 확인하세요.")

# =========================================================
# 5. train/test 분할 및 스케일링
# =========================================================
(
    X_train_scaled, y_train,
    X_test_scaled, y_test,
    meta_train, meta_test,
    scaler, num_features
) = split_and_scale(X, y, meta_df)

# =========================================================
# 6. GRU 학습 / 평가
# =========================================================
gru_model = build_gru_model(SEQ_LEN, num_features)
gru_history, gru_pred_df, gru_metrics = train_and_evaluate_model(
    model_name="GRU",
    model=gru_model,
    X_train=X_train_scaled,
    y_train=y_train,
    X_test=X_test_scaled,
    y_test=y_test,
    meta_test=meta_test
)

# =========================================================
# 7. LSTM 학습 / 평가
# =========================================================
lstm_model = build_lstm_model(SEQ_LEN, num_features)
lstm_history, lstm_pred_df, lstm_metrics = train_and_evaluate_model(
    model_name="LSTM",
    model=lstm_model,
    X_train=X_train_scaled,
    y_train=y_train,
    X_test=X_test_scaled,
    y_test=y_test,
    meta_test=meta_test
)

# =========================================================
# 8. 비교
# =========================================================
compare_df = pd.DataFrame([
    {
        "model": "GRU",
        "MAE": gru_metrics["mae"],
        "RMSE": gru_metrics["rmse"],
        "R2": gru_metrics["r2"],
        f"ACC_±{TOLERANCE}": gru_metrics["tolerance_accuracy"],
    },
    {
        "model": "LSTM",
        "MAE": lstm_metrics["mae"],
        "RMSE": lstm_metrics["rmse"],
        "R2": lstm_metrics["r2"],
        f"ACC_±{TOLERANCE}": lstm_metrics["tolerance_accuracy"],
    }
])

print("\n모델 비교 결과")
print(compare_df)

compare_df.to_csv("model_comparison_summary.csv", index=False, encoding="utf-8-sig")