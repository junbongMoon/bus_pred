# -*- coding: utf-8 -*-
"""
실시간 버스 잔여좌석 예측 - GRU / LSTM 통합 학습 코드
- 공통 전처리 1회 수행
- GRU, LSTM 각각 학습/평가/저장
- 중복 import / 중복 전처리 / 변수 overwrite 제거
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

USE_COLS = [
    "stId",          # 정류소 고유 ID
    "arsId",         # 정류소 번호
    "busRouteId",    # 노선 ID
    "mkTm",          # 제공시각
    "reride_Num1",   # 현재 재차 인원
    "full1",         # 만차 여부
]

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
]

# =========================================================
# 2. 유틸 함수
# =========================================================
def to_int(series, fill_value=0):
    return pd.to_numeric(series, errors="coerce").fillna(fill_value).astype(int)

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

def preprocess_dataframe(df):
    # 타입 정리
    for c in ["stId", "arsId", "busRouteId", "reride_Num1"]:
        df[c] = to_int(df[c], fill_value=0)

    df["mkTm"] = pd.to_datetime(df["mkTm"], errors="coerce")
    df["full1"] = df["full1"].astype(str).str.strip()
    df["full_flag"] = df["full1"].isin(["1", "Y", "y", "True", "true"]).astype(int)

    # 1차 클리닝
    df = df[df["mkTm"].notna()].copy()
    df = df[df["stId"] > 0].copy()
    df = df[df["arsId"] > 0].copy()
    df = df[df["busRouteId"] > 0].copy()

    # 잔여 좌석 계산
    df["remaining_seat"] = (TOTAL_SEATS - df["reride_Num1"]).clip(lower=0, upper=TOTAL_SEATS)
    df.loc[df["full_flag"] == 1, "remaining_seat"] = 0

    # 중복 제거
    df = df.drop_duplicates(
        subset=["stId", "arsId", "busRouteId", "mkTm", "reride_Num1", "full_flag"]
    ).copy()

    df = df.sort_values(["busRouteId", "stId", "arsId", "mkTm"]).reset_index(drop=True)
    print("1차 클리닝 후 shape:", df.shape)

    # 날짜/시간 파생 변수
    df["date"] = df["mkTm"].dt.date
    df["year"] = df["mkTm"].dt.year
    df["month"] = df["mkTm"].dt.month
    df["day"] = df["mkTm"].dt.day
    df["hour"] = df["mkTm"].dt.hour
    df["minute"] = df["mkTm"].dt.minute
    df["dayofweek"] = df["mkTm"].dt.dayofweek

    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    years = sorted(df["year"].dropna().unique().tolist())
    kr_holidays = holidays.KR(years=years)
    df["is_holiday"] = df["date"].apply(lambda d: 1 if d in kr_holidays else 0)

    df["month_sin"], df["month_cos"] = cyclical_encode(df["month"], 12)
    df["day_sin"], df["day_cos"] = cyclical_encode(df["day"], 31)
    df["hour_sin"], df["hour_cos"] = cyclical_encode(df["hour"], 24)
    df["minute_sin"], df["minute_cos"] = cyclical_encode(df["minute"], 60)
    df["dow_sin"], df["dow_cos"] = cyclical_encode(df["dayofweek"], 7)

    df["is_peak"] = (
        ((df["hour"] >= 7) & (df["hour"] <= 9)) |
        ((df["hour"] >= 17) & (df["hour"] <= 20))
    ).astype(int)

    # 다음 시점 타깃 생성
    df = df.sort_values(FLOW_KEYS + ["mkTm"]).copy()
    df["next_remaining_seat"] = df.groupby(FLOW_KEYS)["remaining_seat"].shift(-1)
    df["next_time"] = df.groupby(FLOW_KEYS)["mkTm"].shift(-1)
    df["time_to_next_sec"] = (df["next_time"] - df["mkTm"]).dt.total_seconds()

    df = df[
        df["next_remaining_seat"].notna()
        & (df["time_to_next_sec"] > 0)
        & (df["time_to_next_sec"] <= 3600)
    ].copy()

    df["next_remaining_seat"] = df["next_remaining_seat"].clip(0, TOTAL_SEATS)

    print("next target 생성 후 shape:", df.shape)

    # 범주형 인코딩
    route_le = LabelEncoder()
    stid_le = LabelEncoder()
    arsid_le = LabelEncoder()

    df["route_enc"] = route_le.fit_transform(df["busRouteId"].astype(str))
    df["stid_enc"] = stid_le.fit_transform(df["stId"].astype(str))
    df["arsid_enc"] = arsid_le.fit_transform(df["arsId"].astype(str))

    # feature 정리
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)

    return df, route_le, stid_le, arsid_le

def make_sequence_dataset(data, flow_keys, feature_cols, target_col, seq_len=8):
    X_list = []
    y_list = []
    meta_list = []

    data = data.sort_values(flow_keys + ["mkTm"]).copy()

    for _, g in data.groupby(flow_keys):
        g = g.sort_values("mkTm").reset_index(drop=True)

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
                "current_time": g.loc[i, "mkTm"],
                "next_time": g.loc[i, "next_time"],
                "is_weekend": g.loc[i, "is_weekend"],
                "is_holiday": g.loc[i, "is_holiday"],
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
    meta_test,
    dataset_df,
    scaler,
    route_le, stid_le, arsid_le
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
    print(f"정답 개수: {metrics['correct_count']} / 전체: {metrics['total_count']}")
    print("=" * 60)

    print("오차 평균:", metrics["abs_error_mean"])
    print("오차 중앙값:", metrics["abs_error_median"])
    print("최대 오차:", metrics["abs_error_max"])

    for t, acc in metrics["tolerance_detail"].items():
        print(f"±{t} 정확도: {acc:.4f}")

    pred_df = meta_test.copy()
    pred_df["y_true_next_remaining_seat"] = y_test
    pred_df["y_pred_next_remaining_seat"] = pred
    pred_df["y_pred_round"] = np.rint(pred).astype(int).clip(0, TOTAL_SEATS)

    pred_df.to_csv(
        f"{model_name.lower()}_calendar_route_station_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    model.save(f"{model_name.lower()}_calendar_route_station_model.keras")

    print("\n저장 완료:")
    print(f"- {model_name.lower()}_calendar_route_station_predictions.csv")
    print(f"- {model_name.lower()}_calendar_route_station_model.keras")
    print("\n예측 샘플:")
    print(pred_df.head(20))

    return history, pred_df, metrics

# =========================================================
# 3. 데이터 로드 및 전처리
# =========================================================
raw_df = load_and_merge_csv_from_zip(ZIP_PATH, EXTRACT_DIR, USE_COLS)
df, route_le, stid_le, arsid_le = preprocess_dataframe(raw_df)

# 전처리 결과 저장
df.to_csv("bus_calendar_route_station_dataset.csv", index=False, encoding="utf-8-sig")

# =========================================================
# 4. 시퀀스 데이터 생성
# =========================================================
X, y, meta_df = make_sequence_dataset(
    data=df,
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
    raise ValueError("생성된 시퀀스가 없습니다. 데이터량 또는 전처리 조건을 확인하세요.")

# =========================================================
# 5. train/test 분할 및 스케일링
# =========================================================
(
    X_train_scaled, y_train,
    X_test_scaled, y_test,
    meta_train, meta_test,
    scaler, num_features
) = split_and_scale(X, y, meta_df)

# 공통 데이터 저장
np.save("X_train_calendar_route_station.npy", X_train_scaled)
np.save("X_test_calendar_route_station.npy", X_test_scaled)
np.save("y_train_calendar_route_station.npy", y_train)
np.save("y_test_calendar_route_station.npy", y_test)

try:
    import joblib
    joblib.dump(scaler, "calendar_route_station_scaler.pkl")
    joblib.dump(route_le, "route_label_encoder.pkl")
    joblib.dump(stid_le, "stid_label_encoder.pkl")
    joblib.dump(arsid_le, "arsid_label_encoder.pkl")
except Exception as e:
    print("joblib 저장 생략:", e)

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
    meta_test=meta_test,
    dataset_df=df,
    scaler=scaler,
    route_le=route_le,
    stid_le=stid_le,
    arsid_le=arsid_le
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
    meta_test=meta_test,
    dataset_df=df,
    scaler=scaler,
    route_le=route_le,
    stid_le=stid_le,
    arsid_le=arsid_le
)

# =========================================================
# 8. 최종 비교 출력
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

print("\n" + "=" * 60)
print("모델 비교 결과")
print("=" * 60)
print(compare_df)

compare_df.to_csv("model_comparison_summary.csv", index=False, encoding="utf-8-sig")

print("\n공통 저장 파일:")
print("- bus_calendar_route_station_dataset.csv")
print("- X_train_calendar_route_station.npy / X_test_calendar_route_station.npy")
print("- y_train_calendar_route_station.npy / y_test_calendar_route_station.npy")
print("- calendar_route_station_scaler.pkl")
print("- route_label_encoder.pkl / stid_label_encoder.pkl / arsid_label_encoder.pkl")
print("- model_comparison_summary.csv")

print("\nGRU 저장 파일:")
print("- best_gru_model.keras")
print("- gru_calendar_route_station_model.keras")
print("- gru_calendar_route_station_predictions.csv")

print("\nLSTM 저장 파일:")
print("- best_lstm_model.keras")
print("- lstm_calendar_route_station_model.keras")
print("- lstm_calendar_route_station_predictions.csv")