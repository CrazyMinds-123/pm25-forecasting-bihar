"""
Next-Day PM2.5 Forecast Function for Bihar Monitoring Network (Part 5 Submission)
Group Members: Kapil Paroda, Tanvi Yadav, Kavya Jain, Samhitha Mastha
Course: CS771 Mini-Project 1
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# We are loading the fitted model pipeline and precomputed spatial metadata once at import time
MODEL = joblib.load(HERE / "model.pkl")
METADATA = joblib.load(HERE / "metadata.pkl")

STATION_IDS = METADATA["station_ids"]
NEAREST_10_DICT = METADATA["nearest_10_dict"]
IDW_10KM = METADATA["idw_10km"]
IDW_25KM = METADATA["idw_25km"]
IDW_50KM = METADATA["idw_50km"]
STATION_MEANS = METADATA["station_means"]
STATION_STDS = METADATA["station_stds"]

def _get_fast_idw_reading(sid, target_dict, current_row):
    sensors, weights = target_dict.get(sid, ([], []))
    if len(sensors) == 0:
        return np.nan
    readings = current_row[sensors].values.astype(float)
    valid_mask = ~np.isnan(readings)
    if not valid_mask.any():
        return np.nan
    w = np.array(weights)[valid_mask]
    return float(np.sum(readings[valid_mask] * w) / w.sum())

def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """
    history: wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
             every hour from 1 Jan 2024 00:00 up to and including issue_time.
    issue_time: 12:00 on some day (IST).
    Returns predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations).
    """
    # 1. We are isolating the 24-hour window ending at the 12:00 issue time
    window = history.loc[issue_time - pd.Timedelta(hours=23): issue_time]
    current_row = window.iloc[-1]

    # 2. Extracting network-wide macro extremes at issue time (Group 4)
    net_mean = float(current_row.mean())
    net_max = float(current_row.max())
    net_90 = float(current_row.quantile(0.9))

    # 3. Extracting smoothed EWMA trajectory (Group 8) using recent history window
    ewma_row = history.iloc[-72:].ewm(halflife=6).mean().iloc[-1]

    features_list = []
    for sid in STATION_IDS:
        raw_lags = window[sid].values.astype(float)
        # Group 1: 24 Log-transformed autoregressive lags
        log_lags = np.log1p(np.clip(raw_lags, 0, None))

        # Group 3: Spatial IDW Features (5 features)
        neighbors_10 = NEAREST_10_DICT[sid]
        n10_t_mean = float(current_row[neighbors_10].mean())
        n10_24h_mean = float(window[neighbors_10].values.mean())

        idw_10 = _get_fast_idw_reading(sid, IDW_10KM, current_row)
        idw_25 = _get_fast_idw_reading(sid, IDW_25KM, current_row)
        idw_50 = _get_fast_idw_reading(sid, IDW_50KM, current_row)

        # Group 6: Station Climatology (2 features)
        st_mean = STATION_MEANS.get(sid, net_mean)
        st_std = STATION_STDS.get(sid, 0.0)

        # Group 7: Spatial Gradient (1 feature)
        gradient = float(raw_lags[-1] - n10_t_mean)

        # Group 8: Smoothed EWMA (1 feature)
        ewma_val = float(ewma_row[sid])

        # Assembling the exact 36 winning features (G1:24 + G3:5 + G4:3 + G6:2 + G7:1 + G8:1 = 36)
        features = np.concatenate([
            log_lags,
            [n10_t_mean, n10_24h_mean, idw_10, idw_25, idw_50],
            [net_mean, net_max, net_90],
            [st_mean, st_std],
            [gradient],
            [ewma_val]
        ])
        features_list.append(features)

    X_issue = np.array(features_list)

    # Impute isolated NaNs if any radius lacked reporting stations
    if np.isnan(X_issue).any():
        col_means = np.nanmean(X_issue, axis=0)
        col_means = np.nan_to_num(col_means, nan=0.0)
        inds = np.where(np.isnan(X_issue))
        X_issue[inds] = np.take(col_means, inds[1])

    # 4. Generating predictions and enforcing non-negative physical bounds
    predictions = MODEL.predict(X_issue)
    predictions = np.clip(predictions, 0, None)

    return pd.Series(predictions, index=history.columns, name="pm25_forecast")
