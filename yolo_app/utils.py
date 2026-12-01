from __future__ import annotations

from typing import Any

import pandas as pd

try:
    from yolo_app.clustering import DENSITY_ORDER, cluster_traffic
    from yolo_app.model_loader import VEHICLE_CLASSES
except ImportError:
    from clustering import DENSITY_ORDER, cluster_traffic
    from model_loader import VEHICLE_CLASSES

INTERVAL_OPTIONS: dict[str, str] = {
    "Per Detik": "second",
    "Per Frame": "frame",
    "Per Menit": "minute",
    "Per Jam": "hour",
}


def get_interval_column(analysis_choice: str) -> str:
    """Map human-readable analysis interval label to DataFrame column name."""
    return INTERVAL_OPTIONS.get(analysis_choice, "second")


def aggregate_traffic_metrics(
    frame_df: pd.DataFrame,
    detections_df: pd.DataFrame,
    analysis_choice: str = "Per Detik",
    smoothing_window: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Aggregate frame-level occupancy and object-level unique IDs/speeds by time interval,
    then run unified KMeans traffic density clustering.

    Separates:
    - active_vehicles: mean simultaneous vehicles per frame in the interval (for density/KMeans)
    - unique_vehicles: count of distinct tracker_ids passing in the interval (no double-counting)
    - avg_speed_kmh: mean estimated speed across tracked vehicles in the interval
    """
    time_col = get_interval_column(analysis_choice)

    if frame_df is None or frame_df.empty:
        empty_agg = pd.DataFrame(
            columns=[
                time_col,
                "active_vehicles",
                "peak_vehicles",
                "unique_vehicles",
                "avg_speed_kmh",
                "smoothed_count",
                "condition",
            ]
        )
        return empty_agg, {
            "time_col": time_col,
            "analysis_choice": analysis_choice,
            "method": "Empty",
            "centroids": {},
            "dominant_condition": "LANCAR",
            "counts_by_condition": {k: 0 for k in DENSITY_ORDER},
        }

    frames = frame_df.copy()
    if time_col == "frame":
        frames[time_col] = frames["frame_id"].astype(int)
    elif time_col == "second":
        frames[time_col] = frames["time_sec"].astype(int)
    elif time_col == "minute":
        frames[time_col] = (frames["time_sec"] // 60).astype(int)
    elif time_col == "hour":
        frames[time_col] = (frames["time_sec"] // 3600).astype(int)

    grouped_frames = (
        frames.groupby(time_col, as_index=False)
        .agg(
            active_vehicles=("active_vehicles", "mean"),
            peak_vehicles=("active_vehicles", "max"),
            frames_in_bucket=("frame_id", "count"),
        )
        .sort_values(time_col)
        .reset_index(drop=True)
    )

    # Merge unique tracker counts and average speeds per interval from object-level log
    if detections_df is not None and not detections_df.empty:
        det = detections_df.copy()
        if time_col == "frame":
            det[time_col] = det["frame_id"].astype(int)
        elif time_col == "second":
            det[time_col] = det["time_sec"].astype(int)
        elif time_col == "minute":
            det[time_col] = (det["time_sec"] // 60).astype(int)
        elif time_col == "hour":
            det[time_col] = (det["time_sec"] // 3600).astype(int)

        det_valid_id = det.dropna(subset=["tracker_id"])
        unique_per_bucket = (
            det_valid_id.groupby(time_col)["tracker_id"]
            .nunique()
            .reset_index(name="unique_vehicles")
        )
        speed_per_bucket = (
            det.groupby(time_col)["speed_kmh"]
            .mean()
            .reset_index(name="avg_speed_kmh")
        )

        # Unique counts per vehicle class inside each interval
        class_pivot = pd.DataFrame({time_col: grouped_frames[time_col]})
        for cls_name in VEHICLE_CLASSES:
            cls_sub = det_valid_id[det_valid_id["class_name"] == cls_name]
            if not cls_sub.empty:
                cls_counts = (
                    cls_sub.groupby(time_col)["tracker_id"]
                    .nunique()
                    .rename(f"unique_{cls_name}")
                )
                class_pivot = class_pivot.merge(cls_counts, on=time_col, how="left")
            else:
                class_pivot[f"unique_{cls_name}"] = 0

        merged = (
            grouped_frames.merge(unique_per_bucket, on=time_col, how="left")
            .merge(speed_per_bucket, on=time_col, how="left")
            .merge(class_pivot, on=time_col, how="left")
        )
        merged["unique_vehicles"] = merged["unique_vehicles"].fillna(0).astype(int)
        for cls_name in VEHICLE_CLASSES:
            col = f"unique_{cls_name}"
            merged[col] = merged[col].fillna(0).astype(int)
    else:
        merged = grouped_frames.copy()
        merged["unique_vehicles"] = 0
        merged["avg_speed_kmh"] = float("nan")
        for cls_name in VEHICLE_CLASSES:
            merged[f"unique_{cls_name}"] = 0

    merged["active_vehicles"] = merged["active_vehicles"].round(2)

    clustered_df, cluster_meta = cluster_traffic(
        merged,
        value_col="active_vehicles",
        smoothing_window=smoothing_window,
    )
    cluster_meta["time_col"] = time_col
    cluster_meta["analysis_choice"] = analysis_choice

    return clustered_df, cluster_meta


def compute_unique_vehicle_summary(detections_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute deduplicated vehicle summary by class using unique tracker_id.
    Each tracked vehicle is assigned its most frequently predicted class (mode)
    so class flickering never inflates unique vehicle totals.
    """
    if detections_df is None or detections_df.empty:
        return pd.DataFrame(
            columns=["class_name", "unique_count", "avg_speed_kmh", "max_speed_kmh", "avg_confidence"]
        )

    valid = detections_df.dropna(subset=["tracker_id"]).copy()
    if valid.empty:
        return pd.DataFrame(
            columns=["class_name", "unique_count", "avg_speed_kmh", "max_speed_kmh", "avg_confidence"]
        )

    # Resolve each track ID to its dominant class & per-vehicle stats
    vehicle_stats = (
        valid.groupby("tracker_id", as_index=False)
        .agg(
            class_name=("class_name", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
            mean_speed_kmh=("speed_kmh", "mean"),
            max_speed_kmh=("speed_kmh", "max"),
            mean_confidence=("confidence", "mean"),
        )
    )

    summary = (
        vehicle_stats.groupby("class_name", as_index=False)
        .agg(
            unique_count=("tracker_id", "nunique"),
            avg_speed_kmh=("mean_speed_kmh", "mean"),
            max_speed_kmh=("max_speed_kmh", "max"),
            avg_confidence=("mean_confidence", "mean"),
        )
        .sort_values("unique_count", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def compute_vehicle_tracks_table(detections_df: pd.DataFrame) -> pd.DataFrame:
    """Return one clean summary row per unique tracked vehicle for CSV export & inspection."""
    if detections_df is None or detections_df.empty:
        return pd.DataFrame(
            columns=[
                "tracker_id",
                "class_name",
                "first_seen_sec",
                "last_seen_sec",
                "duration_sec",
                "frames_tracked",
                "avg_speed_kmh",
                "max_speed_kmh",
                "avg_confidence",
            ]
        )

    valid = detections_df.dropna(subset=["tracker_id"]).copy()
    if valid.empty:
        return pd.DataFrame()

    valid["tracker_id"] = valid["tracker_id"].astype(int)
    tracks_df = (
        valid.groupby("tracker_id", as_index=False)
        .agg(
            class_name=("class_name", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
            first_seen_sec=("time_sec", "min"),
            last_seen_sec=("time_sec", "max"),
            frames_tracked=("frame_id", "nunique"),
            avg_speed_kmh=("speed_kmh", "mean"),
            max_speed_kmh=("speed_kmh", "max"),
            avg_confidence=("confidence", "mean"),
        )
        .sort_values("tracker_id")
        .reset_index(drop=True)
    )
    tracks_df["duration_sec"] = (tracks_df["last_seen_sec"] - tracks_df["first_seen_sec"]).round(2)
    tracks_df["first_seen_sec"] = tracks_df["first_seen_sec"].round(2)
    tracks_df["last_seen_sec"] = tracks_df["last_seen_sec"].round(2)
    tracks_df["avg_speed_kmh"] = tracks_df["avg_speed_kmh"].round(1)
    tracks_df["max_speed_kmh"] = tracks_df["max_speed_kmh"].round(1)
    tracks_df["avg_confidence"] = tracks_df["avg_confidence"].round(3)

    cols = [
        "tracker_id",
        "class_name",
        "first_seen_sec",
        "last_seen_sec",
        "duration_sec",
        "frames_tracked",
        "avg_speed_kmh",
        "max_speed_kmh",
        "avg_confidence",
    ]
    return tracks_df[cols]


def get_linechart_data(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible helper returning time series counts."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["time", "count"])
    time_col = df.columns[0]
    target_col = "active_vehicles" if "active_vehicles" in df.columns else "total"
    return df.groupby(time_col)[target_col].mean().reset_index(name="count")


def get_barchart_data(df: pd.DataFrame) -> pd.Series:
    """Backward-compatible helper returning counts per vehicle class."""
    if df is None or df.empty:
        return pd.Series(dtype=int)
    if "class_name" in df.columns and "unique_count" in df.columns:
        return df.set_index("class_name")["unique_count"]
    type_cols = [c for c in df.columns if c.startswith("unique_") and c != "unique_vehicles"]
    if not type_cols:
        type_cols = [c for c in df.columns if c.startswith("type_")]
    return df[type_cols].sum()


def get_density_counts(df: pd.DataFrame) -> pd.Series:
    """Return distribution of traffic density conditions."""
    col = "condition" if "condition" in df.columns else "density"
    if col not in df.columns:
        return pd.Series(dtype=int)
    return df[col].value_counts()
