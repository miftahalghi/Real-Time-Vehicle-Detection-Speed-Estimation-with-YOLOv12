from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

DENSITY_ORDER: list[str] = ["LANCAR", "RAMAI", "PADAT"]
DENSITY_COLORS: dict[str, str] = {
    "LANCAR": "#199e70",  # Validated Aqua/Emerald (CVD-safe)
    "RAMAI": "#3987e5",   # Validated Blue (CVD-safe)
    "PADAT": "#d95926",   # Validated Vermilion/Orange-Red (CVD-safe)
}


def _relative_threshold_labels(values: np.ndarray) -> tuple[list[str], dict[str, float]]:
    """
    Fallback relative-threshold classification synchronized with Notebook Cell 60
    when time buckets < 3 or distinct density values < 3.
    """
    if len(values) == 0:
        return [], {}

    max_val = float(np.max(values))
    if max_val <= 0:
        return ["LANCAR"] * len(values), {"LANCAR": 0.0}

    lancar_limit = max(3.0, 0.5 * max_val)
    ramai_limit = max(6.0, 0.8 * max_val)

    conditions: list[str] = []
    for val in values:
        if val < lancar_limit:
            conditions.append("LANCAR")
        elif val < ramai_limit:
            conditions.append("RAMAI")
        else:
            conditions.append("PADAT")

    centroids: dict[str, float] = {}
    arr = np.asarray(values, dtype=float)
    cond_arr = np.asarray(conditions)
    for label in DENSITY_ORDER:
        mask = cond_arr == label
        if np.any(mask):
            centroids[label] = float(np.mean(arr[mask]))

    return conditions, centroids


def cluster_traffic(
    df: pd.DataFrame,
    value_col: str = "active_vehicles",
    smoothing_window: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Single source of truth for traffic density classification (synchronized with Notebook Cell 60):
    1. Apply moving-average smoothing (window=3, min_periods=1) to interval vehicle density.
    2. Run KMeans (k=3, random_state=42) when >= 3 time intervals AND >= 3 unique values exist.
    3. Sort cluster centroids ascending and map to LANCAR, RAMAI, PADAT.
    4. Fall back cleanly to relative thresholds (<0.5 max, <0.8 max) on short/uniform clips.
    """
    if df is None or df.empty:
        empty_df = pd.DataFrame(columns=[value_col, "smoothed_count", "cluster", "condition"])
        return empty_df, {
            "method": "Empty",
            "centroids": {},
            "dominant_condition": "LANCAR",
            "counts_by_condition": {"LANCAR": 0, "RAMAI": 0, "PADAT": 0},
        }

    if value_col not in df.columns:
        fallback_col = "total" if "total" in df.columns else "count"
        if fallback_col in df.columns:
            value_col = fallback_col
        else:
            raise KeyError(f"Column '{value_col}' not found in dataframe columns: {list(df.columns)}")

    data = df.copy().reset_index(drop=True)
    window = max(1, int(smoothing_window))
    data["smoothed_count"] = (
        data[value_col].astype(float).rolling(window=window, min_periods=1).mean()
    )

    values = data["smoothed_count"].to_numpy(dtype=float)
    unique_values = np.unique(np.round(values, 6))

    if len(values) >= 3 and len(unique_values) >= 3:
        kmeans = KMeans(n_clusters=3, random_state=random_state, n_init="auto")
        raw_clusters = kmeans.fit_predict(values.reshape(-1, 1))
        centers = kmeans.cluster_centers_.flatten()

        # Check all 3 clusters are populated; otherwise fall back safely
        if len(np.unique(raw_clusters)) == 3:
            order = np.argsort(centers)
            label_map = {
                int(order[0]): "LANCAR",
                int(order[1]): "RAMAI",
                int(order[2]): "PADAT",
            }
            data["cluster"] = raw_clusters
            data["condition"] = data["cluster"].map(label_map)
            centroids = {
                "LANCAR": float(centers[order[0]]),
                "RAMAI": float(centers[order[1]]),
                "PADAT": float(centers[order[2]]),
            }
            method_used = f"KMeans (k=3, smoothing={window})"
        else:
            conditions, centroids = _relative_threshold_labels(values)
            data["cluster"] = -1
            data["condition"] = conditions
            method_used = "Relative Threshold Fallback (cluster collapse guard)"
    else:
        conditions, centroids = _relative_threshold_labels(values)
        data["cluster"] = -1
        data["condition"] = conditions
        method_used = "Relative Threshold Fallback (< 3 unique intervals)"

    counts = {
        label: int((data["condition"] == label).sum())
        for label in DENSITY_ORDER
    }
    dominant = max(counts.items(), key=lambda item: item[1])[0] if len(data) > 0 else "LANCAR"

    meta = {
        "method": method_used,
        "centroids": centroids,
        "dominant_condition": dominant,
        "counts_by_condition": counts,
    }
    return data, meta
