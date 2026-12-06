from __future__ import annotations

import pandas as pd


def gravel_percent(
    segments: pd.DataFrame,
    distance_column: str = "step_dist_m",
) -> float:
    """Return gravel distance as a share of the entire route distance.

    Unknown and otherwise unclassified surfaces remain in the denominator.
    """
    distances = pd.to_numeric(segments.get(distance_column), errors="coerce").fillna(0)
    total_distance = float(distances.sum())
    if total_distance <= 0:
        return 0.0

    road_type = segments.get("road_type", pd.Series(index=segments.index, dtype="object"))
    gravel_distance = float(distances.loc[road_type.eq("gravel")].sum())
    return gravel_distance / total_distance * 100.0
