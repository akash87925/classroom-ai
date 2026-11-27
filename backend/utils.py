"""Small serialisation helpers shared by the routers."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def frame_to_records(frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records (NaN/inf -> None)."""
    if frame is None or frame.empty:
        return []
    safe = frame.replace({math.nan: None, math.inf: None, -math.inf: None})
    safe = safe.astype(object).where(pd.notnull(safe), None)
    return safe.to_dict(orient="records")


def clean_scalar(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
