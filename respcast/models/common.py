from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import HORIZONS, QUANTILES

Q = np.asarray(QUANTILES)
H = len(HORIZONS)            # steps ahead 1..4 relative to the last observed week


def clean(w: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps inside a vintage (reporting pauses) without looking forward in time."""
    w = w.copy().astype(float)
    w = w.interpolate(limit_area="inside").ffill().fillna(0.0)
    return w.clip(lower=0)


def finalize(qarr: np.ndarray) -> np.ndarray:
    """Non-negative, non-crossing quantiles."""
    qarr = np.nan_to_num(qarr, nan=0.0)
    return np.sort(np.maximum(qarr, 0.0), axis=-1)


def samples_to_quantiles(s: np.ndarray) -> np.ndarray:
    """s: (n_samples, n_loc, H) -> (n_loc, H, 23)"""
    return np.moveaxis(np.quantile(s, Q, axis=0), 0, -1)


def seasonal_week(idx: pd.DatetimeIndex) -> np.ndarray:
    """Week-of-season (0 = early August) so seasons line up across years."""
    return ((idx.dayofyear.values - 213) % 365) // 7
