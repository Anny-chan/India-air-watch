"""India's National Air Quality Index bands for PM2.5 (CPCB, 24-hour average, µg/m³).

======== ============== ===========
Band     PM2.5 (24 h)   Name
======== ============== ===========
0        0 - 30         Good
1        31 - 60        Satisfactory
2        61 - 90        Moderate
3        91 - 120       Poor
4        121 - 250      Very Poor
5        above 250      Severe
======== ============== ===========

The band edges are the CPCB's breakpoints. Forecasts and observations are both 24-hour means, so
they can be placed in a band directly.
"""

from __future__ import annotations

import numpy as np

BAND_NAMES = ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe")
# Upper edge of each band except the last: a value equal to an edge belongs to the lower band.
BAND_EDGES = (30.0, 60.0, 90.0, 120.0, 250.0)


def band_index(value: float) -> int:
    """0 (Good) to 5 (Severe) for a 24-hour mean PM2.5 value."""
    return int(np.searchsorted(BAND_EDGES, value, side="left"))


def band_indices(values) -> np.ndarray:
    """Vector version of :func:`band_index`; NaN stays NaN (as -1 would be wrong, it is float)."""
    values = np.asarray(values, dtype="float64")
    bands = np.searchsorted(BAND_EDGES, values, side="left").astype("float64")
    bands[np.isnan(values)] = np.nan
    return bands


def band_name(value: float) -> str:
    return BAND_NAMES[band_index(value)]
