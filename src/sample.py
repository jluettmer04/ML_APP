"""Synthetic demonstration data, never a schema template for uploaded files."""
import numpy as np
import pandas as pd


def sample_bytes():
    rng = np.random.default_rng(42)
    n = 48
    frame = pd.DataFrame({
        "record_ref": [f"R-{i:04d}" for i in range(1, n + 1)],
        "monthly_inflow": rng.integers(2200, 9800, n),
        "balance_ratio": np.round(rng.uniform(.05, .85, n), 2),
        "service_channel": rng.choice(["Branch", "Digital", "Telephone"], n),
        "review_date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "payment_status": rng.choice(["On time", "Late"], n, p=[.75, .25]),
    })
    frame.loc[[4, 17, 33], "monthly_inflow"] = np.nan
    return frame.to_csv(index=False).encode()
