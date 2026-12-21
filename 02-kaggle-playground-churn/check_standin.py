"""Check-only stand-in for kagglehub, so `tools/build.py --check 02` runs without Kaggle credentials.

solution.py swaps `import kagglehub` for `import check_standin as kagglehub` on a `# smoke:` line.
login() does nothing; competition_download() writes train.csv, test.csv and sample_submission.csv
into ./standin_competition and returns that folder, like the real call.

The data is the public IBM Telco churn table, resampled with noise into a larger synthetic table
(how Playground data is made, in spirit), with an `id` first column and a `Churn` last column.
Never shipped to students: this file is not part of the notebook.
"""

from pathlib import Path

import numpy as np
import polars as pl

ORIGINAL_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
N_TRAIN, N_TEST = 30_000, 10_000
SWAP_RATE, LABEL_NOISE = 0.10, 0.06


def login(*args, **kwargs):
    print("standin: no login needed")


def _synthesize(orig, n, rng):
    """Resample rows with replacement, then jitter numbers, swap some categories, flip some labels."""
    df = orig.sample(n, with_replacement=True, seed=int(rng.integers(1 << 31)))
    cats = [c for c, t in df.schema.items() if t == pl.String and c not in ("customerID", "Churn")]
    tenure = np.clip(np.round(df["tenure"].to_numpy() + rng.normal(0, 2, n)), 0, 72)
    monthly = np.round(df["MonthlyCharges"].to_numpy() * np.exp(rng.normal(0, 0.05, n)), 2)
    total = np.round(np.maximum(tenure * monthly * np.exp(rng.normal(0, 0.05, n)), 0), 2)
    cols = [pl.Series("tenure", tenure.astype(np.int64)), pl.Series("MonthlyCharges", monthly),
            pl.Series("TotalCharges", total)]
    for c in cats:
        values = orig[c].unique().sort().to_numpy()
        swap = rng.random(n) < SWAP_RATE
        cols.append(pl.Series(c, np.where(swap, rng.choice(values, n), df[c].to_numpy())))
    churn = df["Churn"].to_numpy() == "Yes"
    churn = np.where(rng.random(n) < LABEL_NOISE, ~churn, churn)
    cols.append(pl.Series("Churn", np.where(churn, "Yes", "No")))
    return df.drop("customerID", "Churn").with_columns(cols).select(
        [c for c in orig.columns if c != "customerID"]
    )


def competition_download(slug, *args, **kwargs):
    folder = Path("standin_competition")
    folder.mkdir(exist_ok=True)
    if not (folder / "train.csv").exists():
        orig = pl.read_csv(ORIGINAL_URL, infer_schema_length=None).with_columns(
            pl.col("TotalCharges").cast(pl.Float64, strict=False).fill_null(0.0)
        )
        rng = np.random.default_rng(0)
        train = _synthesize(orig, N_TRAIN, rng)
        test = _synthesize(orig, N_TEST, rng).drop("Churn")
        train.insert_column(0, pl.Series("id", np.arange(N_TRAIN))).write_csv(folder / "train.csv")
        test.insert_column(0, pl.Series("id", np.arange(N_TRAIN, N_TRAIN + N_TEST))).write_csv(folder / "test.csv")
        pl.DataFrame({"id": np.arange(N_TRAIN, N_TRAIN + N_TEST), "Churn": 0.5}).write_csv(folder / "sample_submission.csv")
    return str(folder)
