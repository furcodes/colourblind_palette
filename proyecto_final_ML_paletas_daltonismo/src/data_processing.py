"""
data/raw/palettes_df.pkl  ->  data/processed/palettes_processed.csv
                              data/processed/palettes_features.csv  (all engineered features, for EDA)

Steps
1. Parse every colour into (R, G, B) integers 0-255.
2. Drop exact duplicate palettes (same 4 colours in the same order and same label).
3. Check that no palette appears with two different labels.
4. Expand to 12 integer RGB columns + 4 hex columns.

Run from the repository root:  python src/data_processing.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # always import as src.* so saved pipelines load anywhere

from src.feature_engineering import COLOUR_COLS, RGB_COLS, build_features, parse_colour, to_hex

RAW = ROOT / "data" / "raw" / "palettes_df.pkl"
PROCESSED = ROOT / "data" / "processed"
LABEL = "label"
CLASSES = ["friendly", "prota_unsafe", "deuta_unsafe", "trita_unsafe"]


def load_raw(path=RAW):
    return pd.read_pickle(path)


def clean(df):
    report = {"rows_raw": len(df)}
    df = df.copy()
    for c in COLOUR_COLS:
        df[c] = df[c].map(parse_colour)
    report["missing_values"] = int(df.isna().sum().sum())
    df = df.dropna()

    key = df[COLOUR_COLS].astype(str).agg("|".join, axis=1)
    report["label_conflicts"] = int(df.assign(_k=key).groupby("_k")[LABEL].nunique().gt(1).sum())
    dup = df.assign(_k=key).duplicated(subset=["_k", LABEL])
    report["duplicates_removed"] = int(dup.sum())
    df = df.loc[~dup].reset_index(drop=True)

    unknown = set(df[LABEL]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    report["rows_clean"] = len(df)
    return df, report


def expand(df):
    out = pd.DataFrame({"palette_id": range(len(df))})
    for c in COLOUR_COLS:
        out[f"{c}_hex"] = df[c].map(to_hex)
    rgb = pd.DataFrame(df[COLOUR_COLS].apply(lambda r: [v for col in r for v in col], axis=1).tolist(),
                       columns=RGB_COLS)
    out = pd.concat([out, rgb], axis=1)
    out[LABEL] = df[LABEL].to_numpy()
    return out


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df, report = clean(load_raw())
    processed = expand(df)
    processed.to_csv(PROCESSED / "palettes_processed.csv", index=False)

    feats = build_features(processed, "all")
    feats.insert(0, "palette_id", processed["palette_id"])
    feats[LABEL] = processed[LABEL]
    feats.to_csv(PROCESSED / "palettes_features.csv", index=False)

    for k, v in report.items():
        print(f"{k:>20}: {v}")
    print(processed[LABEL].value_counts().to_string())
    return processed, report


if __name__ == "__main__":
    main()
