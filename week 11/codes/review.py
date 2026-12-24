
import pandas as pd
from evalkit import LABELS

df = pd.read_csv(
    "sweep_raw.csv",
    encoding="utf-8-sig"
).fillna({"reviewed_label": ""})

df["final"] = df["reviewed_label"].where(
    df["reviewed_label"] != "",
    df["label"]
)

changed = df["final"] != df["label"]

print(
    f"Labels changed by the reviewer: {changed.sum()} of {len(df)} "
    f"(agreement {1 - changed.mean():.0%})\n"
)

print(
    pd.crosstab(
        df["setting"],
        df["final"]
    ).reindex(columns=LABELS, fill_value=0).to_string()
)
