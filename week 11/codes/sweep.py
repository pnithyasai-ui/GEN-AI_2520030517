
import sys
import pandas as pd
from evalkit import LABELS, generate, label, load_golden, load_model

SETTINGS = {
    "greedy": {"greedy": True},
    "T=0.3": {"temperature": 0.3},
    "T=1.2": {"temperature": 1.2},
    "T=1.2 + k=10": {"temperature": 1.2, "top_k": 10},
    "T=1.2 + p=0.9": {"temperature": 1.2, "top_p": 0.9}
}

quick = "--quick" in sys.argv
questions = load_golden()[:5] if quick else load_golden()
seeds = [0, 1]

tok, model = load_model()
rows = []

for name, setting in SETTINGS.items():
    for q in questions:
        for seed in ([0] if setting.get("greedy") else seeds):
            ans = generate(tok, model, q["question"], setting, seed)

            rows.append({
                "setting": name,
                "qid": q["id"],
                "seed": seed,
                "label": label(q, ans),
                "reviewed_label": "",
                "words": len(ans.split()),
                "answer": ans
            })

            print(
                f"{name:<15} {q['id']} seed {seed}: "
                f"{rows[-1]['label']}"
            )

df = pd.DataFrame(rows)
df.to_csv("sweep_raw.csv", index=False, encoding="utf-8-sig")

summary = pd.crosstab(
    df["setting"],
    df["label"]
).reindex(
    index=list(SETTINGS),
    columns=LABELS,
    fill_value=0
)

summary.insert(
    0,
    "pass_rate_%",
    (summary["correct"] / summary.sum(axis=1) * 100).round(0)
)

summary["avg_words"] = df.groupby("setting")["words"].mean().round(0)

summary.to_csv("sweep_summary.csv", encoding="utf-8-sig")

print("\n", summary.to_string())

summary["pass_rate_%"].plot(
    kind="bar",
    title="Pass rate by sampling setting",
    ylabel="%",
    rot=20,
    figsize=(10, 4)
).get_figure().savefig(
    "pass_rate.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nSaved sweep_raw.csv, sweep_summary.csv, pass_rate.png")
