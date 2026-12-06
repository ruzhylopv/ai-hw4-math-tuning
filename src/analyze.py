"""Summarize validation runs: accuracy per model and strategy, accuracy per skill,
and a breakdown of the wrong answers.

    python src/analyze.py

Writes results/val_summary.csv, results/val_per_skill.csv, results/val_errors.csv,
results/val_typical_errors.csv, results/summary.md and images/val_per_skill.png.
"""

from __future__ import annotations

import json
import math
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS, ROOT, STRATEGIES, get_split, parse_number, read_jsonl

MODEL_NAMES = {"gemma": "Gemma-3-4B-it", "mamay": "MamayLM-4B"}


def load_runs() -> pd.DataFrame:
    frames = []
    for p in sorted((RESULTS / "raw").glob("*__val.jsonl")):
        model, strategy, _ = p.stem.split("__")
        df = pd.DataFrame(read_jsonl(p))
        df["model"], df["strategy"] = model, strategy
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def classify(row, typical: dict) -> str:
    if row.correct:
        return "correct"
    st = row.status
    if st.endswith("+none"):
        return "no answer"
    if st in ("forbidden", "timeout") or st.startswith("error") or st.startswith("no-code"):
        if "fallback" in st:
            return "code failed, stated answer wrong"
        return "code failed"
    if row.pred in typical.get(row.id, {}):
        return "typical error"
    g, p = parse_number(row.gold), parse_number(row.pred)
    if g is not None and p is not None and g != 0 and abs(p / g - 1) < 0.02:
        return "close (rounding/precision)"
    return "other wrong value"


def main() -> None:
    runs = load_runs()
    _, val = get_split()
    typical = {
        r.id: {e["value"]: e["id"] for e in json.loads(r.typical_errors)} for r in val.itertuples()
    }
    runs["error_type"] = [classify(r, typical) for r in runs.itertuples()]
    runs["typical_id"] = [
        typical.get(r.id, {}).get(r.pred) if r.error_type == "typical error" else None
        for r in runs.itertuples()
    ]
    order = [s for s in STRATEGIES if s in set(runs.strategy)]

    # overall
    summ = (
        runs.groupby(["model", "strategy"])
        .agg(n=("correct", "size"), accuracy=("correct", "mean"))
        .reset_index()
    )
    summ["ci95"] = 1.96 * (summ.accuracy * (1 - summ.accuracy) / summ.n).map(math.sqrt)
    summ["strategy"] = pd.Categorical(summ.strategy, order)
    summ = summ.sort_values(["strategy", "model"])
    summ.to_csv(RESULTS / "val_summary.csv", index=False)
    wide = summ.pivot(index="strategy", columns="model", values="accuracy").reindex(order)

    # per skill
    runs["run"] = runs.model + " / " + runs.strategy
    per_skill = runs.pivot_table(index="skill", columns="run", values="correct", aggfunc="mean")
    cols = [f"{m} / {s}" for s in order for m in MODEL_NAMES if f"{m} / {s}" in per_skill]
    per_skill = per_skill[cols]
    per_skill.insert(0, "n", val.skill.value_counts().reindex(per_skill.index))
    per_skill.to_csv(RESULTS / "val_per_skill.csv", float_format="%.3f")

    # errors
    err = runs.pivot_table(index="run", columns="error_type", values="id", aggfunc="count", fill_value=0)
    err = err.reindex(cols)
    err.to_csv(RESULTS / "val_errors.csv")
    typ = (
        runs[runs.typical_id.notna()]
        .groupby(["run", "typical_id"]).size().rename("count").reset_index()
        .sort_values(["run", "count"], ascending=[True, False])
    )
    typ.to_csv(RESULTS / "val_typical_errors.csv", index=False)

    # heatmap
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(cols), 9))
    data = per_skill[cols].values
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [c.replace(" / ", "\n") for c in cols], fontsize=7, rotation=90)
    ax.set_yticks(range(len(per_skill)), per_skill.index, fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]*100:.0f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("Validation accuracy per skill (%)")
    fig.tight_layout()
    (ROOT / "images").mkdir(exist_ok=True)
    fig.savefig(ROOT / "images" / "val_per_skill.png", dpi=160)

    # markdown summary
    md = ["# Validation results (306 problems, fixed split of train.csv)\n"]
    md.append("## Accuracy by model and strategy\n")
    md.append(wide.rename(columns=MODEL_NAMES).map(lambda x: f"{x*100:.1f}%").to_markdown())
    md.append(f"\n95% CI half-width is about ±{summ.ci95.max()*100:.1f} points.\n")
    md.append("## Wrong answers by type\n")
    md.append(err.to_markdown())
    md.append("\n## Most common misconceptions (wrong answer equals a listed typical error)\n")
    for run, g in typ.groupby("run", sort=False):
        md.append(f"- **{run}**: " + ", ".join(f"{t} ({c})" for t, c in zip(g.typical_id, g["count"]) if c > 0))
    md.append("\n## Accuracy per skill\n")
    md.append(per_skill.map(lambda x: f"{x*100:.0f}" if isinstance(x, float) else x).to_markdown())
    (RESULTS / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:5]))


if __name__ == "__main__":
    main()
