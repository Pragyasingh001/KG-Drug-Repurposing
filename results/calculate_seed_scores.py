import json
import os
from pathlib import Path
import pandas as pd

"""
Place this file inside your main results folder.

Expected structure examples:
results/
    results7/mrr_scores.json
    results42/mrr_scores.json
    results123/mrr_scores.json

or:
results/
    mrr_scores.json

Output files created in the same results folder:
    combined_seed_scores.csv
    summary_scores.json
"""

BASE_DIR = Path(__file__).resolve().parent

def load_score_file(path: Path):
    """Load one mrr_scores.json file. Supports list or single dict."""
    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = [data]

    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue

        rows.append({
            "source_file": str(path.relative_to(BASE_DIR)),
            "seed": item.get("seed"),
            "epochs": item.get("epochs"),
            "emb_dim": item.get("emb_dim"),
            "mrr": item.get("mrr"),
            "hits_at_1": item.get("hits_at_1"),
            "hits_at_3": item.get("hits_at_3"),
            "hits_at_10": item.get("hits_at_10"),
            "timestamp": item.get("timestamp"),
        })

    return rows


def main():
    score_files = list(BASE_DIR.rglob("mrr_scores.json"))

    if not score_files:
        print("❌ No mrr_scores.json files found.")
        print(f"Put this script inside your results folder. Current folder: {BASE_DIR}")
        return

    all_rows = []

    for path in score_files:
        try:
            all_rows.extend(load_score_file(path))
        except Exception as e:
            print(f"⚠️ Could not read {path}: {e}")

    if not all_rows:
        print("❌ No valid score entries found inside mrr_scores.json files.")
        return

    df = pd.DataFrame(all_rows)

    # Keep only valid numeric rows
    metric_cols = ["mrr", "hits_at_1", "hits_at_3", "hits_at_10"]
    for col in metric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["mrr"])

    if df.empty:
        print("❌ No valid MRR scores found.")
        return

    # If same seed appears multiple times, keep latest row if timestamp exists
    if "timestamp" in df.columns:
        df = df.sort_values(by=["seed", "timestamp"], na_position="first")
    df = df.drop_duplicates(subset=["seed"], keep="last")

    # Save combined individual seed scores
    combined_path = BASE_DIR / "combined_seed_scores.csv"
    df.to_csv(combined_path, index=False)

    # Summary statistics
    summary = {
        "total_runs": int(len(df)),
        "seeds": [int(x) for x in df["seed"].dropna().tolist()],
        "mean": {},
        "std": {},
        "min": {},
        "max": {},
        "best_seed_by_mrr": None,
        "best_mrr": None,
    }

    for col in metric_cols:
        summary["mean"][col] = round(float(df[col].mean()), 4)
        summary["std"][col] = round(float(df[col].std(ddof=1)), 4) if len(df) > 1 else 0.0
        summary["min"][col] = round(float(df[col].min()), 4)
        summary["max"][col] = round(float(df[col].max()), 4)

    best_row = df.loc[df["mrr"].idxmax()]
    summary["best_seed_by_mrr"] = int(best_row["seed"]) if pd.notna(best_row["seed"]) else None
    summary["best_mrr"] = round(float(best_row["mrr"]), 4)

    summary_path = BASE_DIR / "summary_scores.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Combined seed scores")
    print(df[["seed", "mrr", "hits_at_1", "hits_at_3", "hits_at_10"]].to_string(index=False))

    print("\n✅ Average scores across seeds")
    print(f"MRR:      {summary['mean']['mrr']} ± {summary['std']['mrr']}")
    print(f"Hits@1:   {summary['mean']['hits_at_1']} ± {summary['std']['hits_at_1']}")
    print(f"Hits@3:   {summary['mean']['hits_at_3']} ± {summary['std']['hits_at_3']}")
    print(f"Hits@10:  {summary['mean']['hits_at_10']} ± {summary['std']['hits_at_10']}")

    print(f"\n🏆 Best seed by MRR: {summary['best_seed_by_mrr']} with MRR = {summary['best_mrr']}")

    print(f"\nSaved files:")
    print(f"✅ {combined_path.name}")
    print(f"✅ {summary_path.name}")


if __name__ == "__main__":
    main()
