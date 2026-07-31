import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV = os.path.join(
    BASE_DIR,
    "nove drug prediction with degree check.csv",
)

PER_DISEASE_OUTPUT = os.path.join(
    BASE_DIR,
    "spearman_correlation_per_disease.csv",
)

SUMMARY_OUTPUT = os.path.join(
    BASE_DIR,
    "spearman_correlation_summary.csv",
)


if not os.path.isfile(INPUT_CSV):
    raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

df = pd.read_csv(INPUT_CSV)

required_columns = {
    "disease",
    "predicted_rank_after_filtering",
    "inverse_offlabel_degree_rank_all_drugs",
    "total_training_degree_rank_all_drugs",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}\n"
        f"Available columns: {df.columns.tolist()}"
    )


numeric_columns = [
    "predicted_rank_after_filtering",
    "inverse_offlabel_degree_rank_all_drugs",
    "total_training_degree_rank_all_drugs",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


def safe_spearman(x, y):
    valid = pd.DataFrame({"x": x, "y": y}).dropna()

    if len(valid) < 3:
        return np.nan, np.nan, len(valid)

    if valid["x"].nunique() < 2 or valid["y"].nunique() < 2:
        return np.nan, np.nan, len(valid)

    rho, p_value = spearmanr(valid["x"], valid["y"])

    return float(rho), float(p_value), len(valid)


def fisher_average(values):
    values = pd.Series(values).dropna().astype(float)

    if values.empty:
        return np.nan

    clipped = np.clip(values.to_numpy(), -0.999999, 0.999999)

    return float(np.tanh(np.mean(np.arctanh(clipped))))


results = []

for disease, group in df.groupby("disease", sort=True):
    prediction_rank = group["predicted_rank_after_filtering"]

    inverse_rho, inverse_p, inverse_n = safe_spearman(
        prediction_rank,
        group["inverse_offlabel_degree_rank_all_drugs"],
    )

    total_rho, total_p, total_n = safe_spearman(
        prediction_rank,
        group["total_training_degree_rank_all_drugs"],
    )

    results.append(
        {
            "disease": disease,
            "number_of_predictions": len(group),
            "prediction_vs_inverse_offlabel_spearman_rho": inverse_rho,
            "prediction_vs_inverse_offlabel_p_value": inverse_p,
            "prediction_vs_inverse_offlabel_n": inverse_n,
            "prediction_vs_total_degree_spearman_rho": total_rho,
            "prediction_vs_total_degree_p_value": total_p,
            "prediction_vs_total_degree_n": total_n,
        }
    )

per_disease_df = pd.DataFrame(results)
per_disease_df.to_csv(PER_DISEASE_OUTPUT, index=False)


inverse_values = per_disease_df[
    "prediction_vs_inverse_offlabel_spearman_rho"
]

total_values = per_disease_df[
    "prediction_vs_total_degree_spearman_rho"
]

summary_df = pd.DataFrame(
    [
        {
            "correlation_type": (
                "Prediction rank vs inverse off-label degree rank"
            ),
            "number_of_diseases": int(inverse_values.notna().sum()),
            "fisher_z_average_rho": fisher_average(inverse_values),
            "simple_mean_rho": inverse_values.mean(),
            "median_rho": inverse_values.median(),
        },
        {
            "correlation_type": (
                "Prediction rank vs total training degree rank"
            ),
            "number_of_diseases": int(total_values.notna().sum()),
            "fisher_z_average_rho": fisher_average(total_values),
            "simple_mean_rho": total_values.mean(),
            "median_rho": total_values.median(),
        },
    ]
)

summary_df.to_csv(SUMMARY_OUTPUT, index=False)


print("\nSpearman correlation per disease:\n")
print(per_disease_df.to_string(index=False))

print("\nOverall correlation summary:\n")
print(summary_df.to_string(index=False))

print(f"\nSaved per-disease results to:\n{PER_DISEASE_OUTPUT}")
print(f"\nSaved overall summary to:\n{SUMMARY_OUTPUT}")

print(
    "\nInterpretation:\n"
    "Positive rho: top RotatE predictions tend to also have high degree.\n"
    "Rho near 0: little rank relationship.\n"
    "Negative rho: top RotatE predictions tend to have lower degree.\n"
    "Use the Fisher-z average as the main overall correlation summary."
)
