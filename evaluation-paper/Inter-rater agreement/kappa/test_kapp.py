import json
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# File paths
FILE_RATER_1 = "dataset/evaluations Amirmasoud.json"
FILE_RATER_2 = "dataset/evaluations Ghazal.json"
OUTPUT_FILE = "evaluation-paper/Inter-rater agreement/kappa/kappa_results.txt"

# Categorical metrics to evaluate (excludes 'comment' and numeric 'premise_coverage_*')
CATEGORICAL_METRICS = [
    "conclusion_novelty",
    "conclusion_relevance_score",
    "conclusion_validity",
    "format_adherence",
    "human_alignment_1",
    "human_alignment_2",
    "premise_impact",
    "premise_relevance_score",
    "quantity_compliance",
    "visual_grounding",
]

with open(FILE_RATER_1, "r", encoding="utf-8") as f:
    data1 = json.load(f)["evaluations"]

with open(FILE_RATER_2, "r", encoding="utf-8") as f:
    data2 = json.load(f)["evaluations"]

common_items = sorted(set(data1.keys()) & set(data2.keys()), key=lambda x: int(x))

total_agreements = 0
total_disagreements = 0
summary_rows = []
output_lines = []

for metric in CATEGORICAL_METRICS:
    y1, y2 = [], []

    for item_id in common_items:
        common_models = sorted(set(data1[item_id].keys()) & set(data2[item_id].keys()))
        for model in common_models:
            val1 = data1[item_id][model].get(metric)
            val2 = data2[item_id][model].get(metric)
            if val1 is not None and val2 is not None:
                y1.append(val1)
                y2.append(val2)

    if not y1:
        continue

    labels = sorted(set(y1) | set(y2))
    matrix = pd.crosstab(
        pd.Series(y1, name="Amirmasoud"),
        pd.Series(y2, name="Ghazal"),
        dropna=False,
    ).reindex(index=labels, columns=labels, fill_value=0)

    n_total = len(y1)
    n_agree = sum(a == b for a, b in zip(y1, y2))
    n_disagree = n_total - n_agree
    pct_agree = (n_agree / n_total) * 100
    kappa = cohen_kappa_score(y1, y2, labels=labels)

    total_agreements += n_agree
    total_disagreements += n_disagree

    summary_rows.append({
        "Metric": metric,
        "Total": n_total,
        "Agreements": n_agree,
        "Disagreements": n_disagree,
        "Agreement %": round(pct_agree, 2),
        "Cohen's Kappa": round(kappa, 4),
    })

    output_lines.append("=" * 70)
    output_lines.append(f"Metric: {metric}")
    output_lines.append(
        f"Agreements: {n_agree} | Disagreements: {n_disagree} | "
        f"Total: {n_total} | Kappa: {kappa:.4f}"
    )
    output_lines.append("-" * 70)
    output_lines.append(matrix.to_string())
    output_lines.append("")

# Overall Summary
output_lines.append("=" * 70)
output_lines.append("OVERALL SUMMARY")
output_lines.append("=" * 70)
summary_df = pd.DataFrame(summary_rows)
output_lines.append(summary_df.to_string(index=False))

grand_total = total_agreements + total_disagreements
output_lines.append("")
output_lines.append("Pooled Totals Across All Categorical Metrics:")
output_lines.append(f"  Agreements:    {total_agreements} ({total_agreements / grand_total * 100:.2f}%)")
output_lines.append(f"  Disagreements: {total_disagreements} ({total_disagreements / grand_total * 100:.2f}%)")
output_lines.append(f"  Total Ratings: {grand_total}")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"Results saved to {OUTPUT_FILE}")