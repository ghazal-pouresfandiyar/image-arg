import json
import math
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# File paths
FILE_RATER_1 = "dataset/evaluations Amirmasoud.json"
FILE_RATER_2 = "dataset/evaluations Ghazal.json"
OUTPUT_FILE = "evaluation-paper/Inter-rater agreement/kappa/kappa_results_binary.txt"

ORDINAL_MAPS = {
    "conclusion_novelty": {
        "Copy": 1,
        "Paraphrase": 2,
        "Moderate": 3,
        "Insightful": 4,
    },
    "conclusion_relevance_score": {
        "Mostly irrelevant": 1,
        "Partially relevant": 2,
        "Mostly relevant": 3,
        "All relevant": 4,
    },
    "conclusion_validity": {
        "Does not follow": 1,
        "Weakly follows": 2,
        "Mostly follows": 3,
        "Clearly follows": 4,
    },
    "format_adherence": {
        "Complete failure": 1,
        "Partial failure": 2,
        "Minor errors": 3,
        "Perfect": 4,
    },
    "human_alignment_1": {
        "Unrelated": 1,
        "Conclusion only": 2,
        "Different focus": 3,
        "Strong match": 4,
    },
    "human_alignment_2": {
        "Unrelated": 1,
        "Conclusion only": 2,
        "Different focus": 3,
        "Strong match": 4,
    },
    "premise_impact": {
        "Most premises orphaned": 1,
        "Some premises orphaned": 2,
        "Most premises linked": 3,
        "All premises linked": 4,
    },
    "premise_relevance_score": {
        "Mostly irrelevant": 1,
        "Partially relevant": 2,
        "Mostly relevant": 3,
        "All relevant": 4,
    },
    "quantity_compliance": {
        "Ignores all limits": 1,
        "More than 2 counts off": 2,
        "2 or less than 2 counts off": 3,
        "All counts correct": 4,
    },
    "visual_grounding": {
        "Heavy external": 1,
        "Some external": 2,
        "Minor external": 3,
        "Strictly visual": 4,
    },
}

BINARY_LABELS = ["Low (1-2)", "High (3-4)"]


def to_binary_category(metric: str, label: str):
    score = ORDINAL_MAPS[metric].get(label)
    if score is None:
        return None
    return "Low (1-2)" if score in (1, 2) else "High (3-4)"


with open(FILE_RATER_1, "r", encoding="utf-8") as f:
    data1 = json.load(f)["evaluations"]

with open(FILE_RATER_2, "r", encoding="utf-8") as f:
    data2 = json.load(f)["evaluations"]

common_items = sorted(set(data1.keys()) & set(data2.keys()), key=lambda x: int(x))

total_agreements = 0
total_disagreements = 0
summary_rows = []
output_lines = []

for metric in ORDINAL_MAPS:
    y1, y2 = [], []

    for item_id in common_items:
        common_models = sorted(set(data1[item_id].keys()) & set(data2[item_id].keys()))
        for model in common_models:
            raw1 = data1[item_id][model].get(metric)
            raw2 = data2[item_id][model].get(metric)
            if raw1 is None or raw2 is None:
                continue

            b1 = to_binary_category(metric, raw1)
            b2 = to_binary_category(metric, raw2)
            if b1 is not None and b2 is not None:
                y1.append(b1)
                y2.append(b2)

    if not y1:
        continue

    matrix = pd.crosstab(
        pd.Series(y1, name="Amirmasoud"),
        pd.Series(y2, name="Ghazal"),
        dropna=False,
    ).reindex(index=BINARY_LABELS, columns=BINARY_LABELS, fill_value=0)

    n_total = len(y1)
    n_agree = sum(a == b for a, b in zip(y1, y2))
    n_disagree = n_total - n_agree
    pct_agree = (n_agree / n_total) * 100
    kappa = cohen_kappa_score(y1, y2, labels=BINARY_LABELS)
    kappa_str = "NaN (constant)" if math.isnan(kappa) else f"{kappa:.4f}"

    total_agreements += n_agree
    total_disagreements += n_disagree

    summary_rows.append({
        "Metric": metric,
        "Total": n_total,
        "Agreements": n_agree,
        "Disagreements": n_disagree,
        "Agreement %": round(pct_agree, 2),
        "Binary Kappa": kappa_str,
    })

    output_lines.append("=" * 70)
    output_lines.append(f"Metric: {metric} (Binary: 1-2 vs 3-4)")
    output_lines.append(
        f"Agreements: {n_agree} | Disagreements: {n_disagree} | "
        f"Total: {n_total} | Kappa: {kappa_str}"
    )
    output_lines.append("-" * 70)
    output_lines.append(matrix.to_string())
    output_lines.append("")

# Overall Summary
output_lines.append("=" * 70)
output_lines.append("OVERALL BINARY SUMMARY (1-2 vs 3-4)")
output_lines.append("=" * 70)
summary_df = pd.DataFrame(summary_rows)
output_lines.append(summary_df.to_string(index=False))

grand_total = total_agreements + total_disagreements
output_lines.append("")
output_lines.append("Pooled Totals Across All Binary Metrics:")
output_lines.append(f"  Agreements:    {total_agreements} ({total_agreements / grand_total * 100:.2f}%)")
output_lines.append(f"  Disagreements: {total_disagreements} ({total_disagreements / grand_total * 100:.2f}%)")
output_lines.append(f"  Total Ratings: {grand_total}")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"Binary kappa results saved to {OUTPUT_FILE}")