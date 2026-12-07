import json
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. File paths & ordinal mappings for your evaluation categories
# ---------------------------------------------------------------------------
FILE_RATER_1 = Path("dataset/evaluations Amirmasoud.json")
FILE_RATER_2 = Path("dataset/evaluations Ghazal.json")
RATER_1_NAME = "Amirmasoud"
RATER_2_NAME = "Ghazal"

# Full 4-point ordinal rubric mappings (matches calculate_inter_rater_agreement.py)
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


# ---------------------------------------------------------------------------
# 2. Agreement math: Exact, Within-1, Weighted Kappa, and Gwet's AC2
# ---------------------------------------------------------------------------
def evaluate_pair(
    r1: np.ndarray,
    r2: np.ndarray,
    scale_min: float,
    scale_max: float,
    weight_type: str = "linear",
) -> dict:
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    valid = ~(np.isnan(r1) | np.isnan(r2))
    r1, r2 = r1[valid], r2[valid]
    n = len(r1)
    if n == 0:
        return {}

    span = float(scale_max - scale_min)
    if span <= 0:
        span = 1.0

    # Full integer categories across the defined scale (fallback to observed sorted values if wide)
    if np.isfinite(scale_min) and np.isfinite(scale_max) and (scale_max - scale_min) <= 20:
        cats = np.arange(int(np.floor(scale_min)), int(np.ceil(scale_max)) + 1, dtype=float)
    else:
        cats = np.sort(np.unique(np.concatenate([r1, r2])))
    q = len(cats)

    if weight_type == "linear":
        pair_weights = 1.0 - np.abs(r1 - r2) / span
        W = 1.0 - np.abs(cats[:, None] - cats[None, :]) / span
    elif weight_type == "quadratic":
        pair_weights = 1.0 - ((r1 - r2) / span) ** 2
        W = 1.0 - ((cats[:, None] - cats[None, :]) / span) ** 2
    else:
        raise ValueError("weight_type must be 'linear' or 'quadratic'")

    p_o = float(np.mean(pair_weights))
    exact_agree = float(np.mean(r1 == r2))
    within_1_agree = float(np.mean(np.abs(r1 - r2) <= 1))

    pi1 = np.array([np.mean(r1 == c) for c in cats])
    pi2 = np.array([np.mean(r2 == c) for c in cats])
    pi_avg = 0.5 * (pi1 + pi2)

    # Weighted Cohen's Kappa
    p_e_kappa = float(np.sum(W * np.outer(pi1, pi2)))
    kappa_w = np.nan if np.isclose(1.0 - p_e_kappa, 0.0) else (p_o - p_e_kappa) / (1.0 - p_e_kappa)

    # Gwet's AC2 (chance agreement uses average marginal proportions & total off-diagonal weight)
    off_diag_weight_sum = float(np.sum(W) - np.trace(W))
    if q > 1 and not np.isclose(off_diag_weight_sum, 0.0):
        p_e_ac2 = (off_diag_weight_sum / (q * (q - 1))) * float(np.sum(pi_avg * (1.0 - pi_avg)))
        ac2 = np.nan if np.isclose(1.0 - p_e_ac2, 0.0) else (p_o - p_e_ac2) / (1.0 - p_e_ac2)
    else:
        ac2 = 1.0 if np.isclose(p_o, 1.0) else 0.0

    return {
        "n": n,
        f"mean_{RATER_1_NAME}": float(np.mean(r1)),
        f"mean_{RATER_2_NAME}": float(np.mean(r2)),
        "exact_agree_%": exact_agree * 100.0,
        "within_1_agree_%": within_1_agree * 100.0,
        "weighted_obs_agree": p_o,
        f"weighted_kappa ({weight_type})": float(kappa_w),
        f"gwets_ac2 ({weight_type})": float(ac2),
        "ac2_minus_kappa": float(ac2 - kappa_w) if not np.isnan(kappa_w) else np.nan,
    }


# ---------------------------------------------------------------------------
# 3. Load data, compute category distributions, and run agreement summary
# ---------------------------------------------------------------------------
def main(weight_type: str = "linear"):
    d1 = json.loads(FILE_RATER_1.read_text(encoding="utf-8"))["evaluations"]
    d2 = json.loads(FILE_RATER_2.read_text(encoding="utf-8"))["evaluations"]

    shared_items = sorted(set(d1.keys()) & set(d2.keys()), key=lambda x: int(x) if x.isdigit() else x)

    dist_rows = []
    summary_rows = []

    # A) Mapped ordinal string metrics
    for metric, label_to_score in ORDINAL_MAPS.items():
        score_to_label = {v: k for k, v in label_to_score.items()}
        s_min, s_max = min(label_to_score.values()), max(label_to_score.values())

        r1_vals, r2_vals = [], []
        for item in shared_items:
            for model in sorted(set(d1[item].keys()) & set(d2[item].keys())):
                v1 = d1[item][model].get(metric)
                v2 = d2[item][model].get(metric)
                if v1 in label_to_score and v2 in label_to_score:
                    r1_vals.append(label_to_score[v1])
                    r2_vals.append(label_to_score[v2])

        r1_arr, r2_arr = np.array(r1_vals, dtype=float), np.array(r2_vals, dtype=float)

        # Category frequency distribution per rater
        for score in sorted(score_to_label.keys()):
            c1 = int(np.sum(r1_arr == score))
            c2 = int(np.sum(r2_arr == score))
            dist_rows.append({
                "metric": metric,
                "score": score,
                "category": score_to_label[score],
                f"{RATER_1_NAME}_count": c1,
                f"{RATER_1_NAME}_%": round(c1 / len(r1_arr) * 100.0, 1) if len(r1_arr) else 0.0,
                f"{RATER_2_NAME}_count": c2,
                f"{RATER_2_NAME}_%": round(c2 / len(r2_arr) * 100.0, 1) if len(r2_arr) else 0.0,
            })

        metrics_res = evaluate_pair(r1_arr, r2_arr, s_min, s_max, weight_type=weight_type)
        if metrics_res:
            summary_rows.append({"metric": metric, **metrics_res})

    # B) Pooled numeric premise_coverage_* fields (fixed 0-100% scale)
    #    1. conclusion_level: all premise_coverage_k pooled across images & models
    #    2. item_model_mean: averaged per (item, model) pair for equal weighting
    cov_records = []
    for item in shared_items:
        for model in sorted(set(d1[item].keys()) & set(d2[item].keys())):
            a1, a2 = d1[item][model], d2[item][model]
            cov_keys = sorted(
                k for k in (set(a1.keys()) & set(a2.keys()))
                if k.startswith("premise_coverage_")
            )
            for col in cov_keys:
                v1, v2 = a1[col], a2[col]
                if (
                    isinstance(v1, (int, float))
                    and not isinstance(v1, bool)
                    and isinstance(v2, (int, float))
                    and not isinstance(v2, bool)
                    and np.isfinite(v1)
                    and np.isfinite(v2)
                ):
                    cov_records.append((item, model, col, float(v1), float(v2)))

    if cov_records:
        cov_df = pd.DataFrame(cov_records, columns=["item_id", "model", "key", "r1", "r2"])

        # Conclusion-level pooled coverage (0-100% scale)
        conc_res = evaluate_pair(
            cov_df["r1"].to_numpy(),
            cov_df["r2"].to_numpy(),
            scale_min=0.0,
            scale_max=100.0,
            weight_type=weight_type,
        )
        if conc_res:
            summary_rows.append({"metric": "premise_coverage_conclusion_level", **conc_res})

        # Item-model mean coverage (0-100% scale)
        agg_df = cov_df.groupby(["item_id", "model"], as_index=False)[["r1", "r2"]].mean()
        agg_res = evaluate_pair(
            agg_df["r1"].to_numpy(),
            agg_df["r2"].to_numpy(),
            scale_min=0.0,
            scale_max=100.0,
            weight_type=weight_type,
        )
        if agg_res:
            summary_rows.append({"metric": "premise_coverage_item_model_mean", **agg_res})

    dist_df = pd.DataFrame(dist_rows)
    summary_df = pd.DataFrame(summary_rows)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    print(f"\n=== [{weight_type.upper()}] 1. AGREEMENT SUMMARY (Exact, Within-1, Weighted Kappa vs. Gwet's AC2) ===")
    print(summary_df.round(3).to_string(index=False))

    print(f"\n=== [{weight_type.upper()}] 2. CATEGORY FREQUENCY DISTRIBUTIONS BY METRIC ===")
    print(dist_df.to_string(index=False))

    out_dir = Path("evaluation-paper/Inter-rater agreement")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / f"agreement_summary_{weight_type}.csv"
    dist_path = out_dir / f"category_distributions_{weight_type}.csv"

    summary_df.round(4).to_csv(summary_path, index=False)
    dist_df.to_csv(dist_path, index=False)
    print(f"\nSaved '{summary_path}' and '{dist_path}'.")


if __name__ == "__main__":
    for wt in ("linear", "quadratic"):
        main(wt)
