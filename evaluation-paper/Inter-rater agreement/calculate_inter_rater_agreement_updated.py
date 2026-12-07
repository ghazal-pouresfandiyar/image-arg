import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


# ============================================================
# CONFIGURATION
# ============================================================

FILE_1 = Path("dataset/evaluations Amirmasoud.json")
FILE_2 = Path("dataset/evaluations Ghazal.json")

OUTPUT_FILE = Path(
    "evaluation-paper/Inter-rater agreement/agreement_report.txt"
)

IGNORE_KEYS = {"comment"}

N_BOOTSTRAP = 2000
RANDOM_SEED = 42

# Explicit ordinal mapping.
# Higher score = better evaluation outcome.

SCALE_SCORES = {
    "format_adherence": {
        "Complete failure": 1,
        "Partial failure": 2,
        "Minor errors": 3,
        "Perfect": 4,
    },
    "quantity_compliance": {
        "Ignores all limits": 1,
        "More than 2 counts off": 2,
        "2 or less than 2 counts off": 3,
        "All counts correct": 4,
    },
    "premise_relevance_score": {
        "Mostly irrelevant": 1,
        "Partially relevant": 2,
        "Mostly relevant": 3,
        "All relevant": 4,
    },
    "premise_impact": {
        "Most premises orphaned": 1,
        "Some premises orphaned": 2,
        "Most premises linked": 3,
        "All premises linked": 4,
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
    "conclusion_novelty": {
        "Copy": 1,
        "Paraphrase": 2,
        "Moderate": 3,
        "Insightful": 4,
    },
    "visual_grounding": {
        "Heavy external": 1,
        "Some external": 2,
        "Minor external": 3,
        "Strictly visual": 4,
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
}

ORDINAL_DOMAIN = [1, 2, 3, 4]


# ============================================================
# DATA LOADING
# ============================================================

def natural_key(value):
    """Sort numeric IDs numerically and other IDs alphabetically."""
    value = str(value)
    return (0, int(value)) if value.isdigit() else (1, value)


def load_evals(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return data.get("evaluations", data)


# ============================================================
# BASIC STATISTICS
# ============================================================

def safe_round(value, digits=3):
    if pd.isna(value):
        return np.nan
    return round(float(value), digits)


def distance_metrics(s1, s2):
    """Calculate exact agreement and ordinal disagreement distances."""

    diffs = np.abs(s1 - s2)

    return {
        "n": len(diffs),
        "mean_1": safe_round(np.mean(s1), 2),
        "mean_2": safe_round(np.mean(s2), 2),
        "exact_agreement_pct": safe_round(
            np.mean(diffs == 0) * 100, 2
        ),
        "mean_absolute_difference": safe_round(
            np.mean(diffs), 3
        ),
        "dist_1_pct": safe_round(
            np.mean(diffs == 1) * 100, 2
        ),
        "dist_2_pct": safe_round(
            np.mean(diffs == 2) * 100, 2
        ),
        "dist_3_pct": safe_round(
            np.mean(diffs == 3) * 100, 2
        ),
    }


def extra_stats(s1, s2):
    d = s1 - s2
    return {
        "within_one_pct": round(np.mean(np.abs(d) <= 1) * 100, 2),
        "mean_diff_r1_minus_r2": round(float(np.mean(d)), 3),
    }


# ============================================================
# WEIGHTED COHEN'S KAPPA
# ============================================================

def weighted_kappa(s1, s2, weights="linear"):
    """
    Cohen's Kappa for two annotators.
    Linear weighting is the primary measure.
    """

    if len(s1) == 0:
        return np.nan

    try:
        return float(
            cohen_kappa_score(
                s1.astype(int),
                s2.astype(int),
                labels=ORDINAL_DOMAIN,
                weights=weights,
            )
        )
    except (ValueError, ZeroDivisionError):
        return np.nan


# ============================================================
# CLUSTER BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def cluster_bootstrap_ci(
    values,
    clusters,
    statistic,
    n_bootstrap=N_BOOTSTRAP,
):
    """
    Percentile bootstrap CI, resampling image IDs as clusters.

    This preserves observations belonging to the same image
    when multiple models or conclusions are evaluated.
    """

    values = np.asarray(values)
    clusters = np.asarray(clusters)

    unique_clusters = np.unique(clusters)

    if len(unique_clusters) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(RANDOM_SEED)
    estimates = []

    for _ in range(n_bootstrap):

        sampled_clusters = rng.choice(
            unique_clusters,
            size=len(unique_clusters),
            replace=True,
        )

        indices = np.concatenate([
            np.where(clusters == cluster)[0]
            for cluster in sampled_clusters
        ])

        estimate = statistic(values[indices])

        if np.isfinite(estimate):
            estimates.append(estimate)

    if len(estimates) < n_bootstrap * 0.5:
        return np.nan, np.nan

    lower, upper = np.percentile(estimates, [2.5, 97.5])

    return float(lower), float(upper)


def kappa_ci(s1, s2, clusters, weights="linear"):
    """Bootstrap 95% CI for weighted Cohen's Kappa."""

    values = np.column_stack([s1, s2])

    def statistic(sample):
        return weighted_kappa(
            sample[:, 0],
            sample[:, 1],
            weights=weights,
        )

    return cluster_bootstrap_ci(
        values,
        clusters,
        statistic,
    )


# ============================================================
# INTRACLASS CORRELATION COEFFICIENT
# ============================================================

def icc_2_1(values):
    """
    ICC(2,1): Two-way random effects,
    absolute agreement, single measurement.

    Input shape: (number of observations, 2 annotators)
    """

    values = np.asarray(values, dtype=float)

    n, k = values.shape

    if n < 2 or k != 2:
        return np.nan

    grand_mean = np.mean(values)
    row_means = np.mean(values, axis=1)
    col_means = np.mean(values, axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)

    ss_total = np.sum((values - grand_mean) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denominator = (
        ms_rows
        + (k - 1) * ms_error
        + (k / n) * (ms_cols - ms_error)
    )

    if np.isclose(denominator, 0):
        return np.nan

    return float((ms_rows - ms_error) / denominator)


def icc_ci(values, clusters):
    """Cluster-bootstrap 95% CI for ICC(2,1)."""

    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)

    unique_clusters = np.unique(clusters)

    if len(unique_clusters) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(RANDOM_SEED)
    estimates = []

    for _ in range(N_BOOTSTRAP):

        sampled_clusters = rng.choice(
            unique_clusters,
            size=len(unique_clusters),
            replace=True,
        )

        indices = np.concatenate([
            np.where(clusters == cluster)[0]
            for cluster in sampled_clusters
        ])

        estimate = icc_2_1(values[indices])

        if np.isfinite(estimate):
            estimates.append(estimate)

    if len(estimates) < N_BOOTSTRAP * 0.5:
        return np.nan, np.nan

    return tuple(
        float(x)
        for x in np.percentile(estimates, [2.5, 97.5])
    )


# ============================================================
# ORDINAL METRIC EVALUATION
# ============================================================

def evaluate_ordinal(records):

    rows = []
    unknown_labels = {}

    for metric, observations in sorted(records.items()):

        valid_pairs = []
        clusters = []

        for item_id, v1, v2 in observations:

            mapping = SCALE_SCORES[metric]

            if v1 not in mapping or v2 not in mapping:

                unknown_labels.setdefault(metric, set())

                if v1 not in mapping:
                    unknown_labels[metric].add(v1)

                if v2 not in mapping:
                    unknown_labels[metric].add(v2)

                continue

            valid_pairs.append((
                mapping[v1],
                mapping[v2],
            ))

            clusters.append(item_id)

        if not valid_pairs:
            continue

        s1 = np.array([p[0] for p in valid_pairs])
        s2 = np.array([p[1] for p in valid_pairs])
        clusters = np.asarray(clusters)

        # Primary statistic
        linear_kappa = weighted_kappa(
            s1, s2, weights="linear"
        )

        linear_ci = kappa_ci(
            s1, s2, clusters, weights="linear"
        )

        # Supplementary statistic
        quadratic_kappa = weighted_kappa(
            s1, s2, weights="quadratic"
        )

        stats = distance_metrics(s1, s2)
        stats.update(extra_stats(s1, s2))

        rows.append({
            "metric": metric,
            **stats,
            "linear_weighted_kappa": safe_round(
                linear_kappa
            ),
            "linear_kappa_CI_lower": safe_round(
                linear_ci[0]
            ),
            "linear_kappa_CI_upper": safe_round(
                linear_ci[1]
            ),
            "quadratic_weighted_kappa": safe_round(
                quadratic_kappa
            ),
            "excluded_invalid_pairs": (
                len(observations) - len(valid_pairs)
            ),
        })

    return pd.DataFrame(rows), unknown_labels


# ============================================================
# PREMISE COVERAGE EVALUATION
# ============================================================

def _coverage_stats(values, clusters, unit_label):
    """Compute agreement statistics for numeric premise coverage (0-100%)."""

    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)

    icc = icc_2_1(values)
    ci = icc_ci(values, clusters)
    diffs = np.abs(values[:, 0] - values[:, 1])

    return {
        "unit": unit_label,
        "n": len(values),
        "mean_1_pct": safe_round(np.mean(values[:, 0]), 2),
        "mean_2_pct": safe_round(np.mean(values[:, 1]), 2),
        "ICC_2_1_absolute_agreement": safe_round(icc),
        "ICC_CI_lower": safe_round(ci[0]),
        "ICC_CI_upper": safe_round(ci[1]),
        "MAE_pct_points": safe_round(np.mean(diffs), 2),
        "RMSE_pct_points": safe_round(np.sqrt(np.mean(diffs ** 2)), 2),
        "exact_agreement_pct": safe_round(np.mean(diffs == 0) * 100, 2),
        "within_1pct_agreement_pct": safe_round(np.mean(diffs <= 1.0) * 100, 2),
    }


def evaluate_coverage(records):
    """
    Evaluate premise coverage at two complementary levels:
      1. conclusion_level: every premise_coverage_k is one observation
         (cluster-bootstrapped by item_id).
      2. item_model_mean: average coverage across conclusions per
         (item_id, model) pair so each pair gets equal weight regardless
         of how many conclusions the model produced.
    """

    if not records:
        return None

    # Each record: item_id, model, conclusion_key, rater1, rater2
    conc_values = np.array(
        [[r[3], r[4]] for r in records],
        dtype=float,
    )
    conc_clusters = np.array([r[0] for r in records])
    conc_summary = _coverage_stats(
        conc_values,
        conc_clusters,
        "conclusion_level",
    )

    df = pd.DataFrame(
        records,
        columns=["item_id", "model", "key", "r1", "r2"],
    )
    agg = df.groupby(["item_id", "model"], as_index=False)[["r1", "r2"]].mean()
    agg_values = agg[["r1", "r2"]].to_numpy(dtype=float)
    agg_clusters = agg["item_id"].to_numpy()
    agg_summary = _coverage_stats(
        agg_values,
        agg_clusters,
        "item_model_mean",
    )

    return pd.DataFrame([conc_summary, agg_summary])


# ============================================================
# COLLECT ANNOTATIONS
# ============================================================

def collect_records(eval1, eval2, model_filter=None):

    shared_items = sorted(
        set(eval1.keys()) & set(eval2.keys()),
        key=natural_key,
    )

    ordinal_records = {}
    coverage_records = []

    for item_id in shared_items:

        m1_dict = eval1[item_id]
        m2_dict = eval2[item_id]

        models = sorted(
            set(m1_dict.keys()) & set(m2_dict.keys())
        )

        if model_filter:
            models = [
                m for m in models if m == model_filter
            ]

        for model in models:

            a1 = m1_dict[model]
            a2 = m2_dict[model]

            shared_keys = set(a1.keys()) & set(a2.keys())

            # Premise Coverage
            cov_keys = sorted(
                k for k in shared_keys
                if k.startswith("premise_coverage_")
            )

            for key in cov_keys:

                v1, v2 = a1[key], a2[key]

                if (
                    isinstance(v1, (int, float))
                    and not isinstance(v1, bool)
                    and isinstance(v2, (int, float))
                    and not isinstance(v2, bool)
                    and np.isfinite(v1)
                    and np.isfinite(v2)
                ):
                    coverage_records.append((
                        item_id,
                        model,
                        key,
                        float(v1),
                        float(v2),
                    ))

            # Ordinal metrics only
            for metric in SCALE_SCORES:

                if metric not in shared_keys:
                    continue

                v1, v2 = a1[metric], a2[metric]

                if v1 is None or v2 is None:
                    continue

                ordinal_records.setdefault(
                    metric, []
                ).append((
                    item_id,
                    str(v1),
                    str(v2),
                ))

    return ordinal_records, coverage_records


# ============================================================
# REPORT GENERATION
# ============================================================

def evaluate_dataset(eval1, eval2, model_filter=None):

    ordinal_records, coverage_records = collect_records(
        eval1,
        eval2,
        model_filter,
    )

    ordinal_df, unknown_labels = evaluate_ordinal(
        ordinal_records
    )

    coverage_summary = evaluate_coverage(
        coverage_records
    )

    return ordinal_df, coverage_summary, unknown_labels


def main():

    eval1 = load_evals(FILE_1)
    eval2 = load_evals(FILE_2)

    buffer = io.StringIO()

    def log(message=""):
        print(message)
        buffer.write(message + "\n")

    log("=" * 75)
    log("INTER-RATER AGREEMENT REPORT")
    log("Primary ordinal measure: Linear Weighted Cohen's Kappa")
    log("Coverage measure: ICC(2,1), absolute agreement (conclusion & item-model)")
    log("=" * 75)

    # --------------------------------------------------------
    # ALL MODELS
    # --------------------------------------------------------

    log("\n=== ALL MODELS ===")

    df, coverage, unknowns = evaluate_dataset(
        eval1, eval2
    )

    log("\nORDINAL METRICS")
    log(df.to_string(index=False) if not df.empty else "No data")

    log("\nPREMISE COVERAGE")
    log(
        coverage.to_string(index=False)
        if coverage is not None and not coverage.empty
        else "No coverage data"
    )

    if unknowns:
        log("\nWARNING: UNKNOWN ANNOTATION LABELS")
        for metric, labels in unknowns.items():
            log(f"{metric}: {sorted(labels)}")

    # --------------------------------------------------------
    # PER MODEL
    # --------------------------------------------------------

    shared_items = set(eval1.keys()) & set(eval2.keys())

    models = sorted({
        model
        for item_id in shared_items
        for model in (
            set(eval1[item_id].keys())
            & set(eval2[item_id].keys())
        )
    })

    for model in models:

        log("\n" + "=" * 75)
        log(f"MODEL: {model}")
        log("=" * 75)

        m_df, m_coverage, m_unknowns = evaluate_dataset(
            eval1,
            eval2,
            model_filter=model,
        )

        log("\nORDINAL METRICS")
        log(
            m_df.to_string(index=False)
            if not m_df.empty else "No data"
        )

        log("\nPREMISE COVERAGE")
        log(
            m_coverage.to_string(index=False)
            if m_coverage is not None and not m_coverage.empty
            else "No coverage data"
        )

        if m_unknowns:
            log("\nWARNING: UNKNOWN ANNOTATION LABELS")
            for metric, labels in m_unknowns.items():
                log(f"{metric}: {sorted(labels)}")

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FILE.write_text(
        buffer.getvalue(),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
