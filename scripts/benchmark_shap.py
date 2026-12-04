"""Evaluate permutation SHAP configurations.

Compare candidate configurations with different background sizes and
permutation rounds against a larger reference configuration on fixed
validation or test rows. Evaluate background representativeness, top-five
explanation stability, contribution direction and size, additivity, and
single-row latency. Measure first-call latency separately. Summarize
subsequent-call latency with P50, P90, and P95.

Historical preliminary screen:
    Before the current Stage 1, an exploratory run tested background sizes
    [50, 100, 200, 300] with 3, 6, and 12 permutation rounds. Backgrounds with 
    200 rows or fewer failed the 10% representativeness gate. Additional
    rounds increased latency without meaningful stability gains. These findings
    motivated the current Stage 1 grid. The preliminary screen is not a CLI mode. 
    Its outputs are:

        models/shap_benchmark_stage1_initial_results.csv
        models/shap_benchmark_stage1_initial_reference.csv

Modes:
    smoke:
        Check the complete evaluation path on two rows. Print a compact
        diagnostic summary without saving files.

    stage1:
        Screen the full candidate grid on 20 validation rows.

    stage2:
        Evaluate three shortlisted configurations on 100 validation rows that
        are separate from the Stage 1 rows.

    test:
        Run the final evaluation of the fixed production configuration on 100
        test rows. 

Outputs:
    Stage 1, Stage 2, and test modes save two CSV files:

        models/shap_benchmark_<mode>_results.csv
        models/shap_benchmark_<mode>_reference.csv

    The results file stores configuration, validation, explanation-stability,
    additivity, and latency metrics. The reference file stores the background
    summary and latency metrics for the larger reference configuration. Both
    files include permutation rounds, derived max_evals, first-call latency,
    and subsequent-call P50, P90, and P95. Individual subsequent-call timings
    are used to calculate the percentiles but are not saved.

    After the selected configuration passes the final test evaluation, test
    mode also saves the exact evaluated production artifacts:

        app/data/shap_background.joblib
        app/data/shap_metadata.json

For the detailed evaluation rationale and selection criteria, see the
"SHAP Benchmarking" section in notebooks/2_modeling.py.

Usage:
    ./.venv-train/Scripts/python scripts/benchmark_shap.py smoke
    ./.venv-train/Scripts/python scripts/benchmark_shap.py stage1
    ./.venv-train/Scripts/python scripts/benchmark_shap.py stage2
    ./.venv-train/Scripts/python scripts/benchmark_shap.py test
"""

from argparse import ArgumentParser
import json
import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.constants import (
    PIPELINE_BINARY_FEATURES,
    PIPELINE_NOMINAL_FEATURES,
    PIPELINE_NUMERICAL_FEATURES,
    RANDOM_STATE,
    WEIGHT_COLUMN,
)
from src.modeling import (
    TRAIN_PREPROCESSOR_INPUT_DATA_PATH,
    VAL_PREPROCESSOR_INPUT_DATA_PATH,
    TEST_PREPROCESSOR_INPUT_DATA_PATH,
    load_model,
)
from src.prediction import CostPredictor
from src.explainability import (
    build_shap_explainer,
    calculate_max_evals,
    calculate_shap_explanation,
)


PREPROCESSOR_PATH = Path("models/preprocessor.joblib")
MODEL_PATH = Path("models/xgb_quantile_model.joblib")
RESULTS_DIR = Path("models")
APP_DATA_DIR = Path("app/data")
SHAP_BACKGROUND_PATH = APP_DATA_DIR / "shap_background.joblib"
SHAP_METADATA_PATH = APP_DATA_DIR / "shap_metadata.json"

SHAP_INPUT_FEATURES = (
    PIPELINE_NUMERICAL_FEATURES
    + PIPELINE_NOMINAL_FEATURES
    + PIPELINE_BINARY_FEATURES
)
SHAP_BASELINE_REL_DIFF_MAX = 0.10

SHAP_TOP_K = 5
SHAP_MIN_TOP_5_MATCHES = 4
SHAP_MIN_TOP_5_MATCH_ROW_SHARE = 0.90
SHAP_MATERIAL_CONTRIBUTION_MIN_2023_USD = 25.0
SHAP_MEDIAN_TOP_5_ABS_DELTA_MAX_2023_USD = 25.0
SHAP_ADDITIVITY_ABS_ERROR_MAX_2023_USD = 0.01

SHAP_STAGE_1_ROWS = 20
SHAP_STAGE_2_ROWS = 100
SHAP_TEST_ROWS = 100

# Each configuration is (background_size, permutation_rounds).
SHAP_STAGE_1_BACKGROUND_SIZES = [225, 250, 275, 300]
SHAP_STAGE_1_PERMUTATION_ROUNDS = [1, 2, 3]
SHAP_STAGE_1_CANDIDATES = [
    (background_size, permutation_rounds)
    for background_size in SHAP_STAGE_1_BACKGROUND_SIZES
    for permutation_rounds in SHAP_STAGE_1_PERMUTATION_ROUNDS
]

# Shortlist selected after reviewing Stage 1.
SHAP_STAGE_2_CANDIDATES = [
    (225, 1),
    (250, 1),
    (225, 2),
]

# Production configuration selected after reviewing Stage 2.
SHAP_SELECTED_BACKGROUND_SIZE = 225
SHAP_SELECTED_PERMUTATION_ROUNDS = 1
SHAP_SELECTED_CONFIGURATION = (
    SHAP_SELECTED_BACKGROUND_SIZE,
    SHAP_SELECTED_PERMUTATION_ROUNDS,
)

SHAP_REFERENCE_BACKGROUND_SIZE = 500
SHAP_REFERENCE_PERMUTATION_ROUNDS = 24

# The smoke test checks the complete code path without running Stage 1.
SHAP_SMOKE_ROWS = 2
SHAP_SMOKE_CANDIDATES = [(300, 1)]
SHAP_SMOKE_REFERENCE_BACKGROUND_SIZE = 500
SHAP_SMOKE_REFERENCE_PERMUTATION_ROUNDS = 2

# Loaded once in main and used by the SHAP prediction function.
predictor = None
X_train_preprocessor_input = None
w_train = None
training_baseline = None
X_shap_first_call = None


def create_and_validate_shap_background(background_size):
    """Create one weighted background and validate its q50 baseline."""
    background = X_train_preprocessor_input.sample(
        n=background_size,
        weights=w_train,
        replace=True,
        random_state=RANDOM_STATE,
    )
    background_baseline = predictor.predict_median_cost(background).mean()
    baseline_absolute_relative_difference = abs(
        background_baseline / training_baseline - 1
    )
    return {
        "background": background,
        "baseline_2023_usd": background_baseline,
        "baseline_absolute_relative_difference": (
            baseline_absolute_relative_difference
        ),
        "baseline_validation_passed": (
            baseline_absolute_relative_difference
            <= SHAP_BASELINE_REL_DIFF_MAX
        ),
    }


def build_shap_metadata(background_info, test_result):
    """Describe the exact SHAP background and explainer configuration."""
    background_baseline = float(background_info["baseline_2023_usd"])
    relative_difference = background_baseline / training_baseline - 1
    return {
        "schema_version": 1,
        "artifacts": {
            "model": str(MODEL_PATH).replace("\\", "/"),
            "preprocessor": str(PREPROCESSOR_PATH).replace("\\", "/"),
            "background": str(SHAP_BACKGROUND_PATH).replace("\\", "/"),
        },
        "data_source": "MEPS 2023 (HC-251), training split",
        "reference_population": (
            "U.S. civilian noninstitutionalized adults represented by "
            "MEPS training rows"
        ),
        "explained_output": {
            "quantile": "q50",
            "meaning": (
                "plan-around estimate, predicted median out-of-pocket cost"
            ),
            "unit": "USD",
            "currency_year": 2023,
            "postprocessed": True,
            "inflation_adjusted": False,
        },
        "background_sample": {
            "feature_set": "preprocessor_input",
            "feature_count": len(SHAP_INPUT_FEATURES),
            "rows": len(background_info["background"]),
            "sampling_method": (
                "weighted sample with replacement using PERWT23F"
            ),
            "random_state": RANDOM_STATE,
        },
        "explainer_contract": {
            "algorithm": "permutation",
            "permutation_rounds": int(test_result["permutation_rounds"]),
            "max_evals": int(test_result["max_evals"]),
            "prediction_function": "predict_median_cost",
            "input_feature_set": "preprocessor_input",
            "input_feature_count": len(SHAP_INPUT_FEATURES),
            "prediction_pipeline": [
                {
                    "operation": "preprocess",
                    "artifact_ref": "preprocessor",
                    "output_feature_set": "model_ready",
                    "output_feature_count": 40,
                },
                {
                    "operation": "predict_quantiles",
                    "artifact_ref": "model",
                    "outputs": ["q25", "q50", "q75", "q90"],
                    "includes_inverse_target_transformation": True,
                },
                {
                    "operation": "postprocess_quantiles",
                    "rules": ["non_negative", "monotonic"],
                },
                {
                    "operation": "select_quantile",
                    "quantile": "q50",
                },
            ],
        },
        "background_validation": {
            "method": "baseline_relative_difference",
            "comparison": (
                "compare mean postprocessed q50 of background vs. full "
                "training data"
            ),
            "background_baseline_2023_usd": background_baseline,
            "weighted_training_baseline_2023_usd": float(training_baseline),
            "relative_difference": relative_difference,
            "absolute_relative_difference": abs(relative_difference),
            "max_allowed_absolute_relative_difference": (
                SHAP_BASELINE_REL_DIFF_MAX
            ),
            "passed": bool(
                test_result["background_baseline_validation_passed"]
            ),
        },
        "final_test_evaluation": {
            "results": "models/shap_benchmark_test_results.csv",
            "reference": "models/shap_benchmark_test_reference.csv",
            "rows": SHAP_TEST_ROWS,
            "reference_configuration": {
                "background_size": SHAP_REFERENCE_BACKGROUND_SIZE,
                "permutation_rounds": SHAP_REFERENCE_PERMUTATION_ROUNDS,
                "max_evals": calculate_max_evals(
                    SHAP_REFERENCE_PERMUTATION_ROUNDS,
                    len(SHAP_INPUT_FEATURES),
                ),
            },
            "explanation_stability": {
                "share_rows_with_at_least_4_of_5_matches": float(
                    test_result["share_rows_with_at_least_4_of_5_matches"]
                ),
                "min_required_share": SHAP_MIN_TOP_5_MATCH_ROW_SHARE,
                "material_direction_reversal_count": int(
                    test_result["material_direction_reversal_count"]
                ),
                "median_matched_top_5_abs_delta_2023_usd": float(
                    test_result[
                        "median_matched_top_5_abs_delta_2023_usd"
                    ]
                ),
                "max_allowed_median_matched_top_5_abs_delta_2023_usd": (
                    SHAP_MEDIAN_TOP_5_ABS_DELTA_MAX_2023_USD
                ),
                "passed": bool(test_result["explanation_stability_passed"]),
            },
            "additivity": {
                "p95_absolute_error_2023_usd": float(
                    test_result["p95_additivity_abs_error_2023_usd"]
                ),
                "max_allowed_p95_absolute_error_2023_usd": (
                    SHAP_ADDITIVITY_ABS_ERROR_MAX_2023_USD
                ),
                "passed": bool(
                    float(test_result["p95_additivity_abs_error_2023_usd"])
                    <= SHAP_ADDITIVITY_ABS_ERROR_MAX_2023_USD
                ),
            },
            "passed": True,
        },
    }


def persist_production_shap_artifacts(background_info, test_result):
    """Save the exact background only after its final test gates pass."""
    final_evaluation_passed = (
        bool(test_result["background_baseline_validation_passed"])
        and bool(test_result["explanation_stability_passed"])
        and float(test_result["p95_additivity_abs_error_2023_usd"])
        <= SHAP_ADDITIVITY_ABS_ERROR_MAX_2023_USD
    )
    if not final_evaluation_passed:
        raise RuntimeError(
            "The selected SHAP configuration failed the final evaluation. "
            "Production SHAP artifacts were not updated."
        )

    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(background_info["background"], SHAP_BACKGROUND_PATH)
    metadata = build_shap_metadata(background_info, test_result)
    with SHAP_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")


def measure_first_call_latency(explainer, max_evals):
    """Return seconds required for the first single-row SHAP call."""
    start_time = perf_counter()
    calculate_shap_explanation(
        explainer,
        X_shap_first_call,
        max_evals=max_evals,
    )
    return perf_counter() - start_time


def explain_and_time_rows(explainer, X_rows, max_evals):
    """Return SHAP outputs and per-row subsequent-call latency."""
    shap_values = []
    shap_base_values = []
    predicted_median_costs = []
    subsequent_call_latencies_s = []

    for row_position in range(len(X_rows)):
        row_frame = X_rows.iloc[[row_position]]
        start_time = perf_counter()
        explanation = calculate_shap_explanation(
            explainer,
            row_frame,
            max_evals=max_evals,
        )
        subsequent_call_latencies_s.append(perf_counter() - start_time)
        shap_values.append(explanation.values[0])
        shap_base_values.append(
            np.asarray(explanation.base_values).reshape(-1)[0]
        )
        predicted_median_costs.append(predictor.predict_median_cost(row_frame)[0])

    return (
        np.vstack(shap_values),
        np.asarray(shap_base_values),
        np.asarray(predicted_median_costs),
        np.asarray(subsequent_call_latencies_s),
    )


def calculate_top_5_stability(shap_values, reference_shap_values):
    """Evaluate the user-facing top-five drivers against the reference."""
    overlap_counts = []
    matched_contribution_abs_differences = []
    material_direction_comparisons = 0
    material_direction_reversals = 0

    for row_position in range(reference_shap_values.shape[0]):
        reference_top_indices = np.argsort(
            np.abs(reference_shap_values[row_position])
        )[::-1][:SHAP_TOP_K]
        candidate_top_indices = np.argsort(
            np.abs(shap_values[row_position])
        )[::-1][:SHAP_TOP_K]
        matched_top_indices = np.intersect1d(
            reference_top_indices,
            candidate_top_indices,
        )

        overlap_counts.append(len(matched_top_indices))
        matched_contribution_abs_differences.extend(
            np.abs(
                shap_values[row_position, matched_top_indices]
                - reference_shap_values[
                    row_position,
                    matched_top_indices,
                ]
            )
        )

        material_matched_indices = matched_top_indices[
            np.abs(
                reference_shap_values[
                    row_position,
                    matched_top_indices,
                ]
            ) >= SHAP_MATERIAL_CONTRIBUTION_MIN_2023_USD
        ]
        material_direction_comparisons += len(material_matched_indices)
        material_direction_reversals += np.count_nonzero(
            np.sign(shap_values[row_position, material_matched_indices])
            != np.sign(
                reference_shap_values[
                    row_position,
                    material_matched_indices,
                ]
            )
        )

    overlap_counts = np.asarray(overlap_counts)
    match_row_share = np.mean(overlap_counts >= SHAP_MIN_TOP_5_MATCHES)
    median_abs_difference = (
        np.median(matched_contribution_abs_differences)
        if matched_contribution_abs_differences
        else np.nan
    )
    overlap_passed = match_row_share >= SHAP_MIN_TOP_5_MATCH_ROW_SHARE
    direction_passed = material_direction_reversals == 0
    dollar_difference_passed = (
        not np.isnan(median_abs_difference)
        and median_abs_difference
        <= SHAP_MEDIAN_TOP_5_ABS_DELTA_MAX_2023_USD
    )

    return {
        "share_rows_with_at_least_4_of_5_matches": match_row_share,
        "top_5_overlap_passed": overlap_passed,
        "material_direction_comparison_count": (
            material_direction_comparisons
        ),
        "material_direction_reversal_count": material_direction_reversals,
        "material_direction_passed": direction_passed,
        "median_matched_top_5_abs_delta_2023_usd": median_abs_difference,
        "dollar_difference_passed": dollar_difference_passed,
        "explanation_stability_passed": (
            overlap_passed
            and direction_passed
            and dollar_difference_passed
        ),
    }


def summarize_shap_configuration(
    *,
    background_size,
    permutation_rounds,
    background_info,
    first_call_latency_s,
    shap_values,
    shap_base_values,
    predicted_median_costs,
    subsequent_call_latencies_s,
    reference_shap_values,
):
    """Summarize one candidate's latency and stability metrics."""
    max_evals = calculate_max_evals(permutation_rounds, len(SHAP_INPUT_FEATURES))
    planned_mask_evaluations = max_evals
    additivity_abs_error = np.abs(
        predicted_median_costs
        - (shap_base_values + shap_values.sum(axis=1))
    )

    return {
        "background_size": background_size,
        "max_evals": max_evals,
        "permutation_rounds": permutation_rounds,
        "planned_mask_evaluations": planned_mask_evaluations,
        "estimated_synthetic_rows": (
            planned_mask_evaluations * background_size
        ),
        "background_baseline_2023_usd": (
            background_info["baseline_2023_usd"]
        ),
        "background_baseline_absolute_relative_difference": (
            background_info["baseline_absolute_relative_difference"]
        ),
        "background_baseline_validation_passed": (
            background_info["baseline_validation_passed"]
        ),
        "first_call_latency_s": first_call_latency_s,
        "subsequent_call_latencies_s": subsequent_call_latencies_s.tolist(),
        "p50_subsequent_call_latency_s": np.percentile(subsequent_call_latencies_s, 50),
        "p90_subsequent_call_latency_s": np.percentile(subsequent_call_latencies_s, 90),
        "p95_subsequent_call_latency_s": np.percentile(subsequent_call_latencies_s, 95),
        **calculate_top_5_stability(shap_values, reference_shap_values),
        "median_additivity_abs_error_2023_usd": np.median(
            additivity_abs_error
        ),
        "p95_additivity_abs_error_2023_usd": np.percentile(
            additivity_abs_error,
            95,
        ),
    }


def failed_background_result(
    background_size,
    permutation_rounds,
    background_info,
):
    """Return a visible result row when background validation fails."""
    max_evals = calculate_max_evals(permutation_rounds, len(SHAP_INPUT_FEATURES))
    planned_mask_evaluations = max_evals
    return {
        "background_size": background_size,
        "max_evals": max_evals,
        "permutation_rounds": permutation_rounds,
        "planned_mask_evaluations": planned_mask_evaluations,
        "estimated_synthetic_rows": (
            planned_mask_evaluations * background_size
        ),
        "background_baseline_2023_usd": (
            background_info["baseline_2023_usd"]
        ),
        "background_baseline_absolute_relative_difference": (
            background_info["baseline_absolute_relative_difference"]
        ),
        "background_baseline_validation_passed": False,
        "first_call_latency_s": np.nan,
        "subsequent_call_latencies_s": [],
        "p50_subsequent_call_latency_s": np.nan,
        "p90_subsequent_call_latency_s": np.nan,
        "p95_subsequent_call_latency_s": np.nan,
        "share_rows_with_at_least_4_of_5_matches": np.nan,
        "top_5_overlap_passed": False,
        "material_direction_comparison_count": np.nan,
        "material_direction_reversal_count": np.nan,
        "material_direction_passed": False,
        "median_matched_top_5_abs_delta_2023_usd": np.nan,
        "dollar_difference_passed": False,
        "explanation_stability_passed": False,
        "median_additivity_abs_error_2023_usd": np.nan,
        "p95_additivity_abs_error_2023_usd": np.nan,
    }


def run_shap_benchmark(
    X_evaluation,
    candidate_configurations,
    *,
    reference_background_size,
    reference_permutation_rounds,
    show_progress=False,
):
    """Benchmark candidate configurations against one reference."""
    background_sizes = {
        background_size
        for background_size, _ in candidate_configurations
    }
    background_sizes.add(reference_background_size)
    if show_progress:
        print(
            f"Preparing and validating {len(background_sizes)} "
            "background samples..."
        )
    backgrounds_by_size = {
        background_size: create_and_validate_shap_background(
            background_size
        )
        for background_size in sorted(background_sizes)
    }

    reference_background_info = backgrounds_by_size[
        reference_background_size
    ]
    if not reference_background_info["baseline_validation_passed"]:
        raise ValueError(
            "The reference SHAP background failed baseline validation."
        )

    reference_max_evals = calculate_max_evals(
        reference_permutation_rounds, len(SHAP_INPUT_FEATURES)
    )
    if show_progress:
        print(
            "Running reference configuration: "
            f"background={reference_background_size}, "
            f"rounds={reference_permutation_rounds}..."
        )
    reference_start_time = perf_counter()
    reference_explainer = build_shap_explainer(
        predictor, reference_background_info["background"]
    )
    reference_first_call_latency_s = measure_first_call_latency(
        reference_explainer,
        reference_max_evals,
    )
    (
        reference_shap_values,
        _,
        _,
        reference_subsequent_call_latencies_s,
    ) = explain_and_time_rows(
        reference_explainer,
        X_evaluation,
        reference_max_evals,
    )

    if show_progress:
        print(
            "Reference complete "
            f"({perf_counter() - reference_start_time:.1f} s)."
        )

    benchmark_results = []
    candidate_count = len(candidate_configurations)
    for candidate_number, (
        background_size,
        permutation_rounds,
    ) in enumerate(candidate_configurations, start=1):
        max_evals = calculate_max_evals(permutation_rounds, len(SHAP_INPUT_FEATURES))
        if show_progress:
            print(
                f"Candidate {candidate_number}/{candidate_count}: "
                f"background={background_size}, "
                f"rounds={permutation_rounds}..."
            )
        candidate_start_time = perf_counter()
        background_info = backgrounds_by_size[background_size]
        if not background_info["baseline_validation_passed"]:
            benchmark_results.append(
                failed_background_result(
                    background_size,
                    permutation_rounds,
                    background_info,
                )
            )
            if show_progress:
                print(
                    "  Skipped: background baseline difference "
                    f"{background_info['baseline_absolute_relative_difference']:.1%} "
                    f"exceeds {SHAP_BASELINE_REL_DIFF_MAX:.0%}."
                )
            continue

        candidate_explainer = build_shap_explainer(
            predictor, background_info["background"]
        )
        first_call_latency_s = measure_first_call_latency(
            candidate_explainer,
            max_evals,
        )
        (
            candidate_shap_values,
            candidate_shap_base_values,
            candidate_predictions,
            candidate_subsequent_call_latencies_s,
        ) = explain_and_time_rows(
            candidate_explainer,
            X_evaluation,
            max_evals,
        )
        benchmark_results.append(
            summarize_shap_configuration(
                background_size=background_size,
                permutation_rounds=permutation_rounds,
                background_info=background_info,
                first_call_latency_s=first_call_latency_s,
                shap_values=candidate_shap_values,
                shap_base_values=candidate_shap_base_values,
                predicted_median_costs=candidate_predictions,
                subsequent_call_latencies_s=candidate_subsequent_call_latencies_s,
                reference_shap_values=reference_shap_values,
            )
        )

        if show_progress:
            print(
                "  Complete "
                f"({perf_counter() - candidate_start_time:.1f} s)."
            )

    benchmark_results = pd.DataFrame(benchmark_results).sort_values(
        [
            "background_baseline_validation_passed",
            "explanation_stability_passed",
            "p95_subsequent_call_latency_s",
            "share_rows_with_at_least_4_of_5_matches",
        ],
        ascending=[False, False, True, False],
        na_position="last",
    )
    reference_summary = {
        "background_size": reference_background_size,
        "max_evals": reference_max_evals,
        "permutation_rounds": reference_permutation_rounds,
        "background_baseline_2023_usd": (
            reference_background_info["baseline_2023_usd"]
        ),
        "background_baseline_absolute_relative_difference": (
            reference_background_info[
                "baseline_absolute_relative_difference"
            ]
        ),
        "first_call_latency_s": reference_first_call_latency_s,
        "p50_subsequent_call_latency_s": np.percentile(reference_subsequent_call_latencies_s, 50),
        "p90_subsequent_call_latency_s": np.percentile(reference_subsequent_call_latencies_s, 90),
        "p95_subsequent_call_latency_s": np.percentile(reference_subsequent_call_latencies_s, 95),
    }
    return (
        benchmark_results,
        pd.DataFrame([reference_summary]),
        backgrounds_by_size,
    )


def select_benchmark_mode(mode, X_stage_1, X_stage_2, X_test):
    """Return evaluation rows and configurations for one CLI mode."""
    if mode == "smoke":
        return (
            X_stage_1.iloc[:SHAP_SMOKE_ROWS],
            SHAP_SMOKE_CANDIDATES,
            SHAP_SMOKE_REFERENCE_BACKGROUND_SIZE,
            SHAP_SMOKE_REFERENCE_PERMUTATION_ROUNDS,
        )
    if mode == "stage1":
        return (
            X_stage_1,
            SHAP_STAGE_1_CANDIDATES,
            SHAP_REFERENCE_BACKGROUND_SIZE,
            SHAP_REFERENCE_PERMUTATION_ROUNDS,
        )
    if mode == "stage2":
        if len(SHAP_STAGE_2_CANDIDATES) != 3:
            raise ValueError(
                "Set SHAP_STAGE_2_CANDIDATES to exactly three "
                "(background_size, permutation_rounds) pairs "
                "after reviewing Stage 1."
            )
        return (
            X_stage_2,
            SHAP_STAGE_2_CANDIDATES,
            SHAP_REFERENCE_BACKGROUND_SIZE,
            SHAP_REFERENCE_PERMUTATION_ROUNDS,
        )
    return (
        X_test,
        [SHAP_SELECTED_CONFIGURATION],
        SHAP_REFERENCE_BACKGROUND_SIZE,
        SHAP_REFERENCE_PERMUTATION_ROUNDS,
    )


def parse_args():
    """Parse the requested benchmark mode."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["smoke", "stage1", "stage2", "test"],
        help=(
            "Run a smoke test, Stage 1 candidate screening, Stage 2 "
            "shortlist evaluation, or final test-set evaluation."
        ),
    )
    return parser.parse_args()


def print_smoke_results(results):
    """Print a compact smoke-test checklist."""
    candidate = results.iloc[0]
    matched_rows = round(
        candidate["share_rows_with_at_least_4_of_5_matches"]
        * SHAP_SMOKE_ROWS
    )
    subsequent_call_latencies_ms = [
        latency_s * 1_000
        for latency_s in candidate["subsequent_call_latencies_s"]
    ]

    print("\nCandidate")
    print(f"  Background rows:                 {int(candidate['background_size']):>5}")
    print(f"  Permutation rounds:              {int(candidate['permutation_rounds']):>5}")
    print(f"  Evaluation rows:                 {SHAP_SMOKE_ROWS:>5}")

    print("\nChecks")
    print(
        "  Background baseline difference: "
        f"{candidate['background_baseline_absolute_relative_difference']:>6.1%}  "
        f"{'PASS' if candidate['background_baseline_validation_passed'] else 'FAIL'}"
    )
    print(
        "  Top-five overlap:                "
        f"{matched_rows}/{SHAP_SMOKE_ROWS} rows  "
        f"{'PASS' if candidate['top_5_overlap_passed'] else 'FAIL'}"
    )
    print(
        "  Material direction reversals:    "
        f"{int(candidate['material_direction_reversal_count']):>5}  "
        f"{'PASS' if candidate['material_direction_passed'] else 'FAIL'}"
    )
    print(
        "  Median contribution difference:  "
        f"${candidate['median_matched_top_5_abs_delta_2023_usd']:,.2f}  "
        f"{'PASS' if candidate['dollar_difference_passed'] else 'FAIL'}"
    )
    print(
        "  Median additivity error:          "
        f"${candidate['median_additivity_abs_error_2023_usd']:,.2f}  "
        f"{'PASS' if candidate['median_additivity_abs_error_2023_usd'] < 0.01 else 'FAIL'}"
    )

    print("\nSubsequent-call latency (after one warm-up call; diagnostic only)")
    print(
        "  Timed rows: "
        + ", ".join(
            f"{latency_ms:,.0f} ms"
            for latency_ms in subsequent_call_latencies_ms
        )
    )
    print(f"  P50:        {candidate['p50_subsequent_call_latency_s'] * 1_000:,.0f} ms")
    print("\nSHAP benchmark smoke test passed.")


def main():
    """Load artifacts, select fixed rows, and run one benchmark mode."""
    global predictor
    global X_train_preprocessor_input
    global w_train
    global training_baseline
    global X_shap_first_call

    args = parse_args()

    # SHAP repeatedly sends expected missing values through the fitted
    # preprocessor. Suppress those warnings only in this benchmark process.
    logging.getLogger("src.transformers").setLevel(logging.ERROR)

    if len(SHAP_INPUT_FEATURES) != len(set(SHAP_INPUT_FEATURES)):
        raise ValueError("SHAP_INPUT_FEATURES contains duplicate names.")

    print("Loading preprocessor-input data and fitted artifacts...")
    df_train = pd.read_parquet(
        TRAIN_PREPROCESSOR_INPUT_DATA_PATH,
        columns=SHAP_INPUT_FEATURES + [WEIGHT_COLUMN],
    )
    df_validation = pd.read_parquet(
        VAL_PREPROCESSOR_INPUT_DATA_PATH,
        columns=SHAP_INPUT_FEATURES,
    )
    df_test = None
    if args.mode == "test":
        df_test = pd.read_parquet(
            TEST_PREPROCESSOR_INPUT_DATA_PATH,
            columns=SHAP_INPUT_FEATURES,
        )
    X_train_preprocessor_input = df_train.loc[:, SHAP_INPUT_FEATURES]
    w_train = df_train[WEIGHT_COLUMN]
    preprocessor = load_model(PREPROCESSOR_PATH, verbose=False)
    xgb_quantile_model = load_model(MODEL_PATH, verbose=False)
    predictor = CostPredictor(preprocessor, xgb_quantile_model, SHAP_INPUT_FEATURES)

    training_baseline = np.average(
        predictor.predict_median_cost(X_train_preprocessor_input),
        weights=w_train,
    )

    required_rows = 1 + SHAP_STAGE_1_ROWS + SHAP_STAGE_2_ROWS
    if len(df_validation) < required_rows:
        raise ValueError(
            f"Validation data must contain at least {required_rows} rows."
        )
    validation_sample = df_validation.sample(
        n=required_rows,
        random_state=RANDOM_STATE,
    )
    stage_2_start = 1 + SHAP_STAGE_1_ROWS
    X_stage_1 = validation_sample.iloc[1:stage_2_start]
    X_stage_2 = validation_sample.iloc[stage_2_start:]

    X_test = None
    X_shap_first_call = validation_sample.iloc[[0]]
    if args.mode == "test":
        required_test_rows = 1 + SHAP_TEST_ROWS
        if len(df_test) < required_test_rows:
            raise ValueError(
                f"Test data must contain at least {required_test_rows} rows."
            )
        test_sample = df_test.sample(
            n=required_test_rows,
            random_state=RANDOM_STATE,
        )
        X_shap_first_call = test_sample.iloc[[0]]
        X_test = test_sample.iloc[1:]

    (
        X_evaluation,
        candidate_configurations,
        reference_background_size,
        reference_permutation_rounds,
    ) = select_benchmark_mode(
        args.mode,
        X_stage_1,
        X_stage_2,
        X_test,
    )

    if args.mode == "smoke":
        print("Running SHAP smoke test...")
    elif args.mode == "test":
        print(
            "Running final SHAP test-set evaluation on "
            f"{len(X_evaluation)} rows..."
        )
    else:
        phase_name = {
            "stage1": "Stage 1 candidate screening",
            "stage2": "Stage 2 shortlist evaluation",
        }[args.mode]
        print(
            f"Running SHAP {phase_name} on {len(X_evaluation)} rows "
            f"and {len(candidate_configurations)} candidate(s)..."
        )
    results, reference, backgrounds_by_size = run_shap_benchmark(
        X_evaluation,
        candidate_configurations,
        reference_background_size=reference_background_size,
        reference_permutation_rounds=reference_permutation_rounds,
        show_progress=args.mode != "smoke",
    )

    if args.mode == "smoke":
        if results["first_call_latency_s"].isna().all():
            raise RuntimeError(
                "Smoke test did not run an explanation because the candidate "
                "background failed validation."
            )
        print_smoke_results(results)
        return

    results = results.drop(columns=["subsequent_call_latencies_s"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / f"shap_benchmark_{args.mode}_results.csv"
    reference_path = (
        RESULTS_DIR / f"shap_benchmark_{args.mode}_reference.csv"
    )
    results.to_csv(results_path, index=False)
    reference.to_csv(reference_path, index=False)

    print("\nReference configuration:")
    print(reference.to_string(index=False))
    print("\nCandidate results:")
    print(results.to_string(index=False))
    print(f"\nSaved results to {results_path}")
    print(f"Saved reference timing to {reference_path}")

    if args.mode == "test":
        test_result = results.iloc[0]
        production_background_info = backgrounds_by_size[
            SHAP_SELECTED_BACKGROUND_SIZE
        ]
        persist_production_shap_artifacts(
            production_background_info,
            test_result,
        )
        print(f"Saved production SHAP background to {SHAP_BACKGROUND_PATH}")
        print(f"Saved SHAP metadata to {SHAP_METADATA_PATH}")


if __name__ == "__main__":
    main()
