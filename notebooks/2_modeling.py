# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Medical Cost Prediction
#     language: python
#     name: medical_cost_prediction
# ---

# %% [markdown]
# <div style="text-align:center; background-color:#fff6e4; padding:20px; border:5px solid #f5ecda; border-radius:8px;">
#     <div style="font-size:36px; font-weight:bold; color:#4A4A4A;">
#         Medical Cost Prediction
#     </div>
#     <div style="font-size:24px; font-weight:bold; color:#4A4A4A;">
#         Part 2: Modeling
#     </div>
#     <div style="font-size:14px; font-weight:normal; color:#666; margin-top:16px;">
#         Author: Jens Bender <br> 
#         Created: March 2026<br>
#         Last updated: December 2026
#     </div>
# </div>

# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Setup</h1>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <strong>Before running this notebook</strong><br>
#     Follow the <a href="../README.md#prerequisites-and-clone">README setup instructions</a> to install the training environment, download the source data, and prepare the data and models. Select the "Medical Cost Prediction" kernel and run the notebook with <code>notebooks/</code> as its working directory so the relative file paths resolve correctly.
#     <br><br>
#     The repository includes saved evaluation results, such as model metrics and predictions used to create the tables and plots below. You do not need to rerun model tuning to review these results.
# </div>

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     <strong>Notebook Settings</strong>
# </div>

# %%
# Automatically reload local modules before each cell run (prevents having to restart kernel after changes)
# %load_ext autoreload
# %autoreload 2

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     <strong>Imports</strong>
# </div>

# %%
# Data manipulation
import pandas as pd
import numpy as np

# Data visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Custom transformers
from src.transformers import MedicalFeatureDeriver

# Model evaluation
from sklearn.metrics import (
    mean_absolute_error, 
    median_absolute_error,
    mean_pinball_loss,
    r2_score
)

# Model explainability
import shap 

# Local imports
from src.modeling import (
    load_model,
    load_metrics,
)
from src.prediction import CostPredictor, postprocess_quantile_predictions
from src.explainability import (
    build_shap_explainer,
    calculate_shap_explanation,
)
from src.stats import (
    weighted_quantile,
    create_stratification_bins
)
from src.data import load_preprocessor_input_split
from src.constants import (
    ID_COLUMN,
    WEIGHT_COLUMN,
    TARGET_COLUMN,
    RANDOM_STATE,
    PIPELINE_NUMERICAL_FEATURES,
    PIPELINE_BINARY_FEATURES,
    PIPELINE_NOMINAL_FEATURES,
)
from src.display import (
    DISPLAY_LABELS, 
    METRIC_LABELS,
    MODEL_DISPLAY_LABELS,
    CATEGORY_LABELS_EDA,
    POP_COLOR,
    SAMPLE_COLOR,
    TYPICAL_RANGE_COLOR,
    SAFETY_CUSHION_COLOR,
    add_table_caption
)

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     <strong>Paths</strong>
# </div>

# %%
# Raw source data
RAW_DATA_PATH = "../data/h251.sas7bdat"

# Preprocessor-input data
TRAIN_PREPROCESSOR_INPUT_DATA_PATH = "../data/training_data_preprocessor_input.parquet"
VAL_PREPROCESSOR_INPUT_DATA_PATH = "../data/validation_data_preprocessor_input.parquet"
TEST_PREPROCESSOR_INPUT_DATA_PATH = "../data/test_data_preprocessor_input.parquet"

# Model-ready data
TRAIN_MODEL_READY_DATA_PATH = "../data/training_data_model_ready.parquet"
VAL_MODEL_READY_DATA_PATH = "../data/validation_data_model_ready.parquet"
TEST_MODEL_READY_DATA_PATH = "../data/test_data_model_ready.parquet"

# Production SHAP artifacts
SHAP_BACKGROUND_PATH = "../app/data/shap_background.joblib"
SHAP_METADATA_PATH = "../app/data/shap_metadata.json"

# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Data Loading</h1>
# </div>
# <div style="background-color:#fff6e4; padding:15px; border:3px solid #f5ecda; border-radius:6px;">
#     📌 Load the model-ready data from the <code>.parquet</code> files into Pandas DataFrames.
# </div>

# %%
df_train_preprocessed = pd.read_parquet(TRAIN_MODEL_READY_DATA_PATH)
df_val_preprocessed = pd.read_parquet(VAL_MODEL_READY_DATA_PATH)
df_test_preprocessed = pd.read_parquet(TEST_MODEL_READY_DATA_PATH)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px"> 
#     📌 Inspect the data.
# </div>

# %%
def inspect_df(df):
    """
    Inspect a DataFrame and return its shape and data integrity status.

    Args:
        df (pd.DataFrame): The DataFrame to be validated.

    Returns:
        list: A list containing:
            - tuple: Shape of the DataFrame (rows, columns).
            - str: Status icon for numerical-only columns (✅ if all numerical, ❌ otherwise).
            - str: Status icon for missing values (✅ if none, ❌ otherwise).
            - str: Status icon for infinite values (✅ if none, ❌ otherwise).
            - str: Status icon for constant columns (✅ if none, ❌ otherwise).
            - str: Status icon for unique index/ID (✅ if unique, ❌ otherwise).
            - str: Status icon for target variable presence (✅ if TARGET_COLUMN exists, ❌ otherwise).
            - str: Status icon for weight variable presence (✅ if WEIGHT_COLUMN exists, ❌ otherwise).
    """
    shape = df.shape
    no_missings = "✅" if not df.isna().any().any() else "❌"
    all_numerical = "✅" if df.select_dtypes(exclude=[np.number]).empty else "❌"
    no_infinites = "✅" if not np.isinf(df.select_dtypes(include=[np.number])).any().any() else "❌"
    no_constants = "✅" if (df.nunique(dropna=False) > 1).all() else "❌"
    unique_id = "✅" if (df.index.is_unique and df.index.name == ID_COLUMN) else "❌"
    target_present = "✅" if TARGET_COLUMN in df.columns else "❌"
    weights_present = "✅" if WEIGHT_COLUMN in df.columns else "❌"

    return [
        shape,
        all_numerical,
        no_missings,
        no_infinites,
        no_constants,
        unique_id,
        target_present,
        weights_present,
    ]

data_inspection = pd.DataFrame(
    {
        "Training": inspect_df(df_train_preprocessed),
        "Validation": inspect_df(df_val_preprocessed),
        "Test": inspect_df(df_test_preprocessed),
    },
    index=[
        "Shape",
        "All Numerical",
        "No Missings",
        "No Infinites",
        "No Constants",
        "Unique ID",
        "Target Present",
        "Weights Present",
    ],
)
display(data_inspection.style.pipe(add_table_caption, "Data Inspection"))

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px"> 
#     📌 Split the preprocessed data into X features, y target variable, and sample weights (w).
# </div>

# %%
X_train_preprocessed = df_train_preprocessed.drop([TARGET_COLUMN, WEIGHT_COLUMN], axis=1)
y_train = df_train_preprocessed[TARGET_COLUMN]
w_train = df_train_preprocessed[WEIGHT_COLUMN]

X_val_preprocessed = df_val_preprocessed.drop([TARGET_COLUMN, WEIGHT_COLUMN], axis=1)
y_val = df_val_preprocessed[TARGET_COLUMN]
w_val = df_val_preprocessed[WEIGHT_COLUMN]

X_test_preprocessed = df_test_preprocessed.drop([TARGET_COLUMN, WEIGHT_COLUMN], axis=1)
y_test = df_test_preprocessed[TARGET_COLUMN]
w_test = df_test_preprocessed[WEIGHT_COLUMN]

# Delete redundant DataFrames to free up memory
del df_train_preprocessed, df_val_preprocessed, df_test_preprocessed

# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Baseline Models</h1>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Six baseline models were trained with distribution-aware baseline hyperparameters.
#     <ul>
#         <li>Linear Regression (lr)</li>
#         <li>Elastic Net Regression (en)</li>
#         <li>Decision Tree Regressor (tree)</li>
#         <li>Random Forest Regressor (rf)</li>
#         <li>XGBoost Regressor (xgb)</li>
#         <li>Support Vector Regressor (svr)</li>
#     </ul>
#     Training Setup:
#     <ul>
#         <li>Train on preprocessed data (standardized, imputed, feature engineered, scaled, and encoded).</li>
#         <li>Train on all candidate features (27 raw, 40 preprocessed).</li>
#         <li>Use sample weights for population representativeness. Normalize weights (mean=1.0) to maintain relative importance while ensuring numerical stability during training (especially for svr).</li>
#         <li>Apply log-transformation of target variable for all baseline models using <code>TransformedTargetRegressor</code>. Use <code>log1p</code> instead of <code>log</code> to handle zeros in target (<code>log(0)</code> is undefined).</li>
#         <li>Implement polynomial features for elastic net regression using second-degree <code>PolynomialFeatures</code> with a small <code>Pipeline</code>.</li>
#         <li>For each model, store the following artifacts: the fitted model as a <code>.joblib</code> file, evaluation metrics as a <code>.json</code> file, model parameters as a <code>.json</code> file, predictions as a <code>.joblib</code> file.</li>
#     </ul>  
#     The actual baseline model training run is implemented in <code><a href="../scripts/train_baseline.py">scripts/train_baseline.py</a></code>, uses the shared modeling logic in <code><a href="../src/modeling.py">src/modeling.py</a></code>, and is managed by the <code>baseline</code> DVC stage. This notebook contains documentation of the training setup and model evaluation of the saved model results.
#     <br><br>
#     To reproduce baseline training from the project root, run:<br>
#     <code>./.venv-train/Scripts/dvc repro baseline</code>
# </div> 

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Evaluation</h2>
# </div> 
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     🎯 Evaluate model performance on the validation dataset.  
#     <ul>
#         <li>Primary Metric:
#             <ul>
#                 <li>Median Absolute Error (Target: MdAE < $500)</li>
#             </ul>
#         </li>
#         <li>Secondary Metrics:
#             <ul>
#                 <li>Mean Absolute Error (MAE)</li>
#                 <li>Coefficient of Determination (R²)</li>
#             </ul>     
#         </li>
#         <li>Additional Diagnostics:
#             <ul>
#                 <li>Metrics Comparison Tables</li>
#                 <li>Overfitting Analysis</li>
#             </ul>
#         </li>
#     </ul>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Metric Comparison Table</strong><br>
#     📌 Compare evaluation metrics of all baseline models on the validation data.
# </div> 

# %%
# Load baseline model metrics from JSON files 
baseline_models_to_evaluate = ["median", "lr", "en", "tree", "rf", "xgb", "svm"]
baseline_metrics = {}
for model in baseline_models_to_evaluate:
    metrics = load_metrics(f"../models/{model}_baseline_metrics.json")
    baseline_metrics.update(metrics)

# Display metric comparison table
display(
    pd.DataFrame(baseline_metrics).T[["val_mdae", "val_mae", "val_r2"]]
    .rename(columns=lambda x: METRIC_LABELS.get(x, x).replace(" (Val)", ""))
    .rename(index=lambda x: MODEL_DISPLAY_LABELS.get(x, x).replace(" (Baseline)", ""))
    .style
    .pipe(add_table_caption, "Baseline Model Metrics (Validation Data)")
    .format("{:.2f}")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>Note on Negative $r^2$ Scores</strong>
#     <br>
#     Indicates the model performs worse than always predicting the mean. This is common in medical cost prediction for several reasons:
#     <ul>
#         <li><strong>Sensitivity to Outliers</strong>: $R^2$ uses squared errors. Since medical costs are extremely heavy-tailed, even a few large mispredictions on high-cost individuals can cause the squared error to explode.</li>
#         <li><strong>Log-Transformation</strong>: While log-transforming handles skewness, small errors in "log-space" become exponential errors when converted back to raw dollars.</li>
#         <li><strong>Sample Weights</strong>: Weighted $R^2$ penalizes errors more heavily on observations that represent larger portions of the US population.</li>
#     </ul>
#     <strong>Insight</strong>: The relatively small MdAE (~\$250) vs. large MAE (~\$1000) confirms that the baseline models predict typical costs well, but fail on high-cost outliers.
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Overfitting Analysis</strong><br>
#     📌 Compare training vs. validation MdAE (primary metric) to identify overfitting.
# </div> 
# %%
# Extract train MdAE, val MdAE, and calculate difference
overfitting_data = []
for model_name, metrics in baseline_metrics.items():
        overfitting_data.append({
            "Model": MODEL_DISPLAY_LABELS.get(model_name, model_name).replace(" (Baseline)", ""),
            "MdAE (Val)": metrics["val_mdae"],
            "MdAE (Train)": metrics["train_mdae"],
            "Delta": metrics["val_mdae"] - metrics["train_mdae"],
            "Delta %": ((metrics["val_mdae"] - metrics["train_mdae"]) / metrics["train_mdae"]) * 100
        })

# Display overfitting table
display(
    pd.DataFrame(overfitting_data)
    .style
    .hide()
    .set_properties(subset=["Model"], **{"font-weight": "bold"})
    .pipe(add_table_caption, "Baseline Models: Overfitting Analysis")
    .format({"MdAE (Train)": "{:.2f}", "MdAE (Val)": "{:.2f}", "Delta": "{:.2f}", "Delta %": "{:+.1f}%"})
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Log-Scale Metric Comparison Table</strong><br>
#     📌 Recalculate metrics in log-space to diagnose model learning without the outlier error "explosion" effect on the raw dollar scale.
# </div> 

# %%
# Log-transform true values
y_val_log = np.log1p(y_val)

# Map model names to display labels
model_name_map = {
    "median": "Median Prediction",
    "lr": "Linear Regression",
    "en": "Elastic Net",
    "tree": "Decision Tree",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "svm": "Support Vector Machine"
}

# Evaluate all baseline models on log-scale
baseline_models_to_evaluate = ["median", "lr", "en", "tree", "rf", "xgb", "svm"]
log_metrics = {}
for model in baseline_models_to_evaluate:
    # Load predicted values from .joblib file (use load_model for binary files)
    y_val_pred = load_model(f"../models/{model}_baseline_predictions.joblib", verbose=False)
    
    # Log-transform predictions (they were inverse-transformed to dollars by TransformedTargetRegressor)
    y_val_pred_log = np.log1p(y_val_pred)

    # Calculate weighted metrics in log-space
    log_metrics[model] = {
        "MdAE (Log)": median_absolute_error(y_val_log, y_val_pred_log, sample_weight=w_val),
        "MAE (Log)": mean_absolute_error(y_val_log, y_val_pred_log, sample_weight=w_val),
        "R² (Log)": r2_score(y_val_log, y_val_pred_log, sample_weight=w_val)
    }

# Display log-scale comparison table
display(
    pd.DataFrame(log_metrics).T
    .rename(index=model_name_map)
    .style
    .pipe(add_table_caption, "Baseline Model Metrics (Log-Scale)")
    .format("{:.2f}")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px; margin-bottom:16px;">
#     💡 <strong>Insights:</strong>
#     <ul style="margin-top:8px; margin-bottom:8px">
#         <li><strong>Log-Scale R²:</strong> While R² on the raw dollar scale is near zero (or negative), the <b>Log-Scale R² is about 0.30</b> for Linear Regression, Random Forest, and XGBoost (0.09 for Elastic Net). The features carry moderate signal; raw-dollar R² stays near zero because rare high-cost cases dominate squared errors and the models target the median.</li>
#         <li><strong>MdAE Priority:</strong> For our typical app user, <b>MdAE is the most meaningful success metric</b>. The data confirms that predicting the "typical experience" is statistically distinct from predicting the catastrophic extreme costs.</li>
#         <li><strong>MdAE vs. R² Trade-off:</strong> Elastic Net has the <b>best MdAE (163)</b> but a weak Log R² (0.09), while XGBoost has the <b>best Log R² (0.30)</b> but a higher MdAE (281). Elastic Net's polynomial features concentrate predictions tightly around the median, excelling for the typical user but compressing the prediction range. XGBoost captures more of the full cost structure but hasn't been optimized for median accuracy yet, a gap that tuning can close.</li>
#         <li><strong>Median Prediction Sanity Check:</strong> The naive "always predict the median" baseline achieves MdAE = 248. Notably, <b>XGBoost (281), Decision Tree (271), and SVM (291) perform worse than this naive baseline on MdAE</b> despite higher log-scale R². Their training objectives on log costs don't directly optimize MdAE in dollars. Tuning should address this misalignment.</li>
#         <li><strong>Overfitting Paradox:</strong> XGBoost and SVM show extreme overfitting (+98% to +191% MdAE gap). Their aggressive "memorization" of training data (Train MdAE < 142) fails to generalize, confirming they require heavy regularization to handle the noisy nature of healthcare costs.</li>
#         <li><strong>Stability of Regularized Linear Models:</strong> Elastic Net's low overfitting (+6.6%) combined with its top-tier validation MdAE (163) shows that, on this data, regularization kept overfitting low while achieving the best baseline MdAE.</li>
#     </ul>
#     <hr style="height: 1px; border: none; background-color: #e0f0e0; margin: 12px 0;">
#     🎯 <strong>Selected Models for Hyperparameter Tuning:</strong>
#     <ol style="margin-top:8px; margin-bottom:0px">
#         <li><strong>Elastic Net:</strong> Current MdAE champion (163). Its polynomial features and L1/L2 regularization handle correlated medical inputs well. Tuning goal: Improve tail accuracy (R²) without sacrificing MdAE leadership and maintain low overfitting (+6.6% delta).</li>
#         <li><strong>XGBoost:</strong> Moderate predictive signal (Log R² = 0.30, best Log MAE = 1.89). Its gradient boosting captures non-linear health interactions that simpler models miss. Tuning goal: Close the massive +98% overfitting gap through aggressive regularization to translate its high Log R² into better raw-dollar predictions.</li>
#         <li><strong>Random Forest:</strong> Best raw MAE (958) and tied-best Log R² (0.30). A stable ensemble learner that provides an essential diversity check against XGBoost's boosting bias. Tuning goal: Push MdAE below 200 via leaf/split constraints; serves as the primary non-linear benchmark if XGBoost remains volatile.</li>
#     </ol>
#     <br>
#     <strong>Not selected:</strong> Linear Regression (dominated by Elastic Net; same family but less flexible), Decision Tree (dominated by Random Forest), SVM (worst MdAE, slow training, hardest to tune).
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">LLM Benchmark</h2>
# </div> 
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ The LLM benchmark tests whether a general-purpose model can estimate annual out-of-pocket healthcare costs from the same cleaned, pre-pipeline features available to the specialized models. Missing values are omitted from the generated profiles, and requests use structured, batched output. The saved results use survey-weighted metrics for a fair comparison.
#     <br><br>
#     The actual code implementation, prompt, configuration, API calls, and result persistence live in <code><a href="../scripts/benchmark_llm.py">scripts/benchmark_llm.py</a></code>. This notebook evaluates the saved benchmark results.
#     <br><br>
#     To regenerate the benchmark, create <code>.env</code> from <code>.env.example</code> and set <code>GEMINI_API_KEY</code>. With MLflow running, use this command from the project root:<br>
#     <code>./.venv-train/Scripts/python scripts/benchmark_llm.py</code>
# </div>


# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Compare performance of general intelligence LLM with specialized ML baseline models.
# </div> 

# %%
# Load LLM metrics from JSON file
llm_metrics = load_metrics("../models/llm_benchmark_metrics.json")
if len(llm_metrics) != 1:
    raise ValueError("Expected metrics for exactly one LLM benchmark.")
llm_model_label = next(iter(llm_metrics))

# Load baseline model metrics from JSON files 
baseline_models_to_evaluate = ["median", "lr", "en", "tree", "rf", "xgb", "svm"]
baseline_metrics = {}
for model in baseline_models_to_evaluate:
    metrics = load_metrics(f"../models/{model}_baseline_metrics.json")
    baseline_metrics.update(metrics)

# Combine all metrics 
all_metrics = {**llm_metrics, **baseline_metrics}

# Create DataFrame and calculate Overfitting (MdAE %Δ)
comparison_df = pd.DataFrame(all_metrics).T
comparison_df["overfitting_mdae"] = (
    (comparison_df["val_mdae"] - comparison_df["train_mdae"]) / comparison_df["train_mdae"] * 100
)

# Display metric comparison table
display(
    comparison_df[["val_mdae", "overfitting_mdae", "val_mae", "val_r2"]]
    .rename(columns=lambda x: METRIC_LABELS.get(x, x).replace(" (Val)", ""))
    .rename(index=lambda x: MODEL_DISPLAY_LABELS.get(x, x).replace(" (Baseline)", ""))
    .sort_values("MdAE")
    .style
    .pipe(add_table_caption, "General LLM vs. Specialized ML Models")
    .format({
        "MdAE": "${:.2f}",
        "MAE": "${:.2f}",
        "R²": "{:.2f}",
        "Overfitting (MdAE Δ)": "{:+.1f}%"
    }, na_rep="N/A")
    .highlight_min(subset=["MdAE", "Overfitting (MdAE Δ)", "MAE"], color="#d4edda")
    .highlight_max(subset=["R²"], color="#d4edda")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul style="margin-top:8px; margin-bottom:0px">
#         <li><strong>Specialized Model Advantage:</strong> The best specialized model (Elastic Net, MdAE=\$163) outperforms the LLM (Gemini, MdAE=\$518) by a factor of 3.2. For the typical user, the domain-specific model is far more accurate.</li>
#         <li><strong>Naive Benchmark:</strong> Gemini also performs worse than always predicting the population median (MdAE \$518 vs. \$248).</li>
#         <li><strong>R² Trade-off:</strong> Gemini has the best raw-dollar R² among the baseline comparisons, but the value is still modest at 0.04. Its wider predictions capture some high-cost variation while producing much larger errors for typical people.</li>
#         <li><strong>Conclusion:</strong> The benchmark supports using a specialized model trained on MEPS data rather than a general-purpose LLM for medical cost planning.</li>
#     </ul>
# </div>
# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Hyperparameter Tuning</h1>
# </div> 
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Review the completed hyperparameter searches for Elastic Net, Random Forest, and XGBoost. This notebook loads the histories, metrics, and validation predictions included in the repository, so no tuning run is required. The dedicated scripts can regenerate these files.
#     <br><br>
#     <b>Tuning Framework:</b>
#     <ul>
#         <li><b>Search Strategy:</b> Manual loop with <code>ParameterSampler</code> to avoid <code>sample_weight</code> routing issues.</li>
#         <li><b>Target Transform:</b> <code>TransformedTargetRegressor(log1p)</code> to handle skewness and optimize in log-space.</li>
#         <li><b>Sample Weights:</b> Normalized weights (mean=1.0) for training; raw survey weights for evaluation.</li>
#         <li><b>Scoring:</b> Weighted Median Absolute Error (MdAE) on raw-dollar predictions.</li>
#         <li><b>Search Spaces:</b> Parameter distributions and iteration counts live in <code><a href="../src/params.py">src/params.py</a></code>.</li>
#         <li><b>Run Tracking:</b> Each script logs the search and best-model run to MLflow and saves the selected model, metrics, parameters, predictions, and full tuning history.</li>
#     </ul>
#     <b>Why not <code>RandomizedSearchCV</code>?</b><br>
#     Avoids <code>sample_weight</code> routing complexities for nested objects (<code>TransformedTargetRegressor</code>, <code>Pipeline</code>) and ensures the weighted MdAE is calculated explicitly and correctly on the validation set.
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Elastic Net</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <code>ElasticNet</code> hyperparameter tuning.
#     <ul style="margin-top:10px; margin-bottom:0px">
#         <li><b>Documentation:</b> Refer to the official <a href="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html" target="_blank">ElasticNet documentation</a> for hyperparameter details.</li>
#         <li><b>Search Space:</b> Refer to <code><a href="../src/params.py">src/params.py</a></code> for rationale and parameter distributions.</li>
#         <li><b>Tuning Script:</b> The actual implementation lives in <code><a href="../scripts/tune_elastic_net.py">scripts/tune_elastic_net.py</a></code>.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load and review the saved Elastic Net tuning history generated by <code>scripts/tune_elastic_net.py</code>.
# </div>

# %%
# Load tuned Elastic Net metrics from JSON file
en_tuning_history = load_metrics("../models/en_tuning_history.json")

# Display metric comparison table  
en_tuning_df = pd.DataFrame(en_tuning_history)
en_tuning_df = en_tuning_df.sort_values("val_mdae")  # Sorts by primary metric
en_params_df = pd.json_normalize(en_tuning_df["params"])
en_display_df = pd.concat([en_tuning_df[["val_mdae", "val_mae", "val_r2"]], en_params_df], axis=1) 

display(
    en_display_df
    .style
    .pipe(add_table_caption, "Elastic Net: Hyperparameter Tuning Results")
    .format({"val_mdae": "{:.2f}", "val_mae": "{:.2f}", "val_r2": "{:.4f}", "model__alpha": "{:.4f}", "model__l1_ratio": "{:.2f}"})
    .highlight_min(subset=["val_mdae", "val_mae"], color="#d4edda")
    .highlight_max(subset=["val_r2"], color="#d4edda")
    .hide()
)

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Random Forest</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <code>RandomForestRegressor</code> hyperparameter tuning.
#     <ul style="margin-top:8px; margin-bottom:0px">
#         <li><b>Objective:</b> <code>criterion="absolute_error"</code> to minimize L1 loss on log-costs.</li>
#         <li><b>Key Params:</b> Control variance via <code>min_samples_leaf</code> and <code>max_features</code>.</li>
#         <li><b>Documentation:</b> Refer to the official scikit-learn <a href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html" target="_blank">RandomForestRegressor documentation</a> for hyperparameter details.</li>
#         <li><b>Search Space:</b> Refer to <code><a href="../src/params.py">src/params.py</a></code> for rationale and parameter distributions.</li>
#         <li><b>Tuning Script:</b> The actual implementation lives in <code><a href="../scripts/tune_random_forest.py">scripts/tune_random_forest.py</a></code>.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load and review the saved Random Forest tuning history generated by <code>scripts/tune_random_forest.py</code>.
# </div>

# %%
# Load tuned random forest metrics from JSON file
rf_tuning_metrics = load_metrics("../models/rf_tuning_history.json")

# Display metric comparison table  
rf_tuning_metrics_df = pd.DataFrame(rf_tuning_metrics)
rf_tuning_metrics_df = rf_tuning_metrics_df.sort_values("val_mdae")  # Sorts by primary metric
params_df = pd.json_normalize(rf_tuning_metrics_df["params"])
rf_tuning_metrics_display = pd.concat([rf_tuning_metrics_df[["val_mdae", "val_mae", "val_r2"]], params_df], axis=1) 
display(
    rf_tuning_metrics_display
    .style
    .pipe(add_table_caption, "Random Forest: Hyperparameter Tuning Results")
    .format({"val_mdae": "{:.2f}", "val_mae": "{:.2f}", "val_r2": "{:.4f}", "max_samples": "{:.2f}", "max_features": "{}"})
    .highlight_min(subset=["val_mdae", "val_mae"], color="#d4edda")
    .highlight_max(subset=["val_r2"], color="#d4edda")
    .hide()
)


# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">XGBoost</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <code>XGBRegressor</code> hyperparameter tuning.
#     <ul style="margin-top:8px; margin-bottom:0px">
#         <li><b>Objective:</b> <code>objective="reg:absoluteerror"</code> to minimize L1 loss on log-costs.</li>
#         <li><b>Speed:</b> Uses <code>tree_method="hist"</code> for efficient histogram-based splitting.</li>
#         <li><b>Documentation:</b> Refer to the official <a href="https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBRegressor" target="_blank">XGBoost documentation</a> for hyperparameter details.</li>
#         <li><b>Search Space:</b> Refer to <code><a href="../src/params.py">src/params.py</a></code> for rationale and parameter distributions.</li>
#         <li><b>Tuning Script:</b> The actual implementation lives in <code><a href="../scripts/tune_xgboost.py">scripts/tune_xgboost.py</a></code>.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load and review the saved XGBoost tuning history generated by <code>scripts/tune_xgboost.py</code>.
# </div>

# %%
# Load tuned XGBoost metrics from JSON file
xgb_tuning_history = load_metrics("../models/xgb_tuning_history.json")

# Display metric comparison table  
xgb_tuning_df = pd.DataFrame(xgb_tuning_history)
xgb_tuning_df = xgb_tuning_df.sort_values("val_mdae")  # Sorts by primary metric
xgb_params_df = pd.json_normalize(xgb_tuning_df["params"])
xgb_display_df = pd.concat([xgb_tuning_df[["val_mdae", "val_mae", "val_r2"]], xgb_params_df], axis=1) 

display(
    xgb_display_df
    .style
    .pipe(add_table_caption, "XGBoost: Hyperparameter Tuning Results")
    .format({"val_mdae": "{:.2f}", "val_mae": "{:.2f}", "val_r2": "{:.4f}", "learning_rate": "{:.3f}", "subsample": "{:.2f}", "colsample_bytree": "{:.2f}", "reg_lambda": "{:.2f}", "reg_alpha": "{:.2f}"})
    .highlight_min(subset=["val_mdae", "val_mae"], color="#d4edda")
    .highlight_max(subset=["val_r2"], color="#d4edda")
    .hide()
)


# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Tuned Model Evaluation</h2>
# </div> 
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     🎯 Evaluate Model Performance:
#     <ul>
#         <li>Metrics Comparison Tables (MdAE, MAE, R²)</li>
#         <li>Overfitting Analysis</li>
#         <li>Heteroscedasticity (Residuals vs. Predicted)</li> 
#         <li>Stratified Error Analysis (Model Reliability & Fairness Audit)</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">Metric Comparison Tables</h3>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Compare all baseline and tuned models.
# </div> 

# %%
# Load LLM metrics 
llm_metrics = load_metrics("../models/llm_benchmark_metrics.json", verbose=False)

# Load baseline model metrics
baseline_models_to_evaluate = ["median", "lr", "en", "tree", "rf", "xgb", "svm"]
baseline_metrics = {}
for model in baseline_models_to_evaluate:
    metrics = load_metrics(f"../models/{model}_baseline_metrics.json", verbose=False)
    baseline_metrics.update(metrics)

# Load tuned model metrics
tuned_models_to_evaluate = ["en", "rf", "xgb"]
tuned_metrics = {}
for model in tuned_models_to_evaluate:
    metrics = load_metrics(f"../models/{model}_tuned_metrics.json", verbose=False)
    tuned_metrics.update(metrics)

# Combine all metrics 
all_metrics = {**llm_metrics, **baseline_metrics, **tuned_metrics}

# Create DataFrame and calculate Overfitting (MdAE %Δ)
comparison_df = pd.DataFrame(all_metrics).T
comparison_df["overfitting_mdae"] = (
    (comparison_df["val_mdae"] - comparison_df["train_mdae"]) / comparison_df["train_mdae"] * 100
)

# Define custom order for model comparison: Benchmarks -> Baselines -> Tuned Model Pairs
custom_order = [
    "Median Prediction (Baseline)",
    llm_model_label,
    "Decision Tree (Baseline)",
    "Support Vector Machine (Baseline)",
    "Linear Regression (Baseline)",
    "Elastic Net (Baseline)",
    "Elastic Net (Tuned)",
    "Random Forest (Baseline)",
    "Random Forest (Tuned)",
    "XGBoost (Baseline)",
    "XGBoost (Tuned)"
]

# Display metric comparison table
display(
    comparison_df.reindex([m for m in custom_order if m in comparison_df.index])[["val_mdae", "overfitting_mdae", "val_mae", "val_r2"]]
    .rename(columns=lambda x: METRIC_LABELS.get(x, x).replace(" (Val)", ""))
    .rename(index=lambda x: MODEL_DISPLAY_LABELS.get(x, x))
    .style
    .pipe(add_table_caption, "Tuned Model Metrics")
    .format({
        "MdAE": "${:.2f}",
        "Overfitting (MdAE Δ)": "{:+.1f}%",
        "MAE": "${:.2f}",
        "R²": "{:.2f}"
    }, na_rep="N/A")
    .highlight_min(subset=["MdAE", "Overfitting (MdAE Δ)", "MAE"], color="#d4edda")
    .highlight_max(subset=["R²"], color="#d4edda")
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Compare curated finalists: Best tuned models, LLM benchmark, median benchmark, and linear regression (interpretable baseline).
# </div> 

# %%
# Define the curated list of finalists 
finalists = [
    llm_model_label,
    "Median Prediction (Baseline)",
    "Linear Regression (Baseline)",
    "Elastic Net (Tuned)",
    "Random Forest (Tuned)",
    "XGBoost (Tuned)"
]

# Display finalists comparison table
display(
    comparison_df.loc[[f for f in finalists if f in comparison_df.index], ["val_mdae", "overfitting_mdae", "val_mae", "val_r2"]]
    .rename(columns=lambda x: METRIC_LABELS.get(x, x).replace(" (Val)", ""))
    .rename(index=lambda x: MODEL_DISPLAY_LABELS.get(x, x))
    .sort_values("MdAE")
    .reset_index().rename(columns={"index": "Model"})
    .style
    .hide()
    .set_properties(subset=["Model"], **{"font-weight": "bold"})
    .pipe(add_table_caption, "Tuned Model Metrics (Finalists)")
    .format({
        "MdAE": "${:.2f}",
        "Overfitting (MdAE Δ)": "{:+.1f}%",
        "MAE": "${:.2f}",
        "R²": "{:.2f}"
    }, na_rep="N/A")
    .highlight_min(subset=["MdAE", "Overfitting (MdAE Δ)", "MAE"], color="#d4edda")
    .highlight_max(subset=["R²"], color="#d4edda")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul style="margin-top:8px; margin-bottom:0px">
#         <li><strong>Typical accuracy:</strong> Elastic Net has the lowest validation MdAE at \$159.</li>
#         <li><strong>Average error:</strong> XGBoost has the lowest MAE at \$954, but all models have weak raw-dollar R². These metrics alone do not determine which model best supports financial planning.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">Overfitting Analysis</h3>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Compare training vs. validation MdAE (primary metric) to identify overfitting.
# </div> 
# %%
# Extract train MdAE, val MdAE, and calculate difference
model_families = ["Elastic Net", "Random Forest", "XGBoost"]
overfitting_data = []

for family in model_families:
    for suffix in [" (Baseline)", " (Tuned)"]:
        model_key = f"{family}{suffix}"
        if model_key in all_metrics:
            metrics = all_metrics[model_key]
            overfitting_data.append({
                "Model": MODEL_DISPLAY_LABELS.get(model_key, model_key),
                "MdAE (Val)": metrics["val_mdae"],
                "MdAE (Train)": metrics["train_mdae"],
                "Delta": metrics["val_mdae"] - metrics["train_mdae"],
                "Delta %": ((metrics["val_mdae"] - metrics["train_mdae"]) / metrics["train_mdae"]) * 100
            })

# Display overfitting table
display(
    pd.DataFrame(overfitting_data)
    .style
    .hide()  # Hides index
    .set_properties(subset=["Model"], **{"font-weight": "bold"})
    .pipe(add_table_caption, "Overfitting Analysis")
    .format({"MdAE (Train)": "{:.2f}", "MdAE (Val)": "{:.2f}", "Delta": "{:.2f}", "Delta %": "{:+.1f}%"})
    .highlight_min(subset=["Delta %"], color="#d4edda")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul style="margin-top:8px; margin-bottom:0px">
#         <li><strong>Stable tuned models:</strong> All three tuned models have training-to-validation MdAE gaps below 8%, indicating no concerning overfitting.</li>
#         <li><strong>Largest improvement:</strong> Tuning reduced XGBoost's gap from +98.0% to +6.2% while improving validation MdAE from \$281 to \$242.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">Heteroscedasticity</h3>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Visualize residuals vs. predicted values to assess whether prediction error variance changes with predicted cost level.
# </div>

# %%
# Load predictions of all tuned models (on validation data)
print("Loading tuned model predictions...")
tuned_model_predictions = {
    "Elastic Net (Tuned)": load_model("../models/en_tuned_predictions.joblib", verbose=False),
    "Random Forest (Tuned)": load_model("../models/rf_tuned_predictions.joblib", verbose=False),
    "XGBoost (Tuned)": load_model("../models/xgb_tuned_predictions.joblib", verbose=False)
}

# Display predicted cost ranges by model
pred_ranges = []
for model_key, y_pred in tuned_model_predictions.items():
    pred_ranges.append({
        "Model": MODEL_DISPLAY_LABELS.get(model_key, model_key),
        "Min Prediction": np.min(y_pred),
        "Max Prediction": np.max(y_pred)
    })

pred_ranges_df = pd.DataFrame(pred_ranges).set_index("Model")
display(pred_ranges_df.style.format("${:,.2f}").pipe(add_table_caption, "Predicted Cost Range"))


# %%
def plot_residuals_vs_predicted(y_true, predictions_dict, weights, n_bins=15, n_cols=2, save_to_file=None):
    """
    Plots residuals vs. predicted values scatter plots for multiple models 
    with binned median trend and IQR bands.
    
    Creates a facet grid plot (N x n_cols) showing residuals against 
    predicted values. Overlays binned median (robust trend) and 
    interquartile range bands to visualize heteroscedasticity.
    
    Args:
        y_true (pd.Series): Actual target values.
        predictions_dict (dict): {model_name: y_pred_array} for each model.
        weights (pd.Series): Sample weights for weighted statistics.
        n_bins (int): Number of bins for the trend line.
        n_cols (int): Number of columns in the facet grid plot.
        save_to_file (str, optional): Full path to save the plot.
    """
    n_models = len(predictions_dict)
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), sharey=True, squeeze=False)
    axes_flat = axes.flatten()
    residual_limits = []

    for i, (model_key, y_pred) in enumerate(predictions_dict.items()):
        ax = axes_flat[i]
        model_label = MODEL_DISPLAY_LABELS.get(model_key, model_key)
        
        # Standardize core data as numpy arrays
        y_pred = np.array(y_pred)
        residuals = np.array(y_true) - y_pred
        w = np.array(weights)
        
        # Scale scatter points by weights
        s_weights = 1 + (w / w.max()) * 39  # reasonable range between 1 and 40

        # Scatter plot 
        ax.scatter(
            y_pred, residuals, 
            alpha=0.25, 
            color=SAMPLE_COLOR,  # data points represent survey respondents (sample)
            s=s_weights,         # larger points represents more people in the population
            edgecolors="none", 
            rasterized=True  
        )
        
        # Reference line at 0
        ax.axhline(y=0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        
        # Binned median trend line and IQR bands 
        # Each bin represents ~6.7% of the population which is ~100 respondents in sample (validation set size n=1477)
        bin_probs = np.linspace(0, 0.99, n_bins + 1)
        bin_edges = weighted_quantile(y_pred, w, bin_probs)  # Uses weighted quantiles to ensure each bin represents population 
        
        bin_centers = []
        bin_medians = []
        bin_q25 = []
        bin_q75 = []
        
        for b in range(n_bins):
            mask = (y_pred >= bin_edges[b]) & (y_pred < bin_edges[b + 1])
            if mask.sum() >= 10:  # Require minimum sample size for stable statistics
                bin_centers.append((bin_edges[b] + bin_edges[b + 1]) / 2)
                bin_residuals = residuals[mask]
                bin_weights = w[mask]
                
                # Use weighted quantiles for binned statistics
                bin_medians.append(weighted_quantile(bin_residuals, bin_weights, 0.5))
                bin_q25.append(weighted_quantile(bin_residuals, bin_weights, 0.25))
                bin_q75.append(weighted_quantile(bin_residuals, bin_weights, 0.75))
        
        # Plot trend line and range bands
        ax.plot(bin_centers, bin_medians, color=POP_COLOR, linewidth=2, label="Median Residual")
        ax.fill_between(bin_centers, bin_q25, bin_q75, alpha=0.15, color=POP_COLOR, label="IQR (25th–75th)")
        
        # Formatting
        ax.set_title(model_label.removesuffix(" (Tuned)"), fontsize=18, fontweight="bold")
        ax.set_xlabel("Predicted Cost", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        
        # Predictions and residuals axis limits for "zoomed-in" view (ignoring extreme outliers)
        pred_max = weighted_quantile(y_pred, w, 0.99)
        res_max = weighted_quantile(residuals, w, 0.95)
        res_min = weighted_quantile(residuals, w, 0.01)

        ax.set_xlim(0, pred_max * 1.01)
        residual_limits.append((res_min * 1.5, res_max * 1.3))
        
        # Format ticks: -$500 instead of $-500
        currency_fmt = plt.FuncFormatter(lambda x, _: f"{'-' if x < 0 else ''}${abs(x):,.0f}")
        ax.xaxis.set_major_formatter(currency_fmt)
        
        # Only show y-label on the first column of each row
        if i % n_cols == 0:
            ax.set_ylabel("Residual (Actual − Predicted)", fontsize=14)
            ax.yaxis.set_major_formatter(currency_fmt)
            ax.legend(loc="upper left", fontsize=12, frameon=True)
            
        sns.despine(ax=ax)
    
    # Use all models to set the common residual range, independent of plotting order.
    axes_flat[0].set_ylim(
        min(lower for lower, _ in residual_limits),
        max(upper for _, upper in residual_limits)
    )

    # Remove empty subplots if n_models < n_rows * n_cols
    for j in range(i + 1, n_rows * n_cols):
        fig.delaxes(axes_flat[j])
    
    fig.suptitle("Tuned Models: Heteroscedasticity (Validation)", fontsize=22, fontweight="bold")
    fig.text(
        0.01, 0.01,
        "Note: Survey-weighted medians and IQRs. X-axis ranges differ. "
        "Axes are zoomed in to keep the main patterns readable.",
        ha="left", fontsize=12, style="italic", color="#555555"
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.98], h_pad=2)
    
    if save_to_file:
        plt.savefig(save_to_file, bbox_inches="tight", dpi=200)
    
    plt.show()


# Plot heteroscedasticity 
plot_residuals_vs_predicted(
    y_val, 
    tuned_model_predictions, 
    w_val,
    save_to_file="../figures/evaluation/tuned_models_validation_heteroscedasticity.png"
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Errors grow with predicted costs ("fan shape"):</strong> All three models show wider error spread as predictions increase. This is expected, because expensive medical events (surgeries, hospitalizations) are rare and hard to predict from survey data alone.</li>
#         <li><strong>Errors are mostly underestimates:</strong> Residuals skew heavily upward, which means the model underpredicts actual costs. A few individuals incur extreme costs that no model can fully anticipate, so the models miss on the high side far more often than they overpredict.</li>
#         <li><strong>Elastic Net can't separate low vs. high costs:</strong> With a max prediction of only \$217, Elastic Net never even reaches the median cost of U.S. adults (\$251, see <a href="1_eda_and_preprocessing.ipynb">EDA notebook</a>). It compresses nearly everyone into a narrow "low-cost" band. Its median residual climbs steeply, meaning the higher it tries to predict, the more it underestimates. It effectively treats the entire population as low-risk.</li>
#         <li><strong>XGBoost differentiates best:</strong> XGBoost predictions span up to \$2,114, roughly 10× the range of Elastic Net and 1.7× Random Forest. A wider prediction range means the model better separates low-cost from high-cost individuals.</li>
#         <li><strong>Tree models are less biased:</strong> Both RF and XGBoost keep their median residual near zero across most of their prediction range, indicating less systematic bias. Elastic Net's median drifts sharply upward, confirming it systematically underpredicts.</li>
#         <li><strong>Mid-range uncertainty peak ("inverted-U"):</strong> RF and XGBoost share a distinctive pattern: the IQR band widens through mid-range predictions, then narrows again at the highest predictions.</li>
#     </ul>
#     <hr style="border: 0; border-top: 1px solid #e0f0e0; margin: 15px 0;">
#     <strong>Decision: Select XGBoost for Production</strong> <br>
#     Elastic Net is the best model if the product only needs one middle estimate. It has the lowest tuned validation MdAE, so it is the point-estimate champion. However, the production app is not a single-number estimator. It is a planning tool that needs a plan-around estimate, a typical range, and a safety cushion. For that product goal, XGBoost is the better production choice.
#     <ul style="margin-top:8px">
#         <li><b>Point estimate vs. product usefulness:</b> Elastic Net wins MdAE by keeping most predictions close to the low-cost middle of the population. That lowers the typical error, but it also compresses predictions into a narrow band (max prediction: \$217, below the \$251 median cost). This makes it hard for the app to distinguish someone with low expected costs from someone with meaningfully higher financial risk.</li>
#         <li><b>XGBoost separates risk levels better:</b> XGBoost predictions span up to \$2,114, roughly 10× wider than Elastic Net. This wider spread is useful because the app needs to tell users not only "what is typical?" but also "how much cushion should I consider?"</li>
#         <li><b>Quantile regression fit:</b> XGBoost supports multi-quantile regression, so one model can produce the plan-around estimate (median/q50), the typical range (q25-q75), and the safety cushion (q90). Elastic Net would need a more complicated setup and still show weaker ability to separate low-risk and high-risk profiles.</li>
#         <li><b>Trade-off:</b> Accept a higher median error from XGBoost than Elastic Net because the production app values calibrated ranges and risk separation, not just the lowest possible single-number MdAE. Elastic Net remains a useful benchmark and challenger model for median/q50 accuracy.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">Stratified Error Analysis</h3>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Compare model performance across different population segments or groups. 
#     <br><br>
#     <strong>Column selection</strong>: For a focused stratified analysis, features are selected based on four core criteria:
#     <ul style="margin-top:8px">
#         <li><strong>Statistical Stability:</strong> Groups should have sufficient sample size (target n ≥ 30) to ensure MdAE metrics are stable and not driven by outliers.</li>
#         <li><strong>Feature Importance:</strong> Top-performing features that the model logic relies on must be audited for functional consistency (Model Reliability).</li>
#         <li><strong>Legal Importance:</strong> Legally protected groups (Age, Sex, Race) or proxy variables for legally protected groups (e.g., walking limitations as a proxy for disability) must be monitored for disparate impact (Fairness Audit).</li>
#         <li><strong>Stakeholder Importance:</strong> Focus on segments where prediction errors have high financial or health consequences (e.g., high spenders).</li>
#     </ul>
#     📌 <strong>Goal:</strong> Avoid detecting false alarms through over-testing by auditing high-impact columns rather than all features.
# </div>
# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Stratified Error Analysis Table</strong> <br>
#     📌 Recover raw feature values, stratify selected features and out-of-pocket costs, calculate weighted MdAE by group, and display results table for all models.
# </div> 

# %%
# --- Prepare Features ---
# Load cleaned, pre-pipeline validation features and attach race for fairness auditing
print("Loading analysis-ready validation features...")
df_val_analysis, y_val_true, w_val_weights = load_preprocessor_input_split(
    VAL_PREPROCESSOR_INPUT_DATA_PATH,
    audit_columns=["RACETHX"],
    raw_data_path=RAW_DATA_PATH,
)

# Create chronic conditions count  
chronic_cols = MedicalFeatureDeriver.CHRONIC_CONDITION_FEATURES
df_val_analysis["CHRONIC_COUNT"] = df_val_analysis[chronic_cols].sum(axis=1).astype(int)
df_val_analysis["CHRONIC_COUNT_GRP"] = df_val_analysis["CHRONIC_COUNT"].apply(lambda x: f"{x} Condition" if x == 1 else (f"{x} Conditions" if x < 4 else "4+ Conditions"))  # Merge 4 or more due to small group sample sizes

# Create age groups for a more stable and interpretable Fairness Audit
age_bins = [18, 35, 50, 65, 120]
age_labels = ["18-34", "35-49", "50-64", "65+"]
df_val_analysis["AGE_GRP"] = pd.cut(df_val_analysis["AGE23X"], bins=age_bins, labels=age_labels, right=False)


# --- Prepare Target Variable ---
# Load predictions of all tuned models (on validation data)
print("Loading tuned model predictions...")
tuned_model_predictions = {
    "Elastic Net (Tuned)": load_model("../models/en_tuned_predictions.joblib", verbose=False),
    "Random Forest (Tuned)": load_model("../models/rf_tuned_predictions.joblib", verbose=False),
    "XGBoost (Tuned)": load_model("../models/xgb_tuned_predictions.joblib", verbose=False)
}
print(f"  Loaded predictions for {len(tuned_model_predictions)} tuned models on the validation set")

# Create medical cost ranges for reporting 
# Note: Use the same bins as in the train-val-test split, but merge the Top 5% cost bins (for n>30 subgroup sample size)
COST_BIN_LABELS = {
    0: "Zero Costs",
    1: "Low Spend (0-50%)",
    2: "Moderate (50-80%)",
    3: "High Spend (80-95%)",
    4: "Very High Spend (Top 5%)"
}
actual_cost_bin_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4}
# For predicted costs, also merge the Zero Costs bin (0) into Low Spend (1) for n>30 subgroup sample size because tree model predictions are almost never zero
predicted_cost_bin_map = {0: 1, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4}

df_val_analysis["ACTUAL_COSTS"] = create_stratification_bins(y_val_true).map(actual_cost_bin_map)


# --- Define Stratified Error Configurations ---
# 1. Model Reliability: Performance across selected groups and cost levels
reliability_configs = [
    {"col": "ACTUAL_COSTS", "label": "Out-of-Pocket Costs (Actual)", "category_map": COST_BIN_LABELS},        # Reliability across actual cost ranges
    {"col": "PREDICTED_COSTS", "label": "Out-of-Pocket Costs (Predicted)", "category_map": COST_BIN_LABELS},  # Reliability across predicted cost ranges
    {"col": "RTHLTH31", "label": DISPLAY_LABELS["RTHLTH31"], "category_map": CATEGORY_LABELS_EDA["RTHLTH31"]}, # Stability across self-reported health levels
    {"col": "INSCOV23", "label": DISPLAY_LABELS["INSCOV23"], "category_map": CATEGORY_LABELS_EDA["INSCOV23"]}, # Stability across insurance types
    {"col": "CHRONIC_COUNT_GRP", "label": DISPLAY_LABELS["CHRONIC_COUNT"], "category_map": None}        # Stability across medical complexity
]

# 2. Fairness Audit: Performance across protected groups and vulnerable populations
# 2.1 Legally Protected Groups (Sex, Age, and Race)
legally_protected_configs = [
    {"col": "SEX", "label": DISPLAY_LABELS["SEX"], "category_map": CATEGORY_LABELS_EDA["SEX"]},            
    {"col": "AGE_GRP", "label": "Age Group", "category_map": None},                                         
    {"col": "RACETHX", "label": DISPLAY_LABELS["RACETHX"], "category_map": CATEGORY_LABELS_EDA["RACETHX"]}, 
]

# 2.2 Vulnerable & Proxy Groups (ethically sensitive groups or proxy variables for protected groups)
vulnerable_and_proxy_configs = [
    {"col": "MNHLTH31", "label": DISPLAY_LABELS["MNHLTH31"], "category_map": CATEGORY_LABELS_EDA["MNHLTH31"]},  # Ethically sensitive mental health
    {"col": "POVCAT23", "label": DISPLAY_LABELS["POVCAT23"], "category_map": CATEGORY_LABELS_EDA["POVCAT23"]},  # Family income as a proxy for socioeconomic status 
    {"col": "HIDEG", "label": DISPLAY_LABELS["HIDEG"], "category_map": CATEGORY_LABELS_EDA["HIDEG"]},           # Education as a proxy for socioeconomic status
    {"col": "REGION23", "label": DISPLAY_LABELS["REGION23"], "category_map": CATEGORY_LABELS_EDA["REGION23"]},  # Region for geographic equality
    {"col": "WLKLIM31", "label": DISPLAY_LABELS["WLKLIM31"], "category_map": CATEGORY_LABELS_EDA["WLKLIM31"]},  # Walking limitation as a proxy for disability
]

# Combine configurations 
stratified_error_configs = reliability_configs + legally_protected_configs + vulnerable_and_proxy_configs


# --- Stratified Error Analysis ---
# Calculate weighted MdAE for each model, column, and group
stratified_error_results = []

for model_key, y_val_pred in tuned_model_predictions.items():
    model_label = MODEL_DISPLAY_LABELS.get(model_key, model_key)
    
    for config in stratified_error_configs:
        col = config["col"]
        label = config["label"]
        category_map = config["category_map"]
        
        # For predicted costs: Use each model's own predictions
        if col == "PREDICTED_COSTS":
            y_val_pred_series = pd.Series(y_val_pred, index=y_val_true.index)  # Converts y_val_pred numpy array to Series to align on index
            col_bins = create_stratification_bins(y_val_pred_series).map(predicted_cost_bin_map)  
        else:
            col_bins = df_val_analysis[col]
            
        # Calculate weighted MdAE for each subgroup of current column
        groups = sorted(col_bins.dropna().unique())
        for group in groups:
            mask = (col_bins == group)
            
            # Calculate weighted MdAE
            group_mdae = median_absolute_error(
                y_val_true[mask],  # Aligns via Index
                y_val_pred[mask],  # Aligns by position with the saved validation split
                sample_weight=w_val_weights[mask]  # Aligns via Index
            )
            
            # Calculate weighted median actual cost
            group_median_actual = weighted_quantile(y_val_true[mask], w_val_weights[mask], 0.5)
            
            # Add results of current column to list
            stratified_error_results.append({
                "Model": model_label,
                "Column": label,
                "Group": category_map.get(int(group), group) if category_map else group,  # Maps group label 
                "MdAE": group_mdae,
                "Sample Size": mask.sum(),
                "Median Actual Cost": group_median_actual
            })

# Convert to DataFrame
subgroup_df = pd.DataFrame(stratified_error_results)

# Display results table (pivoted for model comparison)
# Pivot on Column, Group, Sample Size, and Median Actual Cost to keep metadata organized in separate columns
subgroup_pivoted_df = subgroup_df.pivot(
    index=["Column", "Group", "Sample Size", "Median Actual Cost"], 
    columns="Model", 
    values="MdAE"
)
ordered_index = pd.MultiIndex.from_frame(
    subgroup_df[["Column", "Group", "Sample Size", "Median Actual Cost"]].drop_duplicates()
)

display(
    subgroup_pivoted_df.reindex(ordered_index)
    .style
    .pipe(add_table_caption, "Tuned Models: Stratified Error Analysis")
    .format("${:.2f}")
    .format_index(formatter="{:,}", level="Sample Size")
    .format_index(formatter="${:,.2f}", level="Median Actual Cost")
    .background_gradient(cmap="RdYlGn_r", axis=1)  # Red-Yellow-Green reversed (lower MdAE is better) to make winning model pop out in green
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Model Reliability Analysis</strong> <br>
#     📌 Visualize stratified error of actual and predicted out-of-pocket costs, as well as selected features across all tuned models.
# </div> 

# %%
def plot_subgroup_performance(df, column_labels, title, save_to_file=None, col_wrap=2):
    """
    Visualizes stratified Median Absolute Error (MdAE) as a faceted bar plot grid.
    
    Filters the analysis dataframe to specific columns and generates a standardized 
    visualization for stratified prediction performance analysis.

    Args:
        df (pd.DataFrame): Dataframe containing 'Column', 'Group', 'MdAE', and 'Sample Size'.
        column_labels (list): List of display labels (e.g., from reliability_configs) to plot.
        title (str): Main title for the figure.
        save_to_file (str, optional): Full path and filename to save the plot.
        col_wrap (int, optional): Number of subplot columns. Defaults to 2.
    """
    # Filter data to requested columns 
    plot_data = df[df["Column"].isin(column_labels)].copy()
    plot_data["Model"] = plot_data["Model"].str.replace(" (Tuned)", "", regex=False)

    # Create faceted bar plot grid with model as hue
    g = sns.catplot(
        data=plot_data,
        kind="bar",
        x="MdAE",
        y="Group",
        hue="Model",
        col="Column",
        col_wrap=col_wrap,
        height=5,
        aspect=1.4,
        sharex=False,  # Independent x-axes to handle different error scales for each column
        sharey=False,  # Independent y-axes 
        palette="Set2",
        legend_out=False
    )

    # Calculate dynamic coordinates based on figure height (in inches) to ensure identical spacing across plots
    fig_height = g.fig.get_figheight()
    title_y = 1.0 - (0.18 / fig_height)
    subplots_top = 1.0 - (1.3 / fig_height)
    subplots_bottom = 0.80 / fig_height

    # Customize title and spacing
    g.set_titles("{col_name}", weight="bold", size=16)
    main_title = g.fig.suptitle(title, fontsize=22, weight="bold", y=title_y)
    plt.subplots_adjust(top=subplots_top, bottom=subplots_bottom, hspace=0.25, wspace=0.25)

    # Apply custom formatting to each subplot
    for ax in g.axes.flat:
        ax.set_ylabel("")
        ax.set_xlabel("Weighted MdAE", fontsize=14)
        ax.set_xticklabels([])  # Removes redundant x-tick labels (since bars are annotated)
        
        # Get y-tick labels and update them with Sample Size and Median Actual Cost
        y_labels = [t.get_text() for t in ax.get_yticklabels()]
        if not any(y_labels):
            y_labels = [label.get_text() for label in ax.yaxis.get_ticklabels()]
        
        col_name = ax.get_title()
        new_labels = []
        for label in y_labels:
            subgroup_data = plot_data[(plot_data["Column"] == col_name) & (plot_data["Group"] == label)]
            # Predicted-cost groups differ by model, so shared group statistics would mislead.
            if not subgroup_data.empty and col_name != "Out-of-Pocket Costs (Predicted)":
                first_row = subgroup_data.iloc[0]
                n = first_row["Sample Size"]
                med = first_row["Median Actual Cost"]
                clean_label = str(label).split(" (")[0]
                new_labels.append(f"{clean_label}\nn={n:,} | ${med:,.0f}")
            else:
                new_labels.append(str(label).split(" (")[0])
        
        # Set ticks explicitly first to avoid matplotlib UserWarning
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels(new_labels, fontsize=10)
        
        for c in ax.containers:          
            value_labels = [f"${v:,.0f}" for v in c.datavalues]  # Formats value labels with thousand separator and no decimals
            ax.bar_label(c, labels=value_labels, padding=3, fontsize=10)
        ax.margins(x=0.15)
    
    # Center the legend in the gap between the main title and subplot titles.
    g.fig.canvas.draw()
    renderer = g.fig.canvas.get_renderer()
    figure_coords = g.fig.transFigure.inverted()
    title_bottom = main_title.get_window_extent(renderer).transformed(figure_coords).y0
    subplot_top = max(ax.title.get_window_extent(renderer).transformed(figure_coords).y1
                      for ax in g.axes.flat)
    sns.move_legend(g, "center", bbox_to_anchor=(0.5, (title_bottom + subplot_top) / 2),
                    ncol=3, frameon=True, title=None, fontsize=13)

    # Align the footnote with the first subplot's leftmost label.
    footnote_x = g.axes.flat[0].get_tightbbox(g.fig.canvas.get_renderer()).transformed(g.fig.transFigure.inverted()).x0

    # Add footnote at the bottom, aligned with the leftmost label/title
    g.fig.text(
        footnote_x, 
        0.01, 
        "Note: n is the group sample size. Dollar amounts in group labels represent that group's actual median out-of-pocket cost.",
        fontsize=11,
        style="italic", 
        color="#555555",
        ha="left"
    )
    
    # Save to file
    if save_to_file:
        plt.savefig(save_to_file, bbox_inches="tight", dpi=200)
        
    plt.show()


# Model reliability analysis 
reliability_labels = [c["label"] for c in reliability_configs]
plot_subgroup_performance(
    subgroup_df,
    reliability_labels,
    "Tuned Models: Subgroup Reliability (Validation)",
    save_to_file="../figures/evaluation/tuned_models_validation_subgroup_reliability.png"
)

# Wide layout for the presentation
plot_subgroup_performance(
    subgroup_df,
    reliability_labels,
    "Tuned Models: Subgroup Reliability (Validation)",
    save_to_file="../docs/slides/assets/tuned_models_validation_subgroup_reliability.png",
    col_wrap=3,
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Fairness Audit</strong> <br>
#     📌 Visualize stratified error for legally protected groups, vulnerable populations, and proxy attributes across all tuned models. 
#     <br><br>
#     Compares subgroup prediction error across protected, vulnerable, and proxy groups to identify reliability gaps and inform model selection, validation, and monitoring.
# </div> 

# %%
# Legally Protected Groups
legally_protected_labels = [c["label"] for c in legally_protected_configs]
plot_subgroup_performance(
    subgroup_df,
    legally_protected_labels,
    "Tuned Models: Subgroup Fairness - Protected Groups (Validation)",
    save_to_file="../figures/evaluation/tuned_models_validation_subgroup_fairness_protected.png"
)

# Vulnerable & Proxy Groups
vulnerable_and_proxy_labels = [c["label"] for c in vulnerable_and_proxy_configs]
plot_subgroup_performance(
    subgroup_df,
    vulnerable_and_proxy_labels,
    "Tuned Models: Subgroup Fairness - Vulnerable & Proxy Groups (Validation)",
    save_to_file="../figures/evaluation/tuned_models_validation_subgroup_fairness_vulnerable_proxy.png"
)


# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights: Stratified Error Analysis (Model Comparison)</b> 
#     <br>
#     <div style="margin-top:10px;"><strong>Model Reliability</strong></div>
#     <ul>
#         <li><strong>Actual cost range:</strong> MdAE rises exponentially with higher actual costs. Models converge at the Top 5% (~\$9.5k error), highlighting the noise limit of healthcare data (e.g., random catastrophic events that cannot be predicted from survey demographics). Elastic Net struggles with Zero Costs (\$90 vs. \$29–\$31 for tree models) due to its linear assumptions.</li>
#         <li><strong>Predicted cost range:</strong> MdAE rises with predicted costs. Random Forest is the most reliable for "Very High Spend" predictions (\$751 MdAE) vs. Elastic Net (\$1,095), indicating smaller typical errors for tree-based models among people predicted to have high costs.</li>
#         <li><strong>Health:</strong> Errors rise as physical health declines. At the "Poor" stratum, Elastic Net (\$799) produces nearly 2× the error of tree models (~\$420), which better capture the non-linear relationship for high-complexity patients.</li>
#         <li><strong>Insurance:</strong> Largest error for Private, followed by Public Insurance. Least error for Uninsured. Notably, Elastic Net (\$95) shows 3–4× the error of tree models (~\$30) for the Uninsured, failing to capture the sharp spending constraints of this near-zero cluster.</li>
#         <li><strong>Chronic conditions:</strong> Error rises with the number of conditions. At 4+ conditions, tree models plateau (~\$500), while Elastic Net jumps to \$799 (a 1.6× gap). This may reflect that tree models better capture the "cost saturation effect" of extreme medical complexity (e.g., due to combined doctor visits/medication or out-of-pocket maximums in insurance plan).</li>
#     </ul>
#     <div style="margin-top:10px;"><strong>Fairness Audit</strong></div>
#     <ul>
#         <li><strong>Sex:</strong> Female/Male disparity is consistent (~1.5×) across all architectures and may reflect differences in utilization and cost variability (e.g., reproductive care). Elastic Net shows the highest disparity (2.1×) due to its exceptionally low male error (\$117).</li>
#         <li><strong>Age:</strong> Prediction error increases with age across all models (4–6× larger error for oldest vs. youngest adults). Architectures converge for the 65+ group (~\$470), consistent with greater clinical complexity and cost variability among older adults.</li>
#         <li><strong>Race/Ethnicity:</strong> Error is highest for White (\$317–\$336) and lower for Hispanic and Black populations (~\$100–\$140). All models agree on this pattern, which likely reflects data properties: White spending is more spread out, while minority spending is more concentrated at lower levels.</li>
#         <li><strong>Family Income:</strong> Error rises with family income across all models (4–7× larger error for highest vs. lowest income group).</li>
#         <li><strong>Education:</strong> A strong monotonic gradient from No Degree to Doctorate appears across all models, though models diverge at the top: XGBoost (\$837) shows the highest Doctorate MdAE compared to Elastic Net (\$611) and RF (\$577). The overall gradient (No Degree to Doctorate: 8–12× ratio) is consistent with education acting as a proxy for income, insurance, and differences in spending variance.</li>
#         <li><strong>Mental health:</strong> Error rises as mental health declines. Elastic Net is the most precise for "Excellent" mental health (\$115) but the least precise for "Poor" mental health (\$644), where non-linear models better handle the complex comorbidities.</li>
#         <li><strong>Walking limitations:</strong> Prediction error is larger when having walking limitations compared to not (3–4× ratio). Elastic Net is better than tree-based models when walking limitations are absent but worse when they are present, reflecting that linear models struggle more with the medical complexity.</li>
#         <li><strong>Region:</strong> Smallest disparity of any audited dimension. South and West show slightly lower prediction error compared to Northeast and Midwest.</li>
#     </ul>
#     <div style="margin-top:10px;"><strong>Overall Assessment:</strong> Subgroup error patterns are broadly consistent across model architectures, making an architecture-specific fairness issue less likely. Tree-based models are more reliable for several higher-complexity protected and vulnerable groups, while Elastic Net performs best mainly for lower-complexity groups. Together with the heteroscedasticity results, this supported selecting XGBoost for the final quantile regression model, where prediction ranges can communicate uncertainty directly. The audit provides a transparent basis for model selection and identifies higher-error groups for continued validation and monitoring, aligning with NIST AI RMF risk measurement and management practices.</div>
# </div>
# %% [markdown]
# <div style="background-color:#f0f7ff; padding:15px; border:3px solid #cfe2ff; border-radius:6px; margin-bottom:16px;">
#     <strong>⚖️ Responsible AI</strong> <br>
#     The US-focused product uses survey-weighted evaluation, subgroup audits, uncertainty-aware predictions, clear scope limits, and privacy-preserving monitoring to manage model risk.
#     <p style="margin-top:10px;">
#         For details, refer to: <a href="../docs/responsible_ai.md">docs/responsible_ai.md</a>
#     </p>
# </div>
#

# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Quantile Regression</h1>
# </div> 
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <strong>"Plan Around + Safety Cushion" Approach</strong> <br> 
#     For the medical cost planner, adopt a "Plan Around + Safety Cushion" approach to give app users a useful estimate of yearly out-of-pocket costs.
# <br><br>
# <strong>Rationale: Why Prediction Ranges Matter</strong> <br>
# Standard models provide a point estimate (a single mean or median) that implies false precision. A better approach is to show a plan-around estimate, a typical range, and a safety cushion so users can act on the result without needing deep technical knowledge.
#
# *   <b>Heteroscedasticity:</b> Residual plots confirm a "fan shape" where error variance is not constant. As medical complexity increases, the spread of possible outcomes grows. A single number cannot capture this shifting uncertainty.
# *   <b>Stratified Error:</b> Prediction error varies across user segments, confirming that "average error" is misleading. Lower-risk users have more predictable costs (narrower range), while higher-risk users face more uncertainty (wider range). A single number would over-prepare the healthy and under-prepare the sick. 
#
# <strong>The Solution: Quantile Regression</strong> <br>
# Instead of one "best guess", train models to predict specific percentiles of the cost distribution. This allows the medical cost planner to communicate uncertainty directly to the user without needing deep understanding of statistics:
#
# <table style="width:70%; border-collapse: collapse; margin-top: 10px; font-size: 0.9em;">
#     <thead>
#         <tr style="border-bottom: 2px solid #d0e7fa; text-align: left;">
#             <th style="padding: 8px; width: 18%;">Scenario</th>
#             <th style="padding: 8px; width: 18%;">Quantile</th>
#             <th style="padding: 8px; width: 28%;">Purpose</th>
#             <th style="padding: 8px; width: 36%;">Budgeting Use</th>
#         </tr>
#     </thead>
#     <tbody>
#         <tr style="border-bottom: 1px solid #eef7fe;">
#             <td style="padding: 8px;"><b>Plan Around</b></td>
#             <td style="padding: 8px;"><code>0.50</code> (Median)</td>
#             <td style="padding: 8px;">Half of similar people spend less; half spend more.</td>
#             <td style="padding: 8px;">Simple anchor for basic budgeting.</td>
#         </tr>
#         <tr style="border-bottom: 1px solid #eef7fe;">
#             <td style="padding: 8px;"><b>Typical Range</b></td>
#             <td style="padding: 8px;"><code>0.25</code> to <code>0.75</code></td>
#             <td style="padding: 8px;">Middle 50% of similar profiles.</td>
#             <td style="padding: 8px;">Expected range for FSA/HSA planning.</td>
#         </tr>
#         <tr>
#             <td style="padding: 8px;"><b>Safety Cushion</b></td>
#             <td style="padding: 8px;"><code>0.90</code></td>
#             <td style="padding: 8px;">Higher-cost year.</td>
#             <td style="padding: 8px;">Emergency fund and risk planning.</td>
#         </tr>
#     </tbody>
# </table>
# Recommendation: Display q50 as "Plan around", q25-q75 as the "Typical range", and q90 as the "Safety cushion". Show the shared planning note when predicted q90 meets or exceeds the fixed validation-derived high-cost cutoff, or supplied answers indicate poor mental health, low income, or a doctorate degree. Missing optional inputs or public-only insurance can trigger other planning notes even when predicted costs are lower.
# <br><br>
#     <strong>Illustrative Prediction Outputs</strong><br>
#     These profiles illustrate how the estimates could be presented to users. The lower-cost amounts are illustrative; the higher-cost amounts match the README example prediction.
# <table style="width:100%; border-spacing: 10px 0px; border-collapse: separate; margin-top: 10px;">
#     <tr>
#         <td style="width: 50%; padding: 0 10px; vertical-align: bottom;">
#             <strong>Lower-Cost Profile</strong><br>
#             <i>28-year-old with no chronic conditions</i>
#         </td>
#         <td style="width: 50%; padding: 0 10px; vertical-align: bottom;">
#             <strong>Higher-Cost Profile</strong><br>
#             <i>69-year-old with arthritis</i>
#         </td>
#     </tr>
#     <tr>
#         <td style="background-color: #fcfcfc; border: 1px solid #ddd; padding: 15px; vertical-align: top; border-radius: 4px;">
#             <b>Your Estimated Yearly Out-of-Pocket Costs</b><br><br>
#             💰 <b>Plan around:</b> \$180<br>
#             📊 <b>Typical range:</b> \$50 – \$450<br>
#             🛡️ <b>Safety cushion:</b> \$900<br><br>
#             <span style="font-size: 0.85em; color: #555;">Plan around gives you an estimate of your typical costs. The typical range shows how much those costs usually vary. The safety cushion helps you budget for a higher-cost year. Costs can still be higher.</span>
#         </td>
#         <td style="background-color: #fcfcfc; border: 1px solid #ddd; padding: 15px; vertical-align: top; border-radius: 4px;">
#             <b>Your Estimated Yearly Out-of-Pocket Costs</b><br><br>
#             💰 <b>Plan around:</b> \$895<br>
#             📊 <b>Typical range:</b> \$400 – \$2,025<br>
#             🛡️ <b>Safety cushion:</b> \$3,852<br><br>
#             <span style="font-size: 0.85em; color: #555;">
#                 Plan around gives you an estimate of your typical costs. The typical range shows how much those costs usually vary. The safety cushion helps you budget for a higher-cost year. Costs can still be higher.
#             </span>
#             <br><br>
#             <b>Planning note</b><br>
#             <span style="font-size: 0.85em; color: #555;">Costs for profiles like yours can vary a lot. To reduce the risk of underbudgeting, consider planning closer to the safety cushion.</span>
#         </td>
#     </tr>
# </table>
# </div>

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <strong>Implementation Decisions</strong>
# <br><br>
# <strong>1. Model Selection: XGBoost Only</strong> <br>
# Train quantile regression using XGBoost only (not Elastic Net or Random Forest). The goal is not just the lowest single-number error; the goal is a useful planning range:
#     <ul style="margin-top:8px">
#         <li><b>XGBoost differentiates best:</b> Predictions span up to \$2,114 (10× Elastic Net's \$217 and 1.7× Random Forest's \$1,273). A model that better separates low-cost from high-cost individuals is more likely to produce useful quantile ranges.</li>
#         <li><b>Native multi-quantile support:</b> XGBoost's <code>reg:quantileerror</code> objective trains all four quantiles (0.25, 0.50, 0.75, 0.90) in a single model via the <code>quantile_alpha</code> parameter. Elastic Net would require <code>sklearn.linear_model.QuantileRegressor</code> (separate model per quantile) and Random Forest would require the external <code>quantile-forest</code> package, both adding complexity without changing the conclusion.</li>
#         <li><b>Deployment efficiency:</b> A single multi-quantile XGBoost model produces one <code>.joblib</code> artifact instead of 4 separate model files.</li>
#         <li><b>Metrics to confirm before release:</b> Evaluate q50 MdAE, pinball loss for each quantile, interval coverage, mean interval width, and subgroup performance on the untouched test set. Coverage alone is not enough: intervals also need to be narrow enough to help users make decisions.</li>
#     </ul>
# <strong>2. Calibration: Conformalized Quantile Regression (CQR)</strong> <br>
# Raw quantile regression has no coverage guarantee. The predicted "Typical Range" (q25–q75) might actually contain only 40% or 60% of real outcomes, not the intended 50%. CQR adds a calibration step that adjusts the intervals to provide a finite-sample coverage guarantee.
# <ul>
#     <li><b>Phase 1 (QR):</b> Train and evaluate raw quantile regression. Measure empirical coverage on the validation set to establish a baseline.</li>
#     <li><b>Phase 2 (CQR - Optional):</b> If Phase 1 coverage deviates significantly from targets (e.g., > ±5%), add a CQR calibration layer to provide a finite-sample coverage guarantee (see <code><a href="../docs/specs/technical_specifications.md" target="_blank">technical specifications</a></code> success metrics).</li>
# </ul>
# <b>Calibration Set (~1,000 samples of train):</b> If Phase 2 is triggered, CQR requires a hold-out calibration set to compute conformity scores. Holding out ~1,000 samples from the training set (~8.5% of 11,814) is large enough for stable conformity score estimation while small enough to not substantially reduce training data quality.
# <br><br>
# <strong>3. Explainability (SHAP): Median Only</strong> <br>
# A quantile model predicts four numbers per user. SHAP values explain feature contributions for a <em>specific</em> prediction target. Those contributions differ across quantiles (e.g., "Diabetes: +1,200" for the median vs. "Diabetes: +3,800" for the 90th percentile). Showing multiple, contradictory SHAP explanations would confuse users.
# <br><br>
# <strong>Decision:</strong> Display SHAP values for the plan-around estimate (median/q50) only. This gives users a single, coherent explanation of which answers contributed most to their estimate. The typical range and safety cushion are presented as context for better financial planning.
# </div>

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <strong>Validation-Set Evaluation</strong><br>
#     The analyses below evaluate the saved XGBoost quantile model on the validation set. Model training, MLflow logging, and artifact generation are handled by <code><a href="../scripts/train_xgboost_quantile.py">scripts/train_xgboost_quantile.py</a></code>. The notebook loads the saved model, metrics, and validation predictions without retraining or overwriting them.
#     <br><br>
#     To reproduce quantile regression training from the project root, run:<br>
#     <code>./.venv-train/Scripts/dvc repro quantile</code>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Pinball Loss & Skill Score</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     💡 <b>What is Pinball Loss?</b>
#     <br>
#     Pinball loss is an asymmetric penalty function used to estimate the prediction performance for specific quantiles. Unlike standard metrics (MSE/MAE) that treat all errors the same, pinball loss penalizes errors differently based on our target:
#     <ul style="margin-top:10px">
#         <li><b>For q90:</b> Under-predicting is 9x more "expensive" (0.90 weight) than over-predicting (0.10). This forces the model to "overshoot" 90% of the data to create a safety cushion.</li>
#         <li><b>For q25:</b> Over-predicting is 3x more "expensive" (0.75 weight) than under-predicting (0.25), forcing the model toward the lower end of costs.</li>
#         <li><b>For q50:</b> Penalties are symmetric (0.50 on both sides). Because every error is multiplied by 0.5, the mean pinball loss is exactly 0.5 * MAE.</li>
#     </ul>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     💡 <b>What is a Quantile Skill Score (QSS)?</b>
#     <br>
#     The QSS measures the improvement of our model compared to a naive baseline (always predicting the same population-level quantile). E.g., a score of 11% for the q90 safety cushion means the model (using the input features) reduced the error penalty by 11% compared to always predicting the 90th percentile.
#     <br><br>
#     <b>Interpretation:</b> There are no generally agreed-upon cutoff values. As a rough guide for this project only:
#     <ul style="margin-top:10px">
#         <li><b>Around 0%:</b> Little or no improvement over the population quantile. Negative values mean worse than the baseline.</li>
#         <li><b>Below about 5%:</b> Small improvement.</li>
#         <li><b>About 5%–15%:</b> Moderate improvement.</li>
#         <li><b>Above about 15%:</b> Large improvement.</li>
#         <li><b>Very high values:</b> May be worth checking for data leakage.</li>
#         <li><b>100%:</b> Perfect predictions.</li>
#     </ul>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Evaluate each quantile using the Pinball Loss and Skill Score.
# </div>

# %%
# Load model 
xgb_quantile_model = load_model("../models/xgb_quantile_model.joblib", verbose=False)

# Predict on training data
y_train_quantile_pred_raw = xgb_quantile_model.predict(X_train_preprocessed)
y_train_quantile_pred = postprocess_quantile_predictions(y_train_quantile_pred_raw)

# Load predictions on validation data
y_val_quantile_pred = load_model("../models/xgb_quantile_predictions.joblib", verbose=False)

quantiles = [0.25, 0.50, 0.75, 0.90]
pinball_results = []

for idx, q in enumerate(quantiles):
    # Model predictions
    y_train_pred_q = y_train_quantile_pred[:, idx]
    y_val_pred_q = y_val_quantile_pred[:, idx]
    
    # Naive baseline predictions (overall weighted quantile of training target)
    train_naive_val = weighted_quantile(y_train, w_train, q)
    y_train_naive = np.full_like(y_train, fill_value=train_naive_val)
    y_val_naive = np.full_like(y_val, fill_value=train_naive_val)
    
    # Calculate weighted pinball loss
    train_loss_model = mean_pinball_loss(y_train, y_train_pred_q, alpha=q, sample_weight=w_train)
    val_loss_model = mean_pinball_loss(y_val, y_val_pred_q, alpha=q, sample_weight=w_val)
    
    train_loss_naive = mean_pinball_loss(y_train, y_train_naive, alpha=q, sample_weight=w_train)
    val_loss_naive = mean_pinball_loss(y_val, y_val_naive, alpha=q, sample_weight=w_val)
    
    # Calculate Quantile Skill Score (QSS)
    train_qss = 1.0 - (train_loss_model / train_loss_naive)
    val_qss = 1.0 - (val_loss_model / val_loss_naive)
    
    # Train/Val delta (overfitting measure)
    delta_percent = ((val_loss_model - train_loss_model) / train_loss_model) * 100
    
    pinball_results.append({
        "Quantile": f"q{int(q*100)}",
        "Model Pinball Loss": val_loss_model,
        "Pinball Loss (Train)": train_loss_model,
        "Pinball Delta %": delta_percent,
        "Skill Score": val_qss,
        "Skill Score (Train)": train_qss,
    })

pinball_df = pd.DataFrame(pinball_results)
display(
    pinball_df.style
    .hide()
    .pipe(add_table_caption, "XGBoost Quantile Regression: Pinball Loss & Skill Scores (Validation)")
    .format("${:,.2f}", subset=["Model Pinball Loss", "Pinball Loss (Train)"])
    .format("{:.2%}", subset=["Skill Score", "Skill Score (Train)"])
    .format("{:+.2f}%", subset=["Pinball Delta %"])
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Higher Skill at Upper Quantiles:</strong> The Quantile Skill Score triples from q25 (3.7%) to q75 (11.1%) on the validation set. This shows the model's features are more informative for predicting high compared to low out-of-pocket costs. At the low end, costs are mostly "noise" (random office visits, one-off prescriptions). There isn't much "skill" to be had, because low costs are somewhat random for everyone.</li>
#         <li><strong>q90 Overfitting:</strong> Pinball loss deltas are small for q25–q75 (absolute delta ≤ 1.3%), but the q90 delta jumps to +5.8%. More tellingly, the q90 QSS drops from 18.7% (train) to 10.8% (val), a 7.8 percentage point gap, far larger than the ~3% gaps at other quantiles. This indicates that the model's tail predictions are sensitive to training data outliers, and the apparent q90 superiority on train does not fully generalize.</li>
#         <li><strong>q75 vs. q90 Pinball Loss:</strong> While the absolute Pinball Loss peaks at q75 (\$580), it drops at q90 (\$502) due to the asymmetric penalty structure: at q90, over-predictions are penalized at only 10% weight, allowing the model to provide a conservative safety cushion with lower overall penalty.</li>
#         <li><strong>Practical Implication:</strong> On validation data, q75 (11.1%) and q90 (10.8%) achieve nearly identical skill scores. The safety cushion (q90) remains useful as a conservative upper bound for budgeting, but users should be aware that its precision is no better than the typical range upper bound (q75). Its value lies in the asymmetric "better safe than sorry" design, not in superior predictive accuracy.</li>
#     </ul>
# </div>


# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Quantile Calibration</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     💡 <b>What is Quantile Calibration?</b>
#     <br>
#     Quantile regression models should be well calibrated, meaning each predicted quantile behaves like the probability level it claims. A well-calibrated q25 should be greater than or equal to the actual cost for about 25% of the population, q50 for about 50%, q75 for about 75%, and q90 for about 90%.
#     <br><br>
#     <b>Quantile Coverage vs. Interval Coverage</b> <br> 
#     Quantile coverage checks each predicted quantile directly. Interval coverage checks whether actual costs fall between two endpoints, such as q25 and q75. Reporting both matters because the q25–q75 interval can have acceptable 50% coverage even when both endpoints are shifted in the same direction.
#     <br><br>
#     <b>Calibration Error</b> <br>
#     Calibration error is empirical coverage minus the nominal quantile level. Positive values mean the quantile is too high/conservative; negative values mean it is too low/aggressive. For this project, errors within about 5% are acceptable validation diagnostics; errors beyond about 10% would usually require recalibration or a clearer release warning.
#     <br><br>
#     <b>Metric Confidence Intervals</b> <br>
#     Bootstrap confidence intervals are calculated for metrics on the validation data. They are for the metrics, not prediction intervals for individual users. Each bootstrap sample resamples rows with replacement while keeping actual cost, predicted quantiles, and survey weight together.
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Compare nominal quantile levels with empirical weighted coverage.
# </div>

# %%
N_BOOTSTRAP = 1000


def get_bootstrap_ci(samples, confidence=0.95):
    """
    Get a percentile confidence interval from bootstrap metric samples.

    Args:
        samples (array-like): Recomputed metric values from bootstrap resamples.
        confidence (float): Confidence level for the percentile interval. Defaults to 95%.

    Returns:
        tuple: Lower and upper confidence interval bounds.
    """
    alpha = 1 - confidence
    return np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def generate_quantile_metric_bootstrap_samples(
    y_true,
    y_pred,
    weights,
    quantiles,
    n_bootstrap=1000,
    random_state=RANDOM_STATE,
):
    """
    Generate bootstrap samples for key quantile regression metrics.

    This function returns the bootstrap distribution for each metric, not the
    summarized confidence intervals. Use get_bootstrap_ci() to convert
    any returned metric sample into a confidence interval.

    Metrics returned:
        - q25/q50/q75/q90 empirical coverage, based on quantiles
        - q50 MdAE
        - q50 MAE
        - q50 R²
        - q25-q75 interval coverage
        - q25-q75 mean interval width
        - q50-q90 mean safety cushion width

    Args:
        y_true (array-like): Actual costs.
        y_pred (np.ndarray): Predictions with one column per quantile.
        weights (array-like): Survey weights.
        quantiles (list): Quantile levels matching prediction columns.
        n_bootstrap (int): Number of bootstrap resamples.
        random_state (int): Random seed for reproducibility.

    Returns:
        dict: Recomputed metric samples for calibration and product metrics.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    weights = np.asarray(weights)
    n_obs = len(y_true)

    bootstrap_samples = {
        **{f"q{int(q * 100)}_coverage": np.empty(n_bootstrap) for q in quantiles},
        "q50_mdae": np.empty(n_bootstrap),
        "q50_mae": np.empty(n_bootstrap),
        "q50_r2": np.empty(n_bootstrap),
        "q25_q75_coverage": np.empty(n_bootstrap),
        "q25_q75_width": np.empty(n_bootstrap),
        "q50_q90_width": np.empty(n_bootstrap),
    }

    for sample_idx in range(n_bootstrap):
        row_idx = rng.integers(0, n_obs, size=n_obs)
        y_boot = y_true[row_idx]
        pred_boot = y_pred[row_idx]
        w_boot = weights[row_idx]

        q25_pred, q50_pred, q75_pred, q90_pred = pred_boot.T

        for quantile_idx, q in enumerate(quantiles):
            bootstrap_samples[f"q{int(q * 100)}_coverage"][sample_idx] = np.average(
                y_boot <= pred_boot[:, quantile_idx],
                weights=w_boot,
            )

        bootstrap_samples["q50_mdae"][sample_idx] = median_absolute_error(
            y_boot,
            q50_pred,
            sample_weight=w_boot,
        )
        bootstrap_samples["q50_mae"][sample_idx] = mean_absolute_error(
            y_boot,
            q50_pred,
            sample_weight=w_boot,
        )
        bootstrap_samples["q50_r2"][sample_idx] = r2_score(
            y_boot,
            q50_pred,
            sample_weight=w_boot,
        )
        bootstrap_samples["q25_q75_coverage"][sample_idx] = np.average(
            (y_boot >= q25_pred) & (y_boot <= q75_pred),
            weights=w_boot,
        )
        bootstrap_samples["q25_q75_width"][sample_idx] = np.average(q75_pred - q25_pred, weights=w_boot)
        bootstrap_samples["q50_q90_width"][sample_idx] = np.average(q90_pred - q50_pred, weights=w_boot)

    return bootstrap_samples


val_quantile_metric_bootstrap_samples = generate_quantile_metric_bootstrap_samples(
    y_val,
    y_val_quantile_pred,
    w_val,
    quantiles,
    n_bootstrap=N_BOOTSTRAP,
)

quantile_coverage_results = []

for idx, q in enumerate(quantiles):
    quantile_label = f"q{int(q * 100)}"
    train_coverage = np.average(y_train <= y_train_quantile_pred[:, idx], weights=w_train)
    val_coverage = np.average(y_val <= y_val_quantile_pred[:, idx], weights=w_val)
    ci_lower, ci_upper = get_bootstrap_ci(val_quantile_metric_bootstrap_samples[f"{quantile_label}_coverage"])

    quantile_coverage_results.append({
        "Quantile": quantile_label,
        "Nominal Level": q,
        "Coverage (Val, 95% CI)": f"{val_coverage:.1%} [{ci_lower:.1%}, {ci_upper:.1%}]",
        "Calibration Error": val_coverage - q,
        "Coverage (Train)": train_coverage,
        "Empirical Coverage (Val)": val_coverage,
    })

quantile_coverage_df = pd.DataFrame(quantile_coverage_results)

display(
    quantile_coverage_df.style
    .hide()
    .pipe(add_table_caption, "XGBoost Quantile Calibration (Validation)")
    .format("{:.1%}", subset=[
        "Nominal Level",
        "Coverage (Train)",
    ])
    .format("{:+.1%}", subset=["Calibration Error"])
    .hide(axis="columns", subset=["Empirical Coverage (Val)"])
)

# %%
fig, ax = plt.subplots(figsize=(7, 5))

ax.plot([0, 1], [0, 1], color="#4A4A4A", linestyle="--", linewidth=1.5, label="Perfect calibration")
ax.plot(
    quantile_coverage_df["Nominal Level"],
    quantile_coverage_df["Coverage (Train)"],
    marker="o",
    linewidth=2,
    color=SAMPLE_COLOR,
    label="Training",
)
ax.plot(
    quantile_coverage_df["Nominal Level"],
    quantile_coverage_df["Empirical Coverage (Val)"],
    marker="o",
    linewidth=2,
    color=POP_COLOR,
    label="Validation",
)

for _, row in quantile_coverage_df.iterrows():
    calibration_error = row["Calibration Error"]
    nominal_level = row["Nominal Level"]
    empirical_coverage = row["Empirical Coverage (Val)"]

    ax.vlines(
        x=nominal_level,
        ymin=nominal_level,
        ymax=empirical_coverage,
        color=POP_COLOR,
        linewidth=1.2,
        alpha=0.55,
    )
    ax.annotate(
        row["Quantile"],
        xy=(nominal_level, empirical_coverage),
        xytext=(0, 13),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#333333",
    )

    ax.annotate(
        f"{calibration_error:+.1%}",
        xy=(nominal_level, nominal_level + calibration_error / 2),
        xytext=(-12, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8,
        color=POP_COLOR,
    )

percent_fmt = plt.FuncFormatter(lambda x, _: f"{x:.0%}")
ax.xaxis.set_major_formatter(percent_fmt)
ax.yaxis.set_major_formatter(percent_fmt)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Nominal Quantile Level")
ax.set_ylabel("Coverage (Weighted)")
ax.set_title("XGBoost Quantile Calibration: Nominal vs. Empirical Coverage", fontsize=13, fontweight="bold", pad=20)
ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9, 1.0])
ax.set_yticks([0, 0.25, 0.5, 0.75, 0.9, 1.0])
ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.text(
    0.01,
    0.01,
    "Note: Annotated percentages show calibration error on the validation data.",
    ha="left",
    fontsize=9,
    style="italic",
    color="#555555",
)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.show()

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Good Overall Calibration:</strong> q50, q75, and q90 are close to their nominal levels and the 95% confidence intervals contain the nominal levels. This confirms good calibration for the plan-around estimate and safety cushion.</li>
#         <li><strong>q25 is Slightly Conservative:</strong> q25 covers about 30.4% instead of 25% on the validation data. Since the nominal 25% fall outside the 95% CI [27.6%, 33.4%], this over-coverage is statistically significant. Decision: Monitor, Not Block. The q25 systematic shift is worth revisiting on the final holdout test set.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Product Metrics</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px; margin-bottom:12px;">
#     ℹ️ <b>Product-Facing Evaluation Metrics</b> <br>
#     The calibration section above checks whether each quantile endpoint is statistically trustworthy. This section translates those endpoints into the user-facing prediction estimates: plan-around estimate (q50), typical range (q25–q75), and safety cushion (q90). A prediction model must be both reliable and specific enough to be useful for out-of-pocket cost planning.
#     <br><br>
#     <b>Release Gate vs. Product Target</b> <br>
#     Defined release gates and product target performance for each metric, or clarified whenever the metric is only for additional diagnostic purposes.
#     <ul style="margin-top:8px">
#         <li><b>Release gate:</b> Minimum acceptable performance required to ship. Used for pass/fail decisions.</li>
#         <li><b>Product target:</b> Stronger performance that means the model has high usefulness for budgeting.</li>
#         <li><b>Diagnostic metric:</b> Monitored for model understanding, but not used as a pass/fail requirement.</li>
#     </ul>
#     <b>Product Coverage</b> <br>
#     Typical range coverage measures how often actual costs fall between q25 and q75. Safety cushion coverage is the q90 coverage already checked in the calibration section, repeated here because it is also a release metric for the product. Under-coverage means ranges are too narrow so that users encounter unexpectedly high costs more often than the app implies. Over-coverage means ranges are too wide, which is safer, but less useful for concrete budgeting.
#     <ul style="margin-top:8px">
#         <li><b>Typical range coverage (q25–q75):</b> Release gate = 45–55%; product target = 50%.</li>
#         <li><b>Safety cushion coverage (q90):</b> Release gate = 85–95%; product target = 90%.</li>
#     </ul>
#     <b>Interval Width</b> <br>
#     Interval width measures sharpness: how specific the predicted dollar range is. Coverage without reasonable width is not enough, because a model can meet coverage targets by returning overly broad ranges. Typical range width is q75 - q25. Safety cushion width is q90 - q50, measuring how much extra budget the safety cushion adds above the plan-around estimate. Reported mean widths are survey-weighted averages across users, not the range for any single individual.
#     <ul style="margin-top:8px">
#         <li><b>Typical range mean width (q25–q75):</b> Release gate &lt; \$1,500; product target &lt; \$1,000.</li>
#         <li><b>Safety cushion mean width (q50–q90):</b> Release gate &lt; \$3,500; product target &lt; \$2,500.</li>
#     </ul>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Evaluate XGBoost quantile regression metrics for the plan-around estimate (q50), typical range (q25-q75), and safety cushion (q90).
# </div>

# %%
xgb_quantile_metrics = load_metrics("../models/xgb_quantile_metrics.json")
metrics = xgb_quantile_metrics["XGBoost (Quantile)"]
y_val_pred_q25, y_val_pred_q50, y_val_pred_q75, y_val_pred_q90 = y_val_quantile_pred.T


def style_status_cells(value):
    """Color-code compact status cells."""
    if value == "Pass":
        return "background-color: #d4edda"
    if value == "Review":
        return "background-color: #fff3cd"
    if value == "Fail":
        return "background-color: #f8d7da"
    return ""


DOLLAR = r"\$"  # Escape dollar signs so Jupyter Notebook renders table cells correctly.


def format_metric_value(value, metric_format):
    """Format product metric values for display."""
    if metric_format == "percent":
        return f"{value:.1%}"
    if metric_format == "decimal":
        return f"{value:.2f}"
    if metric_format == "currency_0":
        return f"{DOLLAR}{value:,.0f}"
    return f"{DOLLAR}{value:,.2f}"


def format_metric_with_ci(value, samples, metric_format):
    """Format metric estimates with an inline bootstrap confidence interval."""
    ci_lower, ci_upper = get_bootstrap_ci(samples)
    return (
        f"{format_metric_value(value, metric_format)} "
        f"[{format_metric_value(ci_lower, metric_format)}, {format_metric_value(ci_upper, metric_format)}]"
    )


def format_metric_delta(train_value, val_value):
    """Format validation-vs-training relative delta."""
    if train_value == 0:
        return "n/a"
    return f"{((val_value - train_value) / train_value) * 100:+.1f}%"


PRODUCT_METRIC_GATES_AND_TARGETS = {
    "Plan Around MdAE (q50)": {
        "Release Gate": f"< {DOLLAR}500",
        "Product Target": f"< {DOLLAR}350",
    },
    "Plan Around MAE (q50)": {
        "Release Gate": "Diagnostic",
        "Product Target": "Diagnostic",
    },
    "Plan Around R² (q50)": {
        "Release Gate": "Diagnostic",
        "Product Target": "Diagnostic",
    },
    "Typical Range Coverage (q25–q75)": {
        "Release Gate": "45%–55%",
        "Product Target": "50%",
    },
    "Safety Cushion Coverage (q90)": {
        "Release Gate": "85%–95%",
        "Product Target": "90%",
    },
    "Typical Range Mean Width": {
        "Release Gate": f"< {DOLLAR}1,500",
        "Product Target": f"< {DOLLAR}1,000",
    },
    "Safety Cushion Mean Width": {
        "Release Gate": f"< {DOLLAR}3,500",
        "Product Target": f"< {DOLLAR}2,500",
    },
}


# Reshape for metrics display table: Metrics in index, Training/Validation in columns
product_metric_specs = [
    {
        "Metric": "Plan Around MdAE (q50)",
        "Training": metrics["train_q50_mdae"],
        "Validation": metrics["val_q50_mdae"],
        "Samples": val_quantile_metric_bootstrap_samples["q50_mdae"],
        "Format": "currency_2",
    },
    {
        "Metric": "Plan Around MAE (q50)",
        "Training": metrics["train_q50_mae"],
        "Validation": metrics["val_q50_mae"],
        "Samples": val_quantile_metric_bootstrap_samples["q50_mae"],
        "Format": "currency_2",
    },
    {
        "Metric": "Plan Around R² (q50)",
        "Training": metrics["train_q50_r2"],
        "Validation": metrics["val_q50_r2"],
        "Samples": val_quantile_metric_bootstrap_samples["q50_r2"],
        "Format": "decimal",
    },
    {
        "Metric": "Typical Range Coverage (q25–q75)",
        "Training": metrics["train_q25_q75_coverage"],
        "Validation": metrics["val_q25_q75_coverage"],
        "Samples": val_quantile_metric_bootstrap_samples["q25_q75_coverage"],
        "Format": "percent",
    },
    {
        "Metric": "Safety Cushion Coverage (q90)",
        "Training": metrics["train_q90_coverage"],
        "Validation": metrics["val_q90_coverage"],
        "Samples": val_quantile_metric_bootstrap_samples["q90_coverage"],
        "Format": "percent",
    },
    {
        "Metric": "Typical Range Mean Width",
        "Training": metrics["train_q25_q75_width"],
        "Validation": metrics["val_q25_q75_width"],
        "Samples": val_quantile_metric_bootstrap_samples["q25_q75_width"],
        "Format": "currency_0",
    },
    {
        "Metric": "Safety Cushion Mean Width",
        "Training": metrics["train_q50_q90_width"],
        "Validation": metrics["val_q50_q90_width"],
        "Samples": val_quantile_metric_bootstrap_samples["q50_q90_width"],
        "Format": "currency_0",
    },
]

metrics_display = []

for metric_spec in product_metric_specs:
    metric_format = metric_spec["Format"]
    validation_display = (
        format_metric_value(metric_spec["Validation"], metric_format)
        if metric_spec["Samples"] is None
        else format_metric_with_ci(metric_spec["Validation"], metric_spec["Samples"], metric_format)
    )

    metrics_display.append({
        "Metric": metric_spec["Metric"],
        "Validation (95% CI)": validation_display,
        "Release Gate": PRODUCT_METRIC_GATES_AND_TARGETS[metric_spec["Metric"]]["Release Gate"],
        "Product Target": PRODUCT_METRIC_GATES_AND_TARGETS[metric_spec["Metric"]]["Product Target"],
        "Training": format_metric_value(metric_spec["Training"], metric_format),
        "Val-Train Delta %": format_metric_delta(metric_spec["Training"], metric_spec["Validation"]),
    })

metrics_df = pd.DataFrame(metrics_display).set_index("Metric")
metrics_df.index.name = None

display(
    metrics_df.style
    .pipe(add_table_caption, "XGBoost Quantile Regression: Product Metrics")
)

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     💡 <b>Winkler Interval Score</b>
#     <br>
#     Coverage and width diagnose intervals separately. The Winkler interval score evaluates both together: it rewards narrow intervals when the actual cost falls inside the range and adds a penalty when the actual cost falls below q25 or above q75. Lower scores are better.
#     <br><br>
#     The interval skill score compares the model's Winkler interval score with a naive baseline that always predicts the same population q25–q75 interval from the training data. Positive skill means the model provides better typical ranges than a generic population range. 
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Evaluate the q25–q75 typical range using Winkler interval score and compare it with a naive population interval baseline.
# </div>

# %%
def interval_score(y_true, lower_pred, upper_pred, alpha, sample_weight=None):
    """
    Calculate the average interval score for prediction intervals.

    Lower scores are better. The score rewards narrow intervals when actual values fall 
    inside the interval and penalizes misses by distance outside the interval.

    Args:
        y_true (array-like): Actual values.
        lower_pred (array-like): Lower interval bounds.
        upper_pred (array-like): Upper interval bounds.
        alpha (float): Miss probability. For q25-q75, alpha=0.50.
        sample_weight (array-like, optional): Sample weights.

    Returns:
        float: Average interval score.
    """
    y_true = np.asarray(y_true)
    lower_pred = np.asarray(lower_pred)
    upper_pred = np.asarray(upper_pred)

    width = upper_pred - lower_pred
    below_penalty = np.where(y_true < lower_pred, (2 / alpha) * (lower_pred - y_true), 0)
    above_penalty = np.where(y_true > upper_pred, (2 / alpha) * (y_true - upper_pred), 0)
    scores = width + below_penalty + above_penalty

    if sample_weight is None:
        return np.mean(scores)
    return np.average(scores, weights=sample_weight)


def generate_interval_score_bootstrap_samples(
    y_true,
    lower_pred,
    upper_pred,
    weights,
    naive_lower,
    naive_upper,
    alpha=0.50,
    n_bootstrap=1000,
    random_state=RANDOM_STATE,
):
    """
    Generate bootstrap samples for model, naive, and skill-score interval metrics.

    This function returns the bootstrap distribution for each metric, not the
    summarized confidence intervals. Use get_bootstrap_ci() to convert
    any returned metric sample into a percentile confidence interval.

    Metrics returned:
        - XGBoost q25-q75 Winkler interval score
        - Naive population q25-q75 Winkler interval score
        - Interval skill score, comparing XGBoost against the naive baseline

    Args:
        y_true (array-like): Actual validation costs.
        lower_pred (array-like): Model lower interval bounds.
        upper_pred (array-like): Model upper interval bounds.
        weights (array-like): Validation survey weights.
        naive_lower (float): Naive lower interval bound.
        naive_upper (float): Naive upper interval bound.
        alpha (float): Miss probability.
        n_bootstrap (int): Number of bootstrap resamples.
        random_state (int): Random seed for reproducibility.

    Returns:
        dict: Recomputed metric samples for model, naive, and skill-score interval metrics.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    lower_pred = np.asarray(lower_pred)
    upper_pred = np.asarray(upper_pred)
    weights = np.asarray(weights)
    n_obs = len(y_true)

    bootstrap_samples = {
        "model_interval_score": np.empty(n_bootstrap),
        "naive_interval_score": np.empty(n_bootstrap),
        "interval_skill_score": np.empty(n_bootstrap),
    }

    for sample_idx in range(n_bootstrap):
        row_idx = rng.integers(0, n_obs, size=n_obs)
        y_boot = y_true[row_idx]
        lower_boot = lower_pred[row_idx]
        upper_boot = upper_pred[row_idx]
        w_boot = weights[row_idx]

        model_score = interval_score(y_boot, lower_boot, upper_boot, alpha, sample_weight=w_boot)
        naive_score = interval_score(
            y_boot,
            np.full_like(y_boot, naive_lower, dtype=float),
            np.full_like(y_boot, naive_upper, dtype=float),
            alpha,
            sample_weight=w_boot,
        )

        bootstrap_samples["model_interval_score"][sample_idx] = model_score
        bootstrap_samples["naive_interval_score"][sample_idx] = naive_score
        bootstrap_samples["interval_skill_score"][sample_idx] = 1 - (model_score / naive_score)

    return bootstrap_samples


naive_q25 = weighted_quantile(y_train, w_train, 0.25)
naive_q75 = weighted_quantile(y_train, w_train, 0.75)

val_interval_score_bootstrap_samples = generate_interval_score_bootstrap_samples(
    y_val,
    y_val_pred_q25,
    y_val_pred_q75,
    w_val,
    naive_q25,
    naive_q75,
    n_bootstrap=N_BOOTSTRAP,
)

model_interval_score = interval_score(
    y_val,
    y_val_pred_q25,
    y_val_pred_q75,
    alpha=0.50,
    sample_weight=w_val,
)
naive_interval_score = interval_score(
    y_val,
    np.full_like(y_val, naive_q25, dtype=float),
    np.full_like(y_val, naive_q75, dtype=float),
    alpha=0.50,
    sample_weight=w_val,
)
interval_skill_score = 1 - (model_interval_score / naive_interval_score)

interval_score_specs = [
    {
        "Metric": "XGBoost Winkler Interval Score",
        "Validation": model_interval_score,
        "Samples": val_interval_score_bootstrap_samples["model_interval_score"],
        "Format": "currency_0",
    },
    {
        "Metric": "Naive Winkler Interval Score",
        "Validation": naive_interval_score,
        "Samples": val_interval_score_bootstrap_samples["naive_interval_score"],
        "Format": "currency_0",
    },
    {
        "Metric": "Interval Skill Score",
        "Validation": interval_skill_score,
        "Samples": val_interval_score_bootstrap_samples["interval_skill_score"],
        "Format": "percent",
    },
]

interval_score_display = []

for metric_spec in interval_score_specs:
    interval_score_display.append({
        "Metric": metric_spec["Metric"],
        "Estimate (95% CI)": format_metric_with_ci(
            metric_spec["Validation"],
            metric_spec["Samples"],
            metric_spec["Format"],
        ),
    })

interval_score_df = pd.DataFrame(interval_score_display).set_index("Metric")
interval_score_df.index.name = None

display(
    interval_score_df.style
    .pipe(add_table_caption, "Typical Range: Winkler Interval Score (Validation)")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Good Interval Calibration:</strong> The model achieves 48.6% coverage for the typical range (Target: 50%) and 88.7% for the safety cushion (Target: 90%). Their approximate 95% bootstrap CIs ([45.2%, 51.6%] and [86.7%, 90.6%]) fall within the product release tolerances (45%–55% and 85%–95%), supporting release readiness pending final holdout test confirmation.</li>
#         <li><strong>Good Generalization:</strong> The training values for MdAE (\$229.14), MAE (\$957.21), typical range mean width (\$917), and safety cushion mean width (\$2,019) all fall within the validation 95% bootstrap confidence intervals. This shows no sign of overfitting.</li>
#         <li><strong>Manageable Typical Range Mean Width for Budgeting:</strong> A typical range mean width of \$891 (95% CI: [\$851, \$929]) stays below the \$1,500 release gate, and the \$1,980 safety cushion mean width (95% CI: [\$1,904, \$2,057]) stays below the \$3,500 release gate.</li>
#         <li><strong>Typical Range Adds Value:</strong> The Winkler interval score for the q25–q75 typical range improves from \$3,707 for the naive population interval to \$3,376 for XGBoost. This corresponds to an 8.9% interval skill score. This shows the typical range improves on giving every user the same population range.</li>
#         <li><strong>MdAE vs. MAE:</strong> The large gap between MdAE (\$244.54) and MAE (\$954.70) reinforces that while typical errors are moderate, rare high-cost outliers continue to drive the mean error, further justifying a "plan around + safety cushion" approach over simple point estimates.</li>
#         <li><strong>CQR Not Needed at Validation Stage:</strong> Conformalized quantile regression is not triggered because validation coverage falls within product tolerances. Revisit CQR if holdout test coverage falls outside release targets or if the q25 conservative bias worsens.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Heteroscedasticity</h2>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Plot residuals vs. predicted values for the XGBoost quantile regression model's q50 (median) estimate on the validation set. Compare with the tuned XGBoost point-estimate model.
# </div>

# %%
# Load predictions 
xgb_tuned_pred = load_model("../models/xgb_tuned_predictions.joblib", verbose=False)
y_val_quantile_pred = load_model("../models/xgb_quantile_predictions.joblib", verbose=False)
y_val_pred_q50 = y_val_quantile_pred[:, 1]  # q50 is at index 1

# Plot heteroscedasticity of quantile vs. point-estimate model side-by-side
plot_residuals_vs_predicted(
    y_val, 
    {
        "XGBoost (Tuned Point-Estimate)": xgb_tuned_pred,
        "XGBoost Quantile (q50)": y_val_pred_q50
    }, 
    w_val,
    n_cols=2,
)


# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insight:</b> The quantile model's q50 residual spread and binned median trend closely match the tuned point-estimate XGBoost model. Multi-quantile training therefore shows no meaningful degradation in median performance while adding the prediction ranges used by the product.
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Stratified Error Analysis</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px; margin-bottom:12px;">
#     ℹ️ <b>Subgroup Performance: Typical Range and Safety Cushion</b> <br>
#     Stratified error analysis for quantile regression extends the point-estimate stratified analysis from a single error metric to a comprehensive audit of central accuracy, interval calibration, and prediction uncertainty. The goal is to confirm that the model's plan-around estimate (q50), typical range (q25-q75), and safety cushion (q90) remain reliable and useful across important user segments.
#     <ul style="margin-top:8px">
#         <li><b>Reuse stratification:</b> Keep the same reliability and fairness audit groups used for point-estimate models.</li>
#         <li><b>Quantile-specific predicted cost groups:</b> Replace the point-estimate <code>Predicted Costs</code> grouping with <code>Predicted Plan Around Costs</code> based on q50, and add <code>Predicted Safety Cushion Costs</code> based on q90 to audit the safety-cushion estimate directly.</li>
#         <li><b>Reliability groups:</b> Actual cost tier, predicted plan-around cost tier (q50), predicted safety-cushion cost tier (q90), physical health, insurance status, and chronic condition count.</li>
#         <li><b>Fairness audit groups:</b> Sex, age group, race/ethnicity, mental health, family income, education, region, and walking limitation.</li>
#         <li><b>Metrics by group:</b> Plan-around MdAE (q50), typical range coverage/mean width (q25-q75), and safety cushion coverage/mean width (q90 and q50-q90).</li>
#         <li><b>Context columns:</b> Include sample size and weighted median actual cost to distinguish unfair or unreliable model behavior from genuinely higher-cost, higher-variance population segments.</li>
#         <li><b>Subgroup review bands:</b> Overall coverage targets are release gates; subgroup review bands are diagnostic ranges, not pass/fail gates. For subgroups with sufficient sample size (n ≥ 30), q25–q75 coverage should generally stay within 40–60%, and q90 coverage should generally stay within 80–97%. Subgroups with n &lt; 30 are flagged as review-only because their coverage estimates are less stable.</li>
#         <li><b>Mean width review guideline:</b> Wider intervals are acceptable for genuinely higher-risk groups, but concerning for low-risk groups if they do not improve coverage or reflect clearly higher actual costs.</li>
#         <li><b>Diagnostic flags:</b> Add diagnostic quality-control flags to identify groups that may need manual review before deployment. These flags are not automatic failure criteria; they highlight groups where the plan-around estimate, typical range, or safety cushion may be unreliable or insufficiently useful.</li>
#         <li><b>Interpretation principle:</b> Coverage alone is not enough. A useful interval must be calibrated and narrow enough to support budgeting decisions; a wide interval is acceptable only when it reflects real uncertainty for a higher-risk user group.</li>
#     </ul>
#     <table style="width:100%; border-collapse: collapse; margin-top: 10px; font-size: 0.9em;">
#         <thead>
#             <tr style="background-color:#d0e7fa;">
#                 <th style="padding:8px; border:1px solid #b7d7ef; text-align:left;">Flag</th>
#                 <th style="padding:8px; border:1px solid #b7d7ef; text-align:left;">Review Condition</th>
#                 <th style="padding:8px; border:1px solid #b7d7ef; text-align:left;">Why It Matters</th>
#             </tr>
#         </thead>
#         <tbody>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>Small Sample</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">Subgroup sample size &lt; 30</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">Coverage and mean width metrics for this subgroup are less stable and should be treated as review-only subgroup metrics.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>Typical Range Undercoverage</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">q25–q75 coverage &lt; 40%</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">The typical range for this subgroup is too narrow and misses too many actual costs.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>Typical Range Overcoverage</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">q25–q75 coverage &gt; 60%</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">The typical range for this subgroup may be wider than needed for practical budgeting.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>Safety Cushion Undercoverage</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">q90 coverage &lt; 80%</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">The safety cushion for that subgroup underestimates actual costs, thus under-warning users.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>High Plan-Around Error</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">q50 MdAE &gt; 3× the overall MdAE</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">The plan-around estimate for that subgroup has an unusually high prediction error compared to the typical prediction error.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>Wide Low-Cost Typical Range</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">Low median actual cost and q25–q75 mean width &gt; overall mean</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">Low-cost users may receive a typical range that is too broad to be useful for budgeting.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d0e7fa;"><code>Wide Low-Cost Cushion</code></td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">Low median actual cost and q50–q90 mean width &gt; overall mean</td>
#                 <td style="padding:8px; border:1px solid #d0e7fa;">Low-cost users may be encouraged to over-budget without clear justification.</td>
#             </tr>
#         </tbody>
#     </table>
# </div>

# %%
# --- Stratification Setup ---
chronic_cols = MedicalFeatureDeriver.CHRONIC_CONDITION_FEATURES
age_bins = [18, 35, 50, 65, 120]
age_labels = ["18-34", "35-49", "50-64", "65+"]

# Note: Use the same bins as in the point-estimate stratified analysis, but merge the Top 5% cost bins (for n>30 subgroup sample size)
COST_BIN_LABELS = {
    0: "Zero Costs",
    1: "Low Spend (0-50%)",
    2: "Moderate (50-80%)",
    3: "High Spend (80-95%)",
    4: "Very High Spend (Top 5%)"
}
actual_cost_bin_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4}

# For predicted costs, also merge the Zero Costs bin (0) into Low Spend (1)
# Reason: To achieve n>30 subgroup sample size because model predictions are almost never zero
predicted_cost_bin_map = {0: 1, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4}

quantile_reliability_configs = [
    {"col": "ACTUAL_COSTS", "label": "Actual Costs", "category_map": COST_BIN_LABELS},
    {"col": "PREDICTED_MEDIAN_COSTS", "label": "Predicted Costs (q50)", "category_map": COST_BIN_LABELS},
    {"col": "PREDICTED_CUSHION_COSTS", "label": "Predicted Costs (q90)", "category_map": COST_BIN_LABELS},
    {"col": "RTHLTH31", "label": DISPLAY_LABELS["RTHLTH31"], "category_map": CATEGORY_LABELS_EDA["RTHLTH31"]},
    {"col": "INSCOV23", "label": DISPLAY_LABELS["INSCOV23"], "category_map": CATEGORY_LABELS_EDA["INSCOV23"]},
    {"col": "CHRONIC_COUNT_GRP", "label": DISPLAY_LABELS["CHRONIC_COUNT"], "category_map": None}
]

quantile_fairness_configs = [
    {"col": "SEX", "label": DISPLAY_LABELS["SEX"], "category_map": CATEGORY_LABELS_EDA["SEX"]},
    {"col": "AGE_GRP", "label": "Age Group", "category_map": None},
    {"col": "RACETHX", "label": DISPLAY_LABELS["RACETHX"], "category_map": CATEGORY_LABELS_EDA["RACETHX"]},
    {"col": "MNHLTH31", "label": DISPLAY_LABELS["MNHLTH31"], "category_map": CATEGORY_LABELS_EDA["MNHLTH31"]},
    {"col": "POVCAT23", "label": DISPLAY_LABELS["POVCAT23"], "category_map": CATEGORY_LABELS_EDA["POVCAT23"]},
    {"col": "HIDEG", "label": DISPLAY_LABELS["HIDEG"], "category_map": CATEGORY_LABELS_EDA["HIDEG"]},
    {"col": "REGION23", "label": DISPLAY_LABELS["REGION23"], "category_map": CATEGORY_LABELS_EDA["REGION23"]},
    {"col": "WLKLIM31", "label": DISPLAY_LABELS["WLKLIM31"], "category_map": CATEGORY_LABELS_EDA["WLKLIM31"]},
]

quantile_stratified_configs = quantile_reliability_configs + quantile_fairness_configs


def add_quantile_stratification_columns(analysis_df, y_true, y_pred_q50, y_pred_q90):
    """
    Add reliability and fairness audit columns to an analysis DataFrame.
    """
    analysis_df = analysis_df.copy()
    analysis_df["CHRONIC_COUNT"] = analysis_df[chronic_cols].sum(axis=1).astype(int)
    analysis_df["CHRONIC_COUNT_GRP"] = analysis_df["CHRONIC_COUNT"].apply(
        lambda x: f"{x} Condition" if x == 1 else (f"{x} Conditions" if x < 4 else "4+ Conditions")
    )
    analysis_df["AGE_GRP"] = pd.cut(analysis_df["AGE23X"], bins=age_bins, labels=age_labels, right=False)
    analysis_df["ACTUAL_COSTS"] = create_stratification_bins(y_true).map(actual_cost_bin_map)
    analysis_df["PREDICTED_MEDIAN_COSTS"] = create_stratification_bins(y_pred_q50).map(predicted_cost_bin_map)
    analysis_df["PREDICTED_CUSHION_COSTS"] = create_stratification_bins(y_pred_q90).map(predicted_cost_bin_map)
    return analysis_df


def create_quantile_subgroup_df(analysis_df, y_true, weights, y_pred_quantiles, configs):
    """
    Build subgroup metrics and diagnostic flags for a quantile model audit.
    """
    y_pred_q25, y_pred_q50, y_pred_q75, y_pred_q90 = y_pred_quantiles
    stratified_results = []

    for config in configs:
        col = config["col"]
        label = config["label"]
        category_map = config["category_map"]
        col_bins = analysis_df[col]

        for group in sorted(col_bins.dropna().unique()):
            mask = (col_bins == group)
            y_group = y_true[mask]
            w_group = weights[mask]
            q25_group = y_pred_q25[mask]
            q50_group = y_pred_q50[mask]
            q75_group = y_pred_q75[mask]
            q90_group = y_pred_q90[mask]

            stratified_results.append({
                "Column": label,
                "Group": category_map.get(int(group), group) if category_map else group,
                "Sample Size": mask.sum(),
                "Median Actual Cost": weighted_quantile(y_group, w_group, 0.5),
                "Predicted Typical Low (q25)": np.average(q25_group, weights=w_group),
                "Predicted Plan Around (q50)": np.average(q50_group, weights=w_group),
                "Predicted Typical High (q75)": np.average(q75_group, weights=w_group),
                "Predicted Safety Cushion (q90)": np.average(q90_group, weights=w_group),
                "Plan Around MdAE (q50)": median_absolute_error(y_group, q50_group, sample_weight=w_group),
                "Typical Range Coverage (q25–q75)": np.average((y_group >= q25_group) & (y_group <= q75_group), weights=w_group),
                "Typical Range Mean Width (q25–q75)": np.average(q75_group - q25_group, weights=w_group),
                "Safety Cushion Coverage (q90)": np.average(y_group <= q90_group, weights=w_group),
                "Safety Cushion Mean Width (q50–q90)": np.average(q90_group - q50_group, weights=w_group),
            })

    subgroup_df = pd.DataFrame(stratified_results)
    overall_q50_mdae = median_absolute_error(y_true, y_pred_q50, sample_weight=weights)
    overall_median_actual_cost = weighted_quantile(y_true, weights, 0.5)
    overall_range_width = np.average(y_pred_q75 - y_pred_q25, weights=weights)
    overall_cushion_width = np.average(y_pred_q90 - y_pred_q50, weights=weights)

    def get_quantile_reliability_flags(subgroup):
        flags = []

        if subgroup["Sample Size"] < 30:
            flags.append("Small Sample")

        if subgroup["Typical Range Coverage (q25–q75)"] < 0.40:
            flags.append("Typical-Range Undercoverage")
        elif subgroup["Typical Range Coverage (q25–q75)"] > 0.60:
            flags.append("Typical-Range Overcoverage")

        if subgroup["Safety Cushion Coverage (q90)"] < 0.80:
            flags.append("Safety-Cushion Undercoverage")
        elif subgroup["Safety Cushion Coverage (q90)"] > 0.97:
            flags.append("Safety-Cushion Overcoverage")

        if subgroup["Plan Around MdAE (q50)"] > 3 * overall_q50_mdae:
            flags.append("High Plan-Around Error")

        is_low_cost_group = subgroup["Median Actual Cost"] <= overall_median_actual_cost
        if is_low_cost_group and subgroup["Typical Range Mean Width (q25–q75)"] > overall_range_width:
            flags.append("Wide Low-Cost Typical-Range")
        if is_low_cost_group and subgroup["Safety Cushion Mean Width (q50–q90)"] > overall_cushion_width:
            flags.append("Wide Low-Cost Safety-Cushion")

        return ", ".join(flags) if flags else "None"

    subgroup_df["Reliability Flags"] = subgroup_df.apply(get_quantile_reliability_flags, axis=1)
    return subgroup_df


# --- Prepare Validation Audit ---
print("Loading analysis-ready validation features...")
df_val_analysis, y_val_audit, w_val_audit = load_preprocessor_input_split(
    VAL_PREPROCESSOR_INPUT_DATA_PATH,
    audit_columns=["RACETHX"],
    raw_data_path=RAW_DATA_PATH,
)

print("Loading XGBoost quantile predictions...")
y_val_quantile_pred = load_model("../models/xgb_quantile_predictions.joblib", verbose=False)
y_val_pred_q25_audit, y_val_pred_q50_audit, y_val_pred_q75_audit, y_val_pred_q90_audit = [
    pd.Series(values, index=y_val_audit.index)
    for values in y_val_quantile_pred.T
]
print(f"  Loaded predictions for {y_val_quantile_pred.shape[1]} quantiles on {len(y_val_quantile_pred)} validation set samples")

df_val_analysis = add_quantile_stratification_columns(
    df_val_analysis,
    y_val_audit,
    y_val_pred_q50_audit,
    y_val_pred_q90_audit,
)
quantile_subgroup_df = create_quantile_subgroup_df(
    df_val_analysis,
    y_val_audit,
    w_val_audit,
    (y_val_pred_q25_audit, y_val_pred_q50_audit, y_val_pred_q75_audit, y_val_pred_q90_audit),
    quantile_stratified_configs,
)

display_columns = [
    "Column",
    "Group",
    "Sample Size",
    "Median Actual Cost",
    "Plan Around MdAE (q50)",
    "Typical Range Coverage (q25–q75)",
    "Typical Range Mean Width (q25–q75)",
    "Safety Cushion Coverage (q90)",
    "Safety Cushion Mean Width (q50–q90)",
    "Reliability Flags",
]

display(
    quantile_subgroup_df[display_columns]
    .style
    .hide()
    .pipe(add_table_caption, "XGBoost Quantile Regression: Stratified Error Analysis (Validation)")
    .format("{:,}", subset=["Sample Size"])
    .format("${:,.2f}", subset=["Median Actual Cost", "Plan Around MdAE (q50)", "Typical Range Mean Width (q25–q75)", "Safety Cushion Mean Width (q50–q90)"])
    .format("{:.1%}", subset=["Typical Range Coverage (q25–q75)", "Safety Cushion Coverage (q90)"])
    .apply(lambda row: ["background-color: #fff3cd" if row["Reliability Flags"] != "None" else "" for _ in row], axis=1)
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>XGBoost Quantile Regression: Subgroup Reliability and Fairness</strong> <br>
#     📌 Visualize plan-around median absolute error, coverage, and mean interval width side-by-side for each stratification column. Together, these metrics describe central-estimate accuracy, coverage, and how broad the budgeting ranges are for each subgroup.
# </div>

# %%
def plot_quantile_subgroup_performance(
    df, column_labels, title, save_to_file=None, include_plan_around=False,
    data_split="validation", presentation_layout=False
):
    """
    Visualizes quantile regression performance across subgroups.

    Each subplot row is one stratification column. Coverage and mean width panels
    show the typical range and safety cushion. An optional first panel shows
    plan-around median absolute error (q50), with a shared scale except for
    actual cost tiers, which use a wider scale. All metrics use survey weights.

    Args:
        df (pd.DataFrame): Stratified error analysis dataframe of quantile regression.
        column_labels (list): Ordered list of column labels to include.
        title (str): Main figure title.
        save_to_file (str, optional): Full path and filename to save the plot.
        include_plan_around (bool): Add a column for plan-around median absolute error.
        data_split (str): Data split named in the plot note.
        presentation_layout (bool): Use slide spacing and show column headings once.
    """
    plot_data = df[df["Column"].isin(column_labels)].copy()
    n_rows = len(column_labels)
    row_heights = [0.8 + 0.6 * (plot_data["Column"] == label).sum() for label in column_labels]
    row_height_scale = 0.78 if presentation_layout else 1.0
    legend_gap_inches = 0.05 if presentation_layout else 0.15
    max_width = plot_data[["Typical Range Mean Width (q25–q75)", "Safety Cushion Mean Width (q50–q90)"]].max().max()
    width_axis_max = np.ceil(max_width / 500) * 500

    if include_plan_around:
        comparable_errors = plot_data.loc[plot_data["Column"] != "Actual Costs", "Plan Around MdAE (q50)"]
        max_error = comparable_errors.max() if not comparable_errors.empty else plot_data["Plan Around MdAE (q50)"].max()
        error_axis_max = max(100, np.ceil(max_error * 1.2 / 100) * 100)

    fig, axes = plt.subplots(
        n_rows,
        3 if include_plan_around else 2,
        figsize=(20 if include_plan_around else 16, row_height_scale * sum(row_heights) + 0.15 * (n_rows - 1) + legend_gap_inches),
        squeeze=False,  # Guarantees axes is always a 2D array
        gridspec_kw={
            "width_ratios": [0.85, 1.0, 1.15] if include_plan_around else [1.0, 1.15],
            "height_ratios": row_heights,
        }
    )

    bar_height = 0.36
    colors = {
        "Range": TYPICAL_RANGE_COLOR,
        "Cushion": SAFETY_CUSHION_COLOR,
    }
    percent_fmt = plt.FuncFormatter(lambda x, _: f"{x:.0%}")
    currency_fmt = plt.FuncFormatter(lambda x, _: f"${x:,.0f}")

    for row_idx, column_label in enumerate(column_labels):
        col_data = plot_data[plot_data["Column"] == column_label].copy()
        y_pos = np.arange(len(col_data))

        coverage_ax = axes[row_idx, -2]
        width_ax = axes[row_idx, -1]
        label_ax = axes[row_idx, 0]

        if include_plan_around:
            error_ax = axes[row_idx, 0]
            error_values = col_data["Plan Around MdAE (q50)"]
            error_bars = error_ax.barh(
                y_pos,
                error_values,
                height=bar_height,
                color="#64748B",
                label="Plan Around",
            )
            error_ax.bar_label(
                error_bars,
                labels=[f"${v:,.0f}" for v in error_values],
                padding=3,
                fontsize=11,
            )
            if column_label == "Actual Costs":
                error_ax.set_xlim(0, max(100, np.ceil(error_values.max() * 1.2 / 100) * 100))
                error_ax.text(
                    0.98, 0.98, "Wider scale", transform=error_ax.transAxes,
                    ha="right", va="top", fontsize=11, color="#555555",
                )
            else:
                error_ax.set_xlim(0, error_axis_max)
            error_ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
            error_ax.xaxis.set_major_formatter(currency_fmt)
            error_ax.set_title("MdAE", fontsize=15, fontweight="bold")

        # Coverage
        coverage_ax.axvspan(0.40, 0.60, color=TYPICAL_RANGE_COLOR, alpha=0.12, zorder=0)
        coverage_ax.axvspan(0.80, 0.97, color=SAFETY_CUSHION_COLOR, alpha=0.10, zorder=0)
        coverage_ax.axvline(0.50, color=TYPICAL_RANGE_COLOR, linestyle="--", linewidth=1, alpha=0.8)
        coverage_ax.axvline(0.90, color=SAFETY_CUSHION_COLOR, linestyle="--", linewidth=1, alpha=0.8)

        coverage_bars_range = coverage_ax.barh(
            y_pos - bar_height / 2,
            col_data["Typical Range Coverage (q25–q75)"],
            height=bar_height,
            color=colors["Range"],
            label="Typical Range"
        )
        coverage_bars_cushion = coverage_ax.barh(
            y_pos + bar_height / 2,
            col_data["Safety Cushion Coverage (q90)"],
            height=bar_height,
            color=colors["Cushion"],
            label="Safety Cushion"
        )

        coverage_ax.bar_label(
            coverage_bars_range,
            labels=[f"{v:.1%}" for v in col_data["Typical Range Coverage (q25–q75)"]],
            padding=3,
            fontsize=11
        )
        coverage_ax.bar_label(
            coverage_bars_cushion,
            labels=[f"{v:.1%}" for v in col_data["Safety Cushion Coverage (q90)"]],
            padding=3,
            fontsize=11
        )
        coverage_ax.set_xlim(0, 1.01)  # x-axis up to 101% to prevent clipping
        coverage_ax.xaxis.set_major_formatter(percent_fmt)
        coverage_ax.set_title("Coverage", fontsize=15, fontweight="bold")

        # Mean width (right panel)
        width_bars_range = width_ax.barh(
            y_pos - bar_height / 2,
            col_data["Typical Range Mean Width (q25–q75)"],
            height=bar_height,
            color=colors["Range"],
            label="Typical Range"
        )
        width_bars_cushion = width_ax.barh(
            y_pos + bar_height / 2,
            col_data["Safety Cushion Mean Width (q50–q90)"],
            height=bar_height,
            color=colors["Cushion"],
            label="Safety Cushion"
        )

        width_ax.bar_label(
            width_bars_range,
            labels=[f"${v:,.0f}" for v in col_data["Typical Range Mean Width (q25–q75)"]],
            padding=3,
            fontsize=11
        )
        width_ax.bar_label(
            width_bars_cushion,
            labels=[f"${v:,.0f}" for v in col_data["Safety Cushion Mean Width (q50–q90)"]],
            padding=3,
            fontsize=11
        )
        width_ax.xaxis.set_major_formatter(currency_fmt)
        width_ax.set_xlim(0, width_axis_max)
        width_ax.set_title("Mean Width", fontsize=15, fontweight="bold")

        # Shared row formatting
        yticklabels = [
            f"{str(g).split(' (')[0]}\nn={n:,} | ${med:,.0f}"
            for g, n, med in zip(col_data["Group"], col_data["Sample Size"], col_data["Median Actual Cost"])
        ]
        label_ax.set_ylabel(column_label, fontsize=15, fontweight="bold", labelpad=12)

        for ax in axes[row_idx]:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(yticklabels if ax is label_ax else [], fontsize=12)
            ax.tick_params(axis="x", labelsize=11)
            if presentation_layout and row_idx > 0:
                ax.set_title("")
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.20)
            sns.despine(ax=ax, left=True)

        if include_plan_around:
            error_ax.set_ylim(coverage_ax.get_ylim())

    handles, labels = axes[0, -2].get_legend_handles_labels()
    if include_plan_around:
        error_handles, error_labels = axes[0, 0].get_legend_handles_labels()
        handles, labels = error_handles + handles, error_labels + labels
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1), ncol=len(labels), frameon=True, fontsize=13)
    # Keep title-to-legend spacing fixed as the number of subplot rows changes.
    title_y = 1 + 30 / (72 * fig.get_figheight())
    fig.suptitle(title, fontsize=22, fontweight="bold", y=title_y)
    
    # Reserve enough space for the note on shorter figures.
    footnote_space = max(0.03, (0.45 if presentation_layout else 0.6) / fig.get_figheight())
    plt.tight_layout(rect=[0, footnote_space, 1, 1 - legend_gap_inches / fig.get_figheight()], h_pad=2.0 if presentation_layout else 3.0, w_pad=1.4)

    # Add footnote
    # Compute final layout, then align footnote with the first subplot's leftmost label
    fig.canvas.draw()
    if include_plan_around:
        # Reserve space for group labels and move dimension labels partway inward.
        label_space = 0.25 / fig.get_figwidth()
        for ax in axes[:, 0]:
            label_anchor = ax.yaxis.label.get_transform().transform(ax.yaxis.label.get_position())
            label_anchor = fig.transFigure.inverted().transform(label_anchor)
            label_anchor[0] += 0.15 / fig.get_figwidth()
            position = ax.get_position()
            ax.set_position([position.x0 + label_space, position.y0, position.width - label_space, position.height])
            ax.yaxis.set_label_coords(*label_anchor, transform=fig.transFigure)
        fig.canvas.draw()
    footnote_x = axes[0, 0].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x0

    # Add footnote at the bottom, aligned with the leftmost label/title
    fig.text(
        footnote_x, 
        0.01, 
        f"Note: Survey-weighted {data_split} metrics. "
        "Coverage measures the share of actual costs within q25–q75 (typical range) or at or below q90 (safety cushion). "
        "Mean width measures the distance from q25 to q75 (typical range) or q50 to q90 (safety cushion).\n"
        "n is the group sample size. Dollar amounts in group labels represent that group’s actual median out-of-pocket cost. "
        "Shading marks subgroup review bands. Dashed lines mark 50% and 90% targets.",
        fontsize=11,
        style="italic", 
        color="#555555",
        ha="left"
    )

    if save_to_file:
        plt.savefig(save_to_file, bbox_inches="tight", dpi=200)

    plt.show()


quantile_reliability_labels = [c["label"] for c in quantile_reliability_configs]
plot_quantile_subgroup_performance(
    quantile_subgroup_df,
    quantile_reliability_labels,
    "XGBoost Quantile Regression: Subgroup Reliability (Validation)",
    include_plan_around=True,
)

quantile_fairness_labels = [c["label"] for c in quantile_fairness_configs]
plot_quantile_subgroup_performance(
    quantile_subgroup_df,
    quantile_fairness_labels,
    "XGBoost Quantile Regression: Subgroup Fairness (Validation)",
    include_plan_around=True,
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Actual Cost Tiers:</strong> Actual high spenders have typical range coverage of only 10.9% and cushion coverage of 48.7%; for the top 5% (median \$10,086) both drop to 0.0%, confirming the model severely underpredicts extreme costs. Conversely, the zero-cost group (n=307) shows only 24.9% typical range coverage but 100.0% cushion coverage. This is expected as individuals with \$0 actual costs rarely fall inside a range centered above zero. Low spenders show overcoverage at 70.0%, indicating that predicted ranges are wider than necessary for this group.</li>
#         <li><strong>Predicted Cost Tiers:</strong> When stratified by predicted plan-around (q50) or predicted cushion (q90), all groups are well-calibrated, remaining within subgroup review bands (typical range: 41.4%–58.2%; safety cushion: 86.5%–91.4%). This confirms that the model's own confidence segmentation is well-calibrated regardless of predicted spend level.</li>
#         <li><strong>Insurance:</strong> Private (49.0% / 90.8%) and public (51.2% / 89.2%) insurance groups are well-calibrated. However, the uninsured group has a typical range coverage of only 34.9% (below the lower 40% review-band boundary), indicating that predicted ranges are too narrow for the uninsured. This is likely because uninsured costs are more volatile and harder to predict from available features.</li>
#         <li><strong>Sex, Age, Race:</strong> Coverages are well within subgroup review bands (Typical: 44.7%–56.9%; Safety Cushion: 85.0%–95.2%). No demographic group is flagged for systematic calibration bias against protected subgroups.</li>
#         <li><strong>Mean Width:</strong> Mean prediction interval widths increase with group risk: older cohorts (65+: \$1,408 typical range mean width), individuals with walking limitations (\$1,614), and groups with poorer health status receive wider intervals, aligning with their higher median costs and cost variance.</li>
#         <li><strong>Education:</strong> Doctorate degree holders fall below the lower 80% safety-cushion review-band boundary (78.1%, n=53). This group may contain higher cost variance not fully captured by available features.</li>
#         <li><strong>Mental Health:</strong> Individuals with 'Poor' perceived mental health (n=29) show typical range undercoverage (37.8%) and cushion undercoverage (71.7%). However, with n < 30, this group triggers the Small Sample flag and its metrics should be treated as review-only subgroup metrics rather than definitive evidence of miscalibration.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>XGBoost Quantile Regression: Predicted Costs by Subgroup</strong> <br>
#     📌 Visualize predicted out-of-pocket costs by subgroup. Unlike the coverage/mean width audit above, this diagnostic shows where the model places each subgroup on the dollar costs scale: plan-around estimate (q50), typical range (q25-q75), and safety cushion (q90). Use this to inspect risk separation and whether uncertainty grows in clinically plausible places.
# </div>

# %%
def _format_cost_label(value):
    # Escape $ so Matplotlib does not treat it as mathtext delimiters.
    return f"\\${value:,.0f}"


def _estimate_figure_x_right(plot_data, column_labels):
    """Provisional shared x-limit for cramped-label logic before final bbox trim."""
    col_max_q90 = plot_data.loc[plot_data["Column"].isin(column_labels), "Predicted Safety Cushion (q90)"].max()
    label_pad = max(col_max_q90 * 0.10, 400)
    x_right = np.ceil((col_max_q90 + label_pad) / 500) * 500
    if x_right < 1000:
        x_right = max(np.ceil((col_max_q90 + label_pad) / 100) * 100, 500)
    return x_right


def _panel_content_right(ax, renderer):
    """Rightmost data-coordinate extent of rendered artists in one subplot."""
    content_right = 0.0
    for artist in ax.get_children():
        try:
            bbox = artist.get_window_extent(renderer)
        except (ValueError, TypeError):
            continue
        bbox_data = bbox.transformed(ax.transData.inverted())
        if np.isfinite(bbox_data.x1):
            content_right = max(content_right, bbox_data.x1)
    return content_right


def _round_x_right(content_right, pad_frac=0.04, min_pad=200):
    if content_right <= 0:
        return None
    pad = max(content_right * pad_frac, min_pad)
    x_right = np.ceil((content_right + pad) / 500) * 500
    if x_right < 1000:
        x_right = max(np.ceil((content_right + pad) / 100) * 100, 500)
    return x_right


def _finalize_figure_xlim(axes, fig, pad_frac=0.02, min_pad=200):
    """Apply one shared xlim to every subplot so x-axes are directly comparable."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    max_content_right = max(_panel_content_right(ax, renderer) for ax in axes)
    x_right = _round_x_right(max_content_right, pad_frac=pad_frac, min_pad=min_pad)
    if x_right is None:
        return
    for ax in axes:
        ax.set_xlim(0, x_right)


def _annotate_quantile_timeline(ax, y, q25, q50, q75, q90, x_right):
    """
    Annotate a single quantile timeline. Uses split labels when there is room;
    falls back to one compact right-aligned summary when labels would overlap.
    """
    range_mid = (q25 + q75) / 2
    plan_label = _format_cost_label(q50)
    range_label = f"{_format_cost_label(q25)}-{_format_cost_label(q75)}"
    cushion_label = _format_cost_label(q90)
    span = max(q90 - q25, 1.0)
    min_sep = x_right * 0.07
    cramped = (
        span < min_sep * 2.5
        or (q75 + min_sep > q90)
        or (q50 + min_sep > range_mid and q50 - min_sep < range_mid)
    )

    if cramped:
        summary_x = q90 + max(x_right * 0.015, 75)
        ax.text(
            summary_x,
            y,
            f"{plan_label} | {range_label} | {cushion_label}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#333333",
            clip_on=True,
        )
        return

    ax.annotate(
        plan_label,
        (q50, y),
        xytext=(0, -11),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#222222",
        clip_on=True,
    )
    ax.annotate(
        range_label,
        (range_mid, y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=TYPICAL_RANGE_COLOR,
        clip_on=True,
    )
    ax.annotate(
        cushion_label,
        (q90, y),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color=SAFETY_CUSHION_COLOR,
        clip_on=True,
    )


def plot_quantile_subgroup_predictions(df, column_labels, title, save_to_file=None):
    """
    Visualizes quantile regression predicted costs across subgroups.

    Each subgroup is a single horizontal timeline (left to right):
    teal q25–q75 (typical range), purple q75–q90 (upper tail to cushion),
    a black marker at q50 (plan around), and a diamond at q90 (safety cushion).

    Annotations mirror the app copy: plan-around below the line, typical range
    endpoints above the teal segment, and q90 at the cushion marker. Cramped rows use
    one compact right-aligned summary to avoid overlap.

    Args:
        df (pd.DataFrame): Stratified error analysis dataframe of quantile regression.
        column_labels (list): Ordered list of column labels to include.
        title (str): Main figure title.
        save_to_file (str, optional): Full path and filename to save the plot.
    """
    from matplotlib.lines import Line2D

    plot_data = df[df["Column"].isin(column_labels)].copy()
    n_rows = len(column_labels)

    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(16, 3.0 * n_rows),
        squeeze=False,
    )

    currency_fmt = plt.FuncFormatter(lambda x, _: f"${x:,.0f}")
    cap_half_height = 0.14
    plan_color = "#222222"
    figure_x_right = _estimate_figure_x_right(plot_data, column_labels)
    panel_axes = [axes[row_idx, 0] for row_idx in range(n_rows)]

    for row_idx, column_label in enumerate(column_labels):
        ax = axes[row_idx, 0]
        col_data = plot_data[plot_data["Column"] == column_label].copy()
        y_pos = np.arange(len(col_data))
        ax.set_xlim(0, figure_x_right)

        for tick_idx, (_, row) in enumerate(col_data.iterrows()):
            y = y_pos[tick_idx]
            q25 = row["Predicted Typical Low (q25)"]
            q50 = row["Predicted Plan Around (q50)"]
            q75 = row["Predicted Typical High (q75)"]
            q90 = row["Predicted Safety Cushion (q90)"]

            ax.plot(
                [q25, q75],
                [y, y],
                color=TYPICAL_RANGE_COLOR,
                linewidth=9,
                alpha=0.9,
                solid_capstyle="round",
                zorder=2,
            )
            if q90 > q75:
                ax.plot(
                    [q75, q90],
                    [y, y],
                    color=SAFETY_CUSHION_COLOR,
                    linewidth=5,
                    alpha=0.9,
                    solid_capstyle="round",
                    zorder=2,
                )
            for cap_x in (q25, q75):
                ax.vlines(
                    cap_x,
                    y - cap_half_height,
                    y + cap_half_height,
                    color=TYPICAL_RANGE_COLOR,
                    linewidth=1.5,
                    alpha=0.85,
                    zorder=3,
                )
            ax.scatter(
                [q50],
                [y],
                color=plan_color,
                s=42,
                zorder=4,
                edgecolors="white",
                linewidths=0.6,
            )
            ax.scatter(
                [q90],
                [y],
                color=SAFETY_CUSHION_COLOR,
                marker="D",
                s=46,
                zorder=4,
                edgecolors="white",
                linewidths=0.6,
            )
            _annotate_quantile_timeline(ax, y, q25, q50, q75, q90, figure_x_right)

        yticklabels = [
            f"{str(g).split(' (')[0]}\nn={n:,} | ${med:,.0f}"
            for g, n, med in zip(col_data["Group"], col_data["Sample Size"], col_data["Median Actual Cost"])
        ]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(yticklabels, fontsize=9)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(currency_fmt)
        ax.set_title(column_label, loc="left", fontsize=12, fontweight="bold", pad=8)
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.20)
        sns.despine(ax=ax, left=True)

    legend_elements = [
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor=plan_color,
            markeredgecolor=plan_color,
            markersize=8,
            label="Plan Around (q50)",
        ),
        Line2D([0], [0], color=TYPICAL_RANGE_COLOR, linewidth=8, label="Typical Range (q25–q75)"),
        Line2D(
            [0], [0],
            marker="D",
            color="w",
            markerfacecolor=SAFETY_CUSHION_COLOR,
            markeredgecolor=SAFETY_CUSHION_COLOR,
            markersize=8,
            label="Safety Cushion (q90)",
        ),
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        ncol=3,
        frameon=True,
    )
    fig.suptitle(title, fontsize=18, fontweight="bold", y=1.015)
    plt.tight_layout(rect=[0, 0.02, 1, 1], h_pad=2.0)

    _finalize_figure_xlim(panel_axes, fig)

    fig.canvas.draw()
    footnote_x = axes[0, 0].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x0
    fig.text(
        footnote_x,
        0.01,
        "Note: Dollar values in subgroup labels (e.g., $269) represent the actual median out-of-pocket costs of that subgroup.",
        fontsize=9,
        style="italic",
        color="#555555",
        ha="left",
    )

    if save_to_file:
        plt.savefig(save_to_file, bbox_inches="tight", dpi=200)

    plt.show()


plot_quantile_subgroup_predictions(
    quantile_subgroup_df,
    quantile_reliability_labels,
    "XGBoost Quantile Regression: Predicted Cost by Reliability Subgroup (Validation)"
)

plot_quantile_subgroup_predictions(
    quantile_subgroup_df,
    quantile_fairness_labels,
    "XGBoost Quantile Regression: Predicted Cost by Fairness Subgroup (Validation)"
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Plan-Around Estimate:</strong> Plan-around estimates (q50) increase for higher-risk groups: age 18-34 (\$131 q50) → 65+ (\$560), 0 chronic conditions (\$128) → 4+ (\$724), Excellent physical health (\$253) → Poor (\$587). This shows that the model separates these risk levels.</li>
#         <li><strong>Typical Range:</strong> Mean typical prediction range widths increase substantially for high-risk vs. low-risk groups. Walking limitation: No (mean width \$802) vs. Yes (\$1,608). Physical health: Excellent (\$676) vs. Poor (\$1,357). This shows the model widens its prediction intervals for groups with high cost variance.</li>
#         <li><strong>Safety Cushion:</strong> For most demographic groups (sex, age, race), the safety cushion (q90) provides a buffer of roughly \$1,400–\$3,000 above the plan-around estimate.</li>
#         <li><strong>Chronic Conditions:</strong> Each additional condition raises both the plan-around and the safety cushion. From 0 conditions (q50=\$128, q90=\$1,530) through 4+ conditions (q50=\$724, q90=\$4,090), the plan-around scales ~5.7× while the safety cushion scales ~2.7×, reflecting higher expected costs and greater cost uncertainty.</li>
#         <li><strong>Underestimating High Costs:</strong> Even for the highest predicted cost tier, the safety cushion tops out around \$6,250, whereas the actual Very High Spend group has a median of \$10,086. The model's predicted range compresses for extreme actual spenders: high-spend and very-high-spend actual cost groups receive near-identical predictions (q50 \$570 vs. \$674), confirming that the model cannot distinguish high from extreme costs.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <b>Final Candidate Decision</b>
#     <ul style="margin-top:8px">
#         <li><b>Selected final candidate:</b> XGBoost quantile regression with q25, q50, q75, and q90 outputs.</li>
#         <li><b>Rationale:</b> The q50 plan-around estimate meets the accuracy target; q25–q75 and q90 coverage pass validation gates; intervals are narrow enough for budgeting; subgroup diagnostics show no broad demographic calibration failure; and Winkler interval score beats the naive population interval baseline.</li>
#         <li><b>Known risks:</b> q25 is slightly conservative, the uninsured group shows typical-range undercoverage, and very high actual spenders remain difficult to distinguish from high spenders.</li>
#         <li><b>CQR decision:</b> Do not add conformalized quantile regression at this stage. Revisit if the unseen test set misses coverage targets or shows stronger endpoint bias.</li>
#         <li><b>Next step:</b> Lock this model choice and evaluate once on the unseen test set.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Final Model Evaluation</h1>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <b>Holdout Test Set Evaluation</b> <br>
#     The model choice, calibration decision, and release gates are now locked. This section evaluates the selected XGBoost quantile regression model once on the untouched test set. These results estimate performance in terms of generalization to unseen data and should not be used to tune the model further.
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Predictions</h2>
# </div> 
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Generate q25, q50, q75, and q90 predictions for the test set using the selected XGBoost quantile model.
# </div>

# %%
xgb_quantile_final_model = load_model("../models/xgb_quantile_model.joblib")

y_test_quantile_pred_raw = xgb_quantile_final_model.predict(X_test_preprocessed)
y_test_quantile_pred = postprocess_quantile_predictions(y_test_quantile_pred_raw)

y_test_pred_q25, y_test_pred_q50, y_test_pred_q75, y_test_pred_q90 = y_test_quantile_pred.T

print(f"Generated quantile predictions for {len(y_test_quantile_pred):,} test samples.")

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Postprocessing Impact</h2>
# </div> 
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Check how much postprocessing of the quantile predictions (non-negative clipping and monotonic quantile enforcement) change the final test predictions.
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Assess impact of non-negative clipping.
# </div>

# %%
def summarize_negative_prediction_clipping(y_pred_raw, sample_weight=None, label="Test"):
    """Measure how often non-negative clipping changes raw quantile predictions."""
    y_pred_raw = np.asarray(y_pred_raw, dtype=float)
    clipped_amount = np.maximum(-y_pred_raw, 0)
    clipped = clipped_amount > 1e-9

    if sample_weight is None:
        sample_weight = np.ones(y_pred_raw.shape[0])
    sample_weight = np.asarray(sample_weight)

    rows = []
    row_clipped = clipped.any(axis=1)
    row_max_clip = clipped_amount.max(axis=1)
    row_affected_clip = row_max_clip[row_clipped]
    row_affected_weights = sample_weight[row_clipped]

    rows.append({
        "Split": label,
        "Output": "Any quantile",
        "Rows": y_pred_raw.shape[0],
        "Rows Clipped": row_clipped.sum(),
        "Weighted Share Clipped": np.average(row_clipped, weights=sample_weight),
        "Mean Clip Amount": np.average(row_affected_clip, weights=row_affected_weights) if row_clipped.any() else 0.0,
        "Median Clip Amount": weighted_quantile(row_affected_clip, row_affected_weights, 0.50) if row_clipped.any() else 0.0,
        "Max Clip Amount": row_max_clip.max(),
    })

    for idx, output in enumerate(["q25", "q50", "q75", "q90"]):
        output_clipped = clipped[:, idx]
        output_clip_amount = clipped_amount[:, idx]
        affected_clip_amount = output_clip_amount[output_clipped]
        affected_weights = sample_weight[output_clipped]

        rows.append({
            "Split": label,
            "Output": output,
            "Rows": y_pred_raw.shape[0],
            "Rows Clipped": output_clipped.sum(),
            "Weighted Share Clipped": np.average(output_clipped, weights=sample_weight),
            "Mean Clip Amount": np.average(affected_clip_amount, weights=affected_weights) if output_clipped.any() else 0.0,
            "Median Clip Amount": weighted_quantile(affected_clip_amount, affected_weights, 0.50) if output_clipped.any() else 0.0,
            "Max Clip Amount": output_clip_amount.max(),
        })

    return pd.DataFrame(rows)


negative_clipping_impact = summarize_negative_prediction_clipping(
    y_test_quantile_pred_raw,
    sample_weight=w_test,
    label="Test",
)

display(
    negative_clipping_impact.style
    .pipe(add_table_caption, "Impact of Non-Negative Clipping")
    .format({
        "Weighted Share Clipped": "{:.2%}",
        "Mean Clip Amount": "${:,.2f}",
        "Median Clip Amount": "${:,.2f}",
        "Max Clip Amount": "${:,.2f}",
    })
    .hide()
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insight:</b> Non-negative clipping affects 5.7% of the weighted test population (89 of 1,477 test rows). The clipped amounts are tiny (max \$0.41). For q50, clipping affects 1.1% of the population (18 rows), with max adjustment \$0.37. This confirms clipping is negligible for user-facing dollar predictions.
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Assess impact of monotonic quantile enforcement.
# </div>

# %%
# Monotonic quantile enforcement can affect later quantiles when a lower quantile has a higher predicted value.
# Verify that q50 changes are rare and small enough for SHAP to explain the postprocessed q50.
def summarize_monotonic_quantile_adjustment(y_pred_raw, sample_weight=None, label="Test"):
    """
    Measure how often monotonic quantile enforcement changes each quantile.

    For example, q50 is affected when raw q25 exceeds raw q50 after non-negative clipping.
    In that case, postprocessed q50 becomes raw q25 rather than raw q50.
    """
    y_pred_nonnegative = np.maximum(np.asarray(y_pred_raw, dtype=float), 0)
    y_pred_postprocessed = postprocess_quantile_predictions(y_pred_raw)
    monotonic_adjustment = y_pred_postprocessed - y_pred_nonnegative

    if sample_weight is None:
        sample_weight = np.ones(len(y_pred_nonnegative))
    sample_weight = np.asarray(sample_weight)

    rows = []
    for idx, q in enumerate(quantiles):
        quantile_label = f"q{int(q * 100)}"
        quantile_adjustment = monotonic_adjustment[:, idx]
        quantile_adjusted = quantile_adjustment > 1e-9

        affected_rate = np.average(quantile_adjusted, weights=sample_weight)
        affected_deltas = quantile_adjustment[quantile_adjusted]
        affected_weights = sample_weight[quantile_adjusted]

        if len(affected_deltas) == 0:
            mean_delta = 0.0
            median_delta = 0.0
            max_delta = 0.0
        else:
            mean_delta = np.average(affected_deltas, weights=affected_weights)
            median_delta = weighted_quantile(affected_deltas, affected_weights, 0.50)
            max_delta = affected_deltas.max()

        rows.append({
            "Split": label,
            "Quantile": quantile_label,
            "Rows": len(quantile_adjusted),
            "Rows Adjusted": quantile_adjusted.sum(),
            "Weighted Share Adjusted": affected_rate,
            "Mean Adjustment": mean_delta,
            "Median Adjustment": median_delta,
            "Max Adjustment": max_delta,
        })

    return pd.DataFrame(rows)


monotonic_quantile_adjustment = summarize_monotonic_quantile_adjustment(
    y_test_quantile_pred_raw,
    sample_weight=w_test,
    label="Test",
)

display(
    monotonic_quantile_adjustment.style
    .pipe(add_table_caption, "Impact of Monotonic Quantile Enforcement")
    .format({
        "Weighted Share Adjusted": "{:.2%}",
        "Mean Adjustment": "${:,.2f}",
        "Median Adjustment": "${:,.2f}",
        "Max Adjustment": "${:,.2f}",
    })
    .hide()
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insight:</b> Monotonic quantile enforcement has negligible impact on test predictions. The q50 plan-around estimate (used for SHAP) changed for only 0.24% of the weighted test population (3 of 1,477 test rows), with max adjustment $0.01. No monotonic adjustment was needed for q25, q75, or q90. This confirms postprocessed q50 is appropriate for SHAP.
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Pinball Loss & Skill Score</h2>
# </div> 
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Evaluate final model on test set using pinball loss and quantile skill score (against the naive population-quantile baseline).
# </div>

# %%
test_pinball_results = []

for idx, q in enumerate(quantiles):
    quantile_label = f"q{int(q * 100)}"
    y_test_pred_q = y_test_quantile_pred[:, idx]

    naive_quantile_value = weighted_quantile(y_train, w_train, q)
    y_test_naive_q = np.full_like(y_test, fill_value=naive_quantile_value)

    test_pinball_loss = mean_pinball_loss(
        y_test,
        y_test_pred_q,
        alpha=q,
        sample_weight=w_test,
    )
    test_naive_pinball_loss = mean_pinball_loss(
        y_test,
        y_test_naive_q,
        alpha=q,
        sample_weight=w_test,
    )
    test_quantile_skill_score = 1.0 - (test_pinball_loss / test_naive_pinball_loss)

    test_pinball_results.append({
        "Quantile": quantile_label,
        "Model Pinball Loss": test_pinball_loss,
        "Naive Pinball Loss": test_naive_pinball_loss,
        "Skill Score": test_quantile_skill_score,
    })

test_pinball_df = pd.DataFrame(test_pinball_results)

display(
    test_pinball_df.style
    .hide()
    .pipe(add_table_caption, "Final Model: Pinball Loss & Skill Scores (Test)")
    .format(
        lambda value: f"{DOLLAR}{value:,.2f}",
        subset=["Model Pinball Loss", "Naive Pinball Loss"],
    )
    .format("{:.2%}", subset=["Skill Score"])
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>All Quantiles Beat Naive:</strong> Every test-set quantile has lower pinball loss than the naive population-quantile baseline. This confirms that the model adds value across the full q25-q90 range, not only for the median plan-around estimate.</li>
#         <li><strong>Skill Improves Toward Higher Costs:</strong> Quantile skill score rises from 4.9% at q25 to 15.6% at q90. This means the model is most useful where personalization matters most for budgeting: identifying users who need a larger safety cushion.</li>
#         <li><strong>Generalization Looks Good:</strong> Skill scores are slightly higher on the test than validation set. q90 skill remains below training skill, so the earlier tail-overfitting concern still exists, but it does not translate into a test-set failure.</li>
#         <li><strong>Decision Role:</strong> Pinball loss and skill score remain purely diagnostic, they do not have product release gates. They support the final decision by showing that the quantile model improves on a simple baseline while the product metrics decide whether the model is useful enough to ship.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Quantile Calibration</h2>
# </div> 
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Check whether each predicted quantile remains calibrated on the untouched test set.
# </div>

# %%
test_quantile_metric_bootstrap_samples = generate_quantile_metric_bootstrap_samples(
    y_test,
    y_test_quantile_pred,
    w_test,
    quantiles,
    n_bootstrap=N_BOOTSTRAP,
    random_state=RANDOM_STATE,
)

test_quantile_coverage_results = []

for idx, q in enumerate(quantiles):
    quantile_label = f"q{int(q * 100)}"
    test_coverage = np.average(y_test <= y_test_quantile_pred[:, idx], weights=w_test)
    ci_lower, ci_upper = get_bootstrap_ci(test_quantile_metric_bootstrap_samples[f"{quantile_label}_coverage"])
    calibration_error = test_coverage - q

    test_quantile_coverage_results.append({
        "Quantile": quantile_label,
        "Nominal Level": q,
        "Coverage (95% CI)": f"{test_coverage:.1%} [{ci_lower:.1%}, {ci_upper:.1%}]",
        "Calibration Error": calibration_error,
        "Status": "Pass" if abs(calibration_error) <= 0.05 else "Review",
    })

test_quantile_coverage_df = pd.DataFrame(test_quantile_coverage_results)

display(
    test_quantile_coverage_df.style
    .hide()
    .pipe(add_table_caption, "Final Model: Quantile Calibration (Test)")
    .format("{:.1%}", subset=["Nominal Level"])
    .format("{:+.1%}", subset=["Calibration Error"])
    .map(style_status_cells, subset=["Status"])
)


# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> 
#     <ul>
#         <li><strong>Calibration Passed:</strong> All four predicted quantiles pass the final test calibration tolerance. q50, q75, and q90 are close to their nominal levels, confirming that the plan-around estimate, upper typical-range bound, and safety cushion remain well calibrated on unseen data.</li>
#         <li><strong>q25 Remains Slightly Conservative:</strong> q25 covers 29.9% of test outcomes instead of the nominal 25.0%, matching the validation pattern. This means the lower endpoint of the typical range is still somewhat high, but the +4.9% calibration error stays within the ±5% calibration tolerance.</li>
#         <li><strong>Strong Safety Cushion:</strong> q90 coverage is 91.0% with a 95% CI of [89.2%, 92.6%], comfortably within the 85%–95% product tolerance. This supports using q90 as the safety cushion.</li>
#         <li><strong>No Test-Set Surprise:</strong> Test calibration is consistent with validation. With 1,477 rows in both data sets, a <3% difference in coverage between validation and test is normal. We are estimating population-level coverage from two finite samples, and healthcare cost outcomes are noisy, weighted, zero-inflated, and heavy-tailed. It would actually be suspicious if every quantile matched almost exactly.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Product Metrics</h2>
# </div> 
#
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Evaluate final model q50 accuracy, product coverage, mean interval width, and Winkler interval score on the untouched test set.
# </div>

# %%
def get_test_metric_status(metric, value):
    """Return a compact release status for final test metrics."""
    if metric == "Plan Around MdAE (q50)":
        return "Pass" if value < 500 else "Review"
    if metric == "Typical Range Coverage (q25–q75)":
        return "Pass" if 0.45 <= value <= 0.55 else "Review"
    if metric == "Safety Cushion Coverage (q90)":
        return "Pass" if 0.85 <= value <= 0.95 else "Review"
    if metric == "Typical Range Mean Width":
        return "Pass" if value < 1500 else "Review"
    if metric == "Safety Cushion Mean Width":
        return "Pass" if value < 3500 else "Review"
    return "Diagnostic"


test_product_metric_specs = [
    {
        "Metric": "Plan Around MdAE (q50)",
        "Test": median_absolute_error(y_test, y_test_pred_q50, sample_weight=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q50_mdae"],
        "Format": "currency_2",
    },
    {
        "Metric": "Plan Around MAE (q50)",
        "Test": mean_absolute_error(y_test, y_test_pred_q50, sample_weight=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q50_mae"],
        "Format": "currency_2",
    },
    {
        "Metric": "Plan Around R² (q50)",
        "Test": r2_score(y_test, y_test_pred_q50, sample_weight=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q50_r2"],
        "Format": "decimal",
    },
    {
        "Metric": "Typical Range Coverage (q25–q75)",
        "Test": np.average((y_test >= y_test_pred_q25) & (y_test <= y_test_pred_q75), weights=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q25_q75_coverage"],
        "Format": "percent",
    },
    {
        "Metric": "Safety Cushion Coverage (q90)",
        "Test": np.average(y_test <= y_test_pred_q90, weights=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q90_coverage"],
        "Format": "percent",
    },
    {
        "Metric": "Typical Range Mean Width",
        "Test": np.average(y_test_pred_q75 - y_test_pred_q25, weights=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q25_q75_width"],
        "Format": "currency_0",
    },
    {
        "Metric": "Safety Cushion Mean Width",
        "Test": np.average(y_test_pred_q90 - y_test_pred_q50, weights=w_test),
        "Samples": test_quantile_metric_bootstrap_samples["q50_q90_width"],
        "Format": "currency_0",
    },
]

test_product_metrics_display = []

for metric_spec in test_product_metric_specs:
    metric_format = metric_spec["Format"]
    test_display = (
        format_metric_value(metric_spec["Test"], metric_format)
        if metric_spec["Samples"] is None
        else format_metric_with_ci(metric_spec["Test"], metric_spec["Samples"], metric_format)
    )

    test_product_metrics_display.append({
        "Metric": metric_spec["Metric"],
        "Estimate (95% CI)": test_display,
        "Release Gate": PRODUCT_METRIC_GATES_AND_TARGETS[metric_spec["Metric"]]["Release Gate"],
        "Product Target": PRODUCT_METRIC_GATES_AND_TARGETS[metric_spec["Metric"]]["Product Target"],
        "Status": get_test_metric_status(metric_spec["Metric"], metric_spec["Test"]),
    })

test_product_metrics_df = pd.DataFrame(test_product_metrics_display).set_index("Metric")
test_product_metrics_df.index.name = None

display(
    test_product_metrics_df.style
    .pipe(add_table_caption, "Final Model: Product Metrics (Test)")
    .map(style_status_cells, subset=["Status"])
)

# %%
test_interval_score_bootstrap_samples = generate_interval_score_bootstrap_samples(
    y_test,
    y_test_pred_q25,
    y_test_pred_q75,
    w_test,
    naive_q25,
    naive_q75,
    n_bootstrap=N_BOOTSTRAP,
    random_state=RANDOM_STATE,
)

test_model_interval_score = interval_score(
    y_test,
    y_test_pred_q25,
    y_test_pred_q75,
    alpha=0.50,
    sample_weight=w_test,
)
test_naive_interval_score = interval_score(
    y_test,
    np.full_like(y_test, naive_q25, dtype=float),
    np.full_like(y_test, naive_q75, dtype=float),
    alpha=0.50,
    sample_weight=w_test,
)
test_interval_skill_score = 1 - (test_model_interval_score / test_naive_interval_score)

test_interval_score_specs = [
    {
        "Metric": "XGBoost Winkler Interval Score",
        "Test": test_model_interval_score,
        "Samples": test_interval_score_bootstrap_samples["model_interval_score"],
        "Format": "currency_0",
    },
    {
        "Metric": "Naive Winkler Interval Score",
        "Test": test_naive_interval_score,
        "Samples": test_interval_score_bootstrap_samples["naive_interval_score"],
        "Format": "currency_0",
    },
    {
        "Metric": "Interval Skill Score",
        "Test": test_interval_skill_score,
        "Samples": test_interval_score_bootstrap_samples["interval_skill_score"],
        "Format": "percent",
    },
]

test_interval_score_display = []

for metric_spec in test_interval_score_specs:
    test_interval_score_display.append({
        "Metric": metric_spec["Metric"],
        "Estimate (95% CI)": format_metric_with_ci(
            metric_spec["Test"],
            metric_spec["Samples"],
            metric_spec["Format"],
        ),
    })

test_interval_score_df = pd.DataFrame(test_interval_score_display).set_index("Metric")
test_interval_score_df.index.name = None

display(
    test_interval_score_df.style
    .pipe(add_table_caption, "Typical Range: Winkler Interval Score (Test)")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> The final model passes all product-facing release gates on the holdout test set. 
#     <ul>
#         <li><b>Plan Around:</b> The q50 estimate achieves MdAE = &#36;239.5, comfortably below both the release gate and product target.</li>
#         <li><b>Typical Range and Safety Cushion:</b> Coverage remains within release gates. Mean interval widths meet the product targets. This suggests the model is calibrated without making the ranges overly broad.</li>
#         <li><b>Value Compared with Simple Baselines:</b> The next section compares these results with population and age-group estimates, including uncertainty in the measured improvements.</li>
#         <li><b>Remaining Risk:</b> The model struggles with the rare high-cost cases, reflected by the large MAE-vs-MdAE gap and near-zero R².</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Baseline Comparison</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <b>Does the model add value beyond a simple baseline?</b><br>
#     Compare XGBoost with giving everyone the same population quantiles, or the quantiles for their age group (18–34, 35–49, 50–64, and 65+). Both baselines use training data and survey weights to estimate q25, q50, q75, and q90. All three approaches are evaluated on the same test participants. Each approach provides a median estimate (q50), a typical range (q25–q75), and a safety cushion (q90). Population predictions are identical for everyone; age-group predictions are identical within each age band; XGBoost predictions depend on each person’s features.
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border:3px solid #f5ecda; border-radius:6px;">
#     📌 Create the baselines on the training set and compare plan-around errors, typical ranges, and safety cushions on the test set.
# </div>

# %%
baseline_train_inputs, baseline_y_train, baseline_w_train = load_preprocessor_input_split(
    TRAIN_PREPROCESSOR_INPUT_DATA_PATH,
)
baseline_test_inputs, baseline_y_test, baseline_w_test = load_preprocessor_input_split(
    TEST_PREPROCESSOR_INPUT_DATA_PATH,
)

# Align ages using the retained target and weight series after dataframe cleanup.
for inputs, target, weights, model_target, model_weights in (
    (baseline_train_inputs, baseline_y_train, baseline_w_train, y_train, w_train),
    (baseline_test_inputs, baseline_y_test, baseline_w_test, y_test, w_test),
):
    assert model_target.index.equals(model_weights.index)
    participant_ids = model_target.index.astype(str)
    assert participant_ids.is_unique and inputs.index.is_unique
    assert set(participant_ids) == set(inputs.index)
    np.testing.assert_allclose(target.loc[participant_ids], model_target)
    np.testing.assert_allclose(weights.loc[participant_ids], model_weights)

baseline_train_ages = baseline_train_inputs.loc[
    y_train.index.astype(str), "AGE23X"
]
baseline_test_ages = baseline_test_inputs.loc[
    y_test.index.astype(str), "AGE23X"
]
baseline_train_groups = pd.cut(baseline_train_ages, bins=age_bins, labels=age_labels, right=False)
baseline_test_groups = pd.cut(baseline_test_ages, bins=age_bins, labels=age_labels, right=False)
assert baseline_train_groups.notna().all() and baseline_test_groups.notna().all()
assert list(quantiles) == [0.25, 0.50, 0.75, 0.90]

population_quantiles = weighted_quantile(y_train, w_train, quantiles)
age_group_quantiles = pd.DataFrame(index=age_labels, columns=quantiles, dtype=float)
for age_group in age_labels:
    group_mask = (baseline_train_groups == age_group).to_numpy()
    assert group_mask.any(), f"No training participants in age group {age_group}"
    age_group_quantiles.loc[age_group] = weighted_quantile(
        np.asarray(y_train)[group_mask], np.asarray(w_train)[group_mask], quantiles,
    )

baseline_test_predictions = {
    "Population": np.tile(population_quantiles, (len(y_test), 1)),
    "Age group": age_group_quantiles.loc[baseline_test_groups.to_numpy()].to_numpy(),
    "XGBoost": np.asarray(y_test_quantile_pred),
}
for predictions in baseline_test_predictions.values():
    assert predictions.shape == (len(y_test), 4)
    assert np.isfinite(predictions).all() and (np.diff(predictions, axis=1) >= 0).all()


def summarize_baseline_comparison(y_true, predictions, weights):
    """Evaluate all three product outputs with the same survey-weighted metrics."""
    q25, q50, q75, q90 = predictions.T
    return {
        "Plan around: median absolute error": median_absolute_error(
            y_true, q50, sample_weight=weights,
        ),
        "Plan around: mean absolute error": mean_absolute_error(y_true, q50, sample_weight=weights),
        "Typical range: coverage": np.average((y_true >= q25) & (y_true <= q75), weights=weights),
        "Typical range: mean width": np.average(q75 - q25, weights=weights),
        "Typical range: Winkler score": interval_score(y_true, q25, q75, alpha=0.50, sample_weight=weights),
        "Safety cushion: q90 coverage": np.average(y_true <= q90, weights=weights),
        "Safety cushion: q90 pinball loss": mean_pinball_loss(y_true, q90, alpha=0.90, sample_weight=weights),
    }


baseline_comparison_metrics = pd.DataFrame({
    name: summarize_baseline_comparison(np.asarray(y_test), predictions, np.asarray(w_test))
    for name, predictions in baseline_test_predictions.items()
})
baseline_coverage_rows = ["Typical range: coverage", "Safety cushion: q90 coverage"]
baseline_metric_labels = {
    "Plan around: median absolute error": "Plan around (q50): MdAE",
    "Plan around: mean absolute error": "Plan around (q50): MAE",
    "Typical range: coverage": "Typical range (q25–q75): coverage",
    "Typical range: mean width": "Typical range (q25–q75): mean width",
    "Typical range: Winkler score": "Typical range (q25–q75): Winkler score",
    "Safety cushion: q90 coverage": "Safety cushion (q90): coverage",
    "Safety cushion: q90 pinball loss": "Safety cushion (q90): pinball loss",
}
display(
    baseline_comparison_metrics.rename_axis("Metric").style
    .format_index(baseline_metric_labels.get, axis=0)
    .format_index({"Population": "Population quantiles", "Age group": "Age-group quantiles", "XGBoost": "XGBoost"}.get, axis=1)
    .format("${:,.0f}")
    .format("{:.1%}", subset=pd.IndexSlice[baseline_coverage_rows, :])
    .pipe(add_table_caption, "Performance Compared with Simple Baselines (Test)")
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border:3px solid #f5ecda; border-radius:6px;">
#     📌 <b>Show error reduction</b><br>
#     Error reduction = 1 − (XGBoost error / baseline error). Positive values favor XGBoost. Brackets show approximate 95% confidence intervals from 1,000 paired bootstrap resamples, using the same sampled participants and survey-weighted metrics for each approach.    
# </div>

# %%
baseline_improvement_metrics = [
    "Plan around: median absolute error",
    "Plan around: mean absolute error",
    "Typical range: Winkler score",
    "Safety cushion: q90 pinball loss",
]
baseline_improvement_samples = {
    name: np.empty((N_BOOTSTRAP, len(baseline_improvement_metrics)))
    for name in ("Population", "Age group")
}
baseline_rng = np.random.default_rng(RANDOM_STATE)
for sample_idx in range(N_BOOTSTRAP):
    row_idx = baseline_rng.integers(0, len(y_test), size=len(y_test))
    sampled_metrics = {
        name: summarize_baseline_comparison(
            np.asarray(y_test)[row_idx], predictions[row_idx], np.asarray(w_test)[row_idx],
        )
        for name, predictions in baseline_test_predictions.items()
    }
    for baseline_name, samples in baseline_improvement_samples.items():
        samples[sample_idx] = [
            1 - sampled_metrics["XGBoost"][metric] / sampled_metrics[baseline_name][metric]
            for metric in baseline_improvement_metrics
        ]

baseline_improvement_table = pd.DataFrame(index=baseline_improvement_metrics)
for baseline_name, samples in baseline_improvement_samples.items():
    formatted_improvements = []
    for metric_idx, metric in enumerate(baseline_improvement_metrics):
        improvement = 1 - baseline_comparison_metrics.loc[metric, "XGBoost"] / baseline_comparison_metrics.loc[metric, baseline_name]
        lower, upper = get_bootstrap_ci(samples[:, metric_idx])
        formatted_improvements.append(f"{improvement:.1%} [{lower:.1%}, {upper:.1%}]")
    baseline_improvement_table[f"Versus {baseline_name.lower()} (95% CI)"] = formatted_improvements

display(
    baseline_improvement_table.rename_axis("Metric").style
    .format_index(baseline_metric_labels.get, axis=0)
    .pipe(add_table_caption, "XGBoost Error Reductions Compared with Simple Baselines (Test)")
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul>
#         <li><b>Plan Around:</b> XGBoost lowers MAE by 9.8% versus the population baseline and 7.6% versus the age-group baseline, with both confidence intervals above zero. Its MdAE is \$240, compared with \$248 and \$305, respectively. The small MdAE improvement over the population baseline remains uncertain.</li>
#         <li><b>Typical Range:</b> XGBoost improves the Winkler score by 11.2% versus the population baseline and 9.0% versus the age-group baseline, with both confidence intervals above zero. This supports the value of personalized ranges when accounting for both their width and penalties for missed outcomes.</li>
#         <li><b>Safety Cushion:</b> XGBoost lowers q90 pinball loss by 15.6% versus the population baseline and 14.3% versus the age-group baseline, with both confidence intervals above zero. All three approaches cover about 90% of outcomes; the model adds value by reducing the penalty for how far predictions miss, with greater weight on underprediction.</li>
#     </ul>
#     <p><b>Conclusion:</b> XGBoost improves predictive performance over population and age-group baselines across MAE, typical-range interval score, and q90 loss. Its added value is less clear for the plan-around estimate, where the population median achieves a similar MdAE. Thus, XGBoost adds value beyond simple baselines, particularly for typical ranges and safety cushions.</p>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Stratified Error Analysis</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px; margin-bottom:12px;">
#     ℹ️ <b>Subgroup Reliability and Fairness Audit (Test)</b> <br>
#     Audit the final XGBoost quantile regression model on the untouched test set. Reuse the same stratification columns from validation. Because these subgroup definitions were chosen before test-set evaluation, this section is a final reporting check rather than another model-selection loop.
#     <ul style="margin-top:8px">
#         <li><b>Reliability groups:</b> actual cost tier, predicted plan-around cost tier (q50), predicted safety-cushion cost tier (q90), physical health, insurance status, and chronic condition count.</li>
#         <li><b>Fairness audit groups:</b> sex, age group, race/ethnicity, mental health, family income, education, region, and walking limitation.</li>
#         <li><b>Metrics by group:</b> plan-around MdAE (q50), typical range coverage/mean width (q25-q75), and safety cushion coverage/mean width (q90 and q50-q90).</li>
#         <li><b>Subgroup review bands:</b> Release gates apply to overall test coverage (45-55% for typical range, 85-95% for safety cushion). Subgroup review bands are diagnostic ranges, not additional pass/fail gates. For subgroups with sufficient sample size (n ≥ 30), typical range coverage should generally stay within 40-60%, and safety cushion coverage should generally stay within 80-97%. Small subgroups (n &lt; 30) are labeled review-only because their estimates are less stable.</li>
#         <li><b>Diagnostic flags:</b> Flag high plan-around error for subgroups with q50 MdAE above 3× the overall q50 MdAE. For low-cost subgroups (median actual cost ≤ overall median), flag typical range or safety cushion mean widths above the overall mean as potentially too broad for practical budgeting. These flags highlight potential issues that need review. A flag alone does not mean the model is unfair or should not be released. Interpret flags together with the subgroup's actual costs, sample size, and other metrics. A low median cost does not necessarily mean that a narrow prediction range is appropriate.</li>
#         <li><b>Interpretation:</b> Use diagnostic flags to qualify reporting, document caveats, and inform product planning notes or scope disclaimers. Because this is the locked test set, flagged subgroups should not drive another tuning loop; follow-up changes should be evaluated in a new validation cycle.</li>
#     </ul>
# </div>

# %%
# --- Prepare Features ---
print("Loading analysis-ready test features...")
df_test_analysis, y_test_audit, w_test_audit = load_preprocessor_input_split(
    TEST_PREPROCESSOR_INPUT_DATA_PATH,
    audit_columns=["RACETHX"],
    raw_data_path=RAW_DATA_PATH,
)

# Align test-set quantile predictions to the raw test rows
y_test_pred_q25_audit, y_test_pred_q50_audit, y_test_pred_q75_audit, y_test_pred_q90_audit = [
    pd.Series(values, index=y_test_audit.index)
    for values in y_test_quantile_pred.T
]

df_test_analysis = add_quantile_stratification_columns(
    df_test_analysis,
    y_test_audit,
    y_test_pred_q50_audit,
    y_test_pred_q90_audit,
)
test_quantile_subgroup_df = create_quantile_subgroup_df(
    df_test_analysis,
    y_test_audit,
    w_test_audit,
    (y_test_pred_q25_audit, y_test_pred_q50_audit, y_test_pred_q75_audit, y_test_pred_q90_audit),
    quantile_stratified_configs,
)

display(
    test_quantile_subgroup_df[display_columns]
    .style
    .hide()
    .pipe(add_table_caption, "XGBoost Quantile Regression: Stratified Error Analysis (Test)")
    .format("{:,}", subset=["Sample Size"])
    .format("${:,.2f}", subset=["Median Actual Cost", "Plan Around MdAE (q50)", "Typical Range Mean Width (q25–q75)", "Safety Cushion Mean Width (q50–q90)"])
    .format("{:.1%}", subset=["Typical Range Coverage (q25–q75)", "Safety Cushion Coverage (q90)"])
    .apply(lambda row: ["background-color: #fff3cd" if row["Reliability Flags"] != "None" else "" for _ in row], axis=1)
)

# %%
# Check the size of positive lower bounds that exclude uninsured zero-cost outcomes.
uninsured_zero_cost_misses = (
    df_test_analysis["INSCOV23"].eq(3)
    & y_test_audit.eq(0)
    & y_test_pred_q25_audit.gt(0)
)
missed_zero_q25 = y_test_pred_q25_audit[uninsured_zero_cost_misses]
missed_zero_weights = w_test_audit[uninsured_zero_cost_misses]
display(pd.Series({
    "Sample size": int(uninsured_zero_cost_misses.sum()),
    "Weighted median Q25 ($)": weighted_quantile(missed_zero_q25, missed_zero_weights, 0.5),
    "Weighted 90th percentile Q25 ($)": weighted_quantile(missed_zero_q25, missed_zero_weights, 0.9),
    "Maximum Q25 ($)": missed_zero_q25.max(),
    "Weighted share with Q25 at most $1 (%)": np.average(missed_zero_q25.le(1), weights=missed_zero_weights) * 100,
}, name="Uninsured zero-cost outcomes below Q25").to_frame().style.format("{:.2f}"))

# %% [markdown]
# Examine whether flagged fairness groups miss the typical range below q25 or
# above q75. Dollar amounts show survey-weighted median distances from the
# relevant bound, calculated separately among outcomes on each side.

# %%
fairness_coverage_breakdown = []
for column, value, group in [
    ("MNHLTH31", 5, "Poor mental health"),
    ("POVCAT23", 3, "Low income"),
    ("HIDEG", 6, "Doctorate"),
    ("POVCAT23", 2, "Near poor"),
]:
    mask = df_test_analysis[column].eq(value)
    actual = y_test_audit[mask]
    weights = w_test_audit[mask]
    q25 = y_test_pred_q25_audit[mask]
    q75 = y_test_pred_q75_audit[mask]
    q90 = y_test_pred_q90_audit[mask]
    below = actual.lt(q25)
    above = actual.gt(q75)
    fairness_coverage_breakdown.append({
        "Group": group,
        "Sample size": int(mask.sum()),
        "Below Q25 (%)": np.average(below, weights=weights) * 100,
        "Within Q25-Q75 (%)": np.average(~below & ~above, weights=weights) * 100,
        "Above Q75 (%)": np.average(above, weights=weights) * 100,
        "Safety-cushion coverage (%)": np.average(actual.le(q90), weights=weights) * 100,
        "Median lower-bound miss ($)": weighted_quantile((q25 - actual)[below], weights[below], 0.5) if below.any() else np.nan,
        "Median upper-bound miss ($)": weighted_quantile((actual - q75)[above], weights[above], 0.5) if above.any() else np.nan,
    })
fairness_coverage_breakdown = pd.DataFrame(fairness_coverage_breakdown).set_index("Group")
display(fairness_coverage_breakdown.style.format({
    column: "{:.1f}" for column in fairness_coverage_breakdown.columns if column != "Sample size"
}))

# %%
plot_quantile_subgroup_performance(
    test_quantile_subgroup_df,
    quantile_reliability_labels,
    "XGBoost Quantile Regression: Subgroup Reliability (Test)",
    save_to_file="../figures/evaluation/xgb_quantile_test_subgroup_reliability.png",
    include_plan_around=True,
    data_split="test",
)

plot_quantile_subgroup_performance(
    test_quantile_subgroup_df,
    quantile_fairness_labels,
    "XGBoost Quantile Regression: Subgroup Fairness (Test)",
    save_to_file="../figures/evaluation/xgb_quantile_test_subgroup_fairness.png",
    include_plan_around=True,
    data_split="test",
)

# %%
# Selected cost tiers for the presentation
plot_quantile_subgroup_performance(
    test_quantile_subgroup_df,
    ["Actual Costs", "Predicted Costs (q90)"],
    "XGBoost Quantile Regression: Subgroup Reliability (Test)",
    save_to_file="../docs/slides/assets/xgb_quantile_test_subgroup_reliability.png",
    include_plan_around=True,
    data_split="test",
)

# %%
# Selected fairness features for the presentation
plot_quantile_subgroup_performance(
    test_quantile_subgroup_df,
    [DISPLAY_LABELS[col] for col in ["MNHLTH31", "POVCAT23", "HIDEG"]],
    "XGBoost Quantile Regression: Subgroup Fairness (Test)",
    save_to_file="../docs/slides/assets/xgb_quantile_test_subgroup_fairness.png",
    include_plan_around=True,
    data_split="test",
    presentation_layout=True,
)

# %%
plot_quantile_subgroup_predictions(
    test_quantile_subgroup_df,
    quantile_reliability_labels,
    "XGBoost Quantile Regression: Predicted Cost by Reliability Subgroup (Test)"
)

plot_quantile_subgroup_predictions(
    test_quantile_subgroup_df,
    quantile_fairness_labels,
    "XGBoost Quantile Regression: Predicted Cost by Fairness Subgroup (Test)"
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b> The final subgroup audit supports launch. There is no broad demographic fairness failure and predicted-risk tiers remain usable for deployment. There are some caveats, the main one being unreliable predictions of rare actual tail costs, which are only visible after the year is observed.
#     <ul>
#         <li><strong>Actual Cost Tiers:</strong> The biggest caveat is predictability of high actual costs. Actual High spenders have 12.4% typical-range coverage and 59.0% safety-cushion coverage; actual Very High spenders have 0.0% and 6.7%, respectively. Zero- and low-cost actual groups are heavily overprotected by the safety cushion (100.0% and 99.9%). This is an expected limitation of zero-inflated, heavy-tailed medical costs.</li>
#         <li><strong>Predicted Cost Tiers:</strong> The deployable risk tiers are much better behaved because they are known at prediction time. Predicted plan-around cost tiers keep typical-range coverage inside the subgroup review band (42.6%-54.6%), and predicted safety-cushion tiers keep q90 coverage inside the subgroup review band (85.6%-93.4%). Mean widths also increase monotonically with predicted risk, from a \$1,125 safety-cushion mean width in the predicted q90 Low tier to \$5,582 in the predicted q90 Very High tier, which supports using predicted-risk bands to communicate prediction uncertainty to the user.</li>
#         <li><strong>Subgroup Reliability:</strong> Physical health, chronic conditions, private insurance, and public insurance groups remain within subgroup review bands. Uninsured users are the main coverage watchlist group: typical-range coverage is low at 34.7%, while safety-cushion coverage is conservative at 96.3%. The typical range excludes zero-cost outcomes for some uninsured adults because its lower bound is positive. These lower bounds are often small.</li>
#         <li><strong>Subgroup Fairness:</strong> Sex, age, race/ethnicity, region, and walking limitation groups do not show systematic undercoverage. Subgroups to watch are poor mental health (30.1% typical-range coverage), low income (39.2%), doctorate degree (34.7%), and near poor income (97.7% safety-cushion overcoverage). These should qualify reporting and future MEPS validation, not trigger test-set-driven model retuning.</li>
#         <li><strong>Prediction Usefulness:</strong> Several low-cost groups have large mean widths despite in-band coverage, including good physical health, good mental health, Asian respondents, and the West region. This is a practical-budgeting caveat rather than a safety failure, because the model often protects users in these subgroups from underestimation, but some low-cost users may receive ranges that are less specific than desired.</li>
#     </ul>
#     <p style="margin-top:12px"><strong>Caveats and Recommended Actions</strong> <br> 
#         Use one <code>UNDERBUDGETING_RISK</code> planning note for high predicted q90, poor mental health, low income, or a doctorate degree. For the latter three groups, larger dollar misses above the typical range motivate this guidance. Do not name the subgroup in the note, to avoid stigmatization:</p>
#     <p style="margin-top:8px; padding:10px; background-color:#f4fbf4; border-left:4px solid #6aa56a;">
#         "Costs for profiles like yours can vary a lot. To reduce the risk of underbudgeting, consider planning closer to the safety cushion."
#     </p>
#     <table style="width:100%; border-collapse:collapse; margin-top:8px; font-size:0.92em;">
#         <thead>
#             <tr style="background-color:#e0f0e0;">
#                 <th style="padding:8px; border:1px solid #d6e8d6; text-align:left;">Finding</th>
#                 <th style="padding:8px; border:1px solid #d6e8d6; text-align:left;">Affected Profiles</th>
#                 <th style="padding:8px; border:1px solid #d6e8d6; text-align:left;">Planning Note Policy</th>
#             </tr>
#         </thead>
#         <tbody>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Rare actual high-cost years remain hard to predict.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Actual high and very-high spenders, which are not knowable at prediction time.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Show the shared planning note when predicted q90 meets or exceeds the fixed validation-derived high-cost cutoff. Keep the rare-high-cost limitation in the always-on disclaimer.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Typical-range undercoverage in three groups has larger median misses above the range than below it.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Poor mental health, low income, and doctorate holders.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Show the same planning note for these groups.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Safety-cushion overcoverage means q90 may be more conservative than needed.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Zero- and low-cost actual spenders, and near-poor income users (97.7% safety-cushion coverage).</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Do not trigger safety-cushion guidance. Document and monitor the pattern, but avoid telling these users to plan closer to the safety cushion unless an underbudgeting-risk condition also applies.</td>
#             </tr>
#             <tr>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Some low-cost groups receive wide intervals despite acceptable coverage.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Good physical health, good mental health, Asian respondents, and the West region.</td>
#                 <td style="padding:8px; border:1px solid #d6e8d6;">Do not add a separate planning note for wide intervals. The wide range already communicates uncertainty. Treat this as a usefulness caveat and revisit in future MEPS years.</td>
#             </tr>
#         </tbody>
#     </table>
#     <i>Implementation rule: render one compact planning note panel and combine triggered messages without repeating the safety-cushion guidance.</i>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Launch Decision</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <b>Release Gate Metrics (Test)</b>
#
# | Metric | Estimate [95% CI] | Release Gate | Product Target | Status |
# | --- | ---: | ---: | ---: | --- |
# | Plan-around MdAE (q50) | `$240` [`$215`, `$279`] | < `$500` | < `$350` | Pass |
# | Typical-range coverage (q25-q75) | 47.3% [44.0%, 50.6%] | 45%-55% | 50% | Pass |
# | Safety-cushion coverage (q90) | 91.0% [89.2%, 92.6%] | 85%-95% | 90% | Pass |
# | Typical-range mean width (q25-q75) | `$912` [`$875`, `$955`] | < `$1,500` | < `$1,000` | Pass |
# | Safety-cushion mean width (q50-q90) | `$2,032` [`$1,964`, `$2,108`] | < `$3,500` | < `$2,500` | Pass |
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     <b>Final Model: Summary and Launch Decision</b> 
#     <ul style="margin-top:8px">
#         <li><b>Decision:</b> Launch XGBoost quantile regression as the MVP model, with guardrails. The product should be framed as a budgeting aid for individual out-of-pocket cost planning, not as a bill estimate, procedure-price tool, or medical advice.</li>
#         <li><b>Evidence:</b> The model passes all product-facing release gates on the unseen test set, as shown above. </li>
#         <li><b>Baseline Comparison:</b> XGBoost adds value compared with population and age-group baselines. Against the age-group baseline, it reduces MAE by 7.6%, typical-range interval score by 9.0%, and q90 loss by 14.3%.</li>
#         <li><b>Calibration:</b> Do not add conformalized quantile regression for the MVP. Test calibration passes the predefined gates. Any calibration change should be evaluated in a new validation cycle, preferably against a later MEPS year when available.</li>
#         <li><b>Prediction Output:</b> Show q50 as the plan-around estimate, q25-q75 as the typical range, and q90 as the safety cushion. Do not present a single point estimate.</li>
#         <li><b>Launch Conditions:</b> Ship only with range-based predictions, the scope disclaimer, 2023-to-current-dollar adjustment, conditional planning notes for high predicted costs, poor mental health, low income, or doctorate holders, and privacy-preserving aggregate monitoring.</li>
#         <li><b>Scope Disclaimer:</b> Explain that the model uses 2023 MEPS individual out-of-pocket spending. It excludes premiums, over-the-counter costs, family totals, and procedure prices. It can miss rare high-cost years, especially for users whose realized costs land in the extreme tail.</li>
#         <li><b>Monitoring:</b> Track aggregate app health, completion rate, input drift, prediction drift, missingness, q50 distribution, q25-q75 width, q90 safety cushion, and underbudgeting-risk flags. Broad slices such as insurance status, family income, mental health, and chronic-condition count can explain shifts, but they cannot measure calibration without observed annual costs.</li>
#         <li><b>Post-Launch Learning:</b> Do not calibrate on app user data. True calibration requires observed annual out-of-pocket costs, and collecting linked follow-up outcomes would conflict with the anonymous, zero-retention product requirement. If outcome collection becomes a product goal, treat it as a separate opt-in study with consent, retention limits, data minimization, and a privacy review.</li>
#     </ul>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     <b>Illustrative Prediction Outputs</b><br>
#     These mockups show the intended prediction output, including explanations and planning notes. The estimates and SHAP contributions are illustrative; a <a href="#test-set-prediction-example">reproducible test-set example</a> follows in the model explainability section.
#     <table style="width:100%; border-spacing:10px 0px; border-collapse:separate; margin-top:10px; font-size:0.92em;">
#         <tr>
#             <td style="width:50%; padding:0 10px; vertical-align:bottom;">
#                 <strong>Lower-Cost Profile</strong><br>
#                 <i>28-year-old with no chronic conditions</i>
#             </td>
#             <td style="width:50%; padding:0 10px; vertical-align:bottom;">
#                 <strong>Higher-Cost Profile</strong><br>
#                 <i>68-year-old, uninsured, and with multiple chronic conditions</i>
#             </td>
#         </tr>
#         <tr>
#             <td style="background-color:#fcfcfc; border:1px solid #ddd; padding:15px; vertical-align:top; border-radius:4px;">
#                 <b>Your Estimated Yearly Out-of-Pocket Costs</b><br><br>
#                 💰 <b>Plan around:</b> \$420<br>
#                 📊 <b>Typical range:</b> \$120 – \$980<br>
#                 🛡️ <b>Safety cushion:</b> \$1,850<br><br>
#                 <span style="font-size:0.85em; color:#555;">Plan around gives you an estimate of your typical costs. The typical range shows how much those costs usually vary. The safety cushion helps you budget for a higher-cost year. Costs can still be higher.</span>
#                 <br><br>
#                 <details style="margin-bottom:8px;">
#                 <summary style="cursor:pointer;"><strong>Which answers shaped your estimate?</strong> <i>(click to expand)</i></summary>
#                 <p style="font-size:0.85em; color:#555; margin-bottom:6px;">These answers made the largest contributions to your plan-around estimate:</p>
#                 <table style="width:100%; border-collapse:collapse; font-size:0.85em;">
#                     <tbody>
#                         <tr><td style="padding:4px;"><strong>Age:</strong> 28</td><td style="text-align:right; padding:4px;"><strong>↓ −\$210</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>Physical health:</strong> Very Good</td><td style="text-align:right; padding:4px;"><strong>↓ −\$130</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>High blood pressure:</strong> No</td><td style="text-align:right; padding:4px;"><strong>↓ −\$100</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>High cholesterol:</strong> No</td><td style="text-align:right; padding:4px;"><strong>↓ −\$90</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>Usual source of care:</strong> Yes</td><td style="text-align:right; padding:4px;"><strong>↑ +\$60</strong></td></tr>
#                     </tbody>
#                 </table>
#                 </details>
#                 <details style="margin-bottom:8px;">
#                 <summary style="cursor:pointer;"><strong>How you compare to others</strong> <i>(click to expand)</i></summary>
#                 <table style="width:100%; border-collapse:collapse; font-size:0.85em;">
#                     <tbody>
#                         <tr><th scope="row" style="text-align:left; padding:4px;">Your plan-around estimate</th><td style="text-align:right; padding:4px;">\$420</td></tr>
#                         <tr><th scope="row" style="text-align:left; padding:4px;">Typical American</th><td style="text-align:right; padding:4px;">\$268</td></tr>
#                         <tr><th scope="row" style="text-align:left; padding:4px;">Typical for ages 18-34</th><td style="text-align:right; padding:4px;">\$76</td></tr>
#                     </tbody>
#                 </table>
#                 <p style="font-size:0.85em; color:#555;">The app will show these amounts as a bar chart to make the differences easier to see.</p>
#                 </details>
#                 <br>
#                 <b>About this estimate</b><br>
#                 <span style="font-size:0.85em; color:#555;">This is a planning estimate of yearly out-of-pocket costs for one adult, not a specific medical bill. It uses 2023 U.S. survey data, adjusted to current dollars. Premiums and over-the-counter costs are excluded. New diagnoses, accidents, hospital stays, or your insurance plan’s rules can make actual costs higher.</span>
#             </td>
#             <td style="background-color:#fcfcfc; border:1px solid #ddd; padding:15px; vertical-align:top; border-radius:4px;">
#                 <b>Your Estimated Yearly Out-of-Pocket Costs</b>
#                 <br><br>
#                 💰 <b>Plan around:</b> \$1,350<br>
#                 📊 <b>Typical range:</b> \$520 – \$2,400<br>
#                 🛡️ <b>Safety cushion:</b> \$5,200<br><br>
#                 <span style="font-size:0.85em; color:#555;">Plan around gives you an estimate of your typical costs. The typical range shows how much those costs usually vary. The safety cushion helps you budget for a higher-cost year. Costs can still be higher.</span>
#                 <br><br>
#                 <b>Planning note</b><br>
#                 <span style="font-size:0.85em; color:#555;">Costs for profiles like yours can vary a lot. To reduce the risk of underbudgeting, consider planning closer to the safety cushion.</span>
#                 <br><br>
#                 <details style="margin-bottom:8px;">
#                 <summary style="cursor:pointer;"><strong>Which answers shaped your estimate?</strong> <i>(click to expand)</i></summary>
#                 <p style="font-size:0.85em; color:#555; margin-bottom:6px;">These answers made the largest contributions to your plan-around estimate:</p>
#                 <table style="width:100%; border-collapse:collapse; font-size:0.85em;">
#                     <tbody>
#                         <tr><td style="padding:4px;"><strong>Age:</strong> 68</td><td style="text-align:right; padding:4px;"><strong>↑ +\$480</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>Diabetes:</strong> Yes</td><td style="text-align:right; padding:4px;"><strong>↑ +\$370</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>Insurance:</strong> Uninsured</td><td style="text-align:right; padding:4px;"><strong>↑ +\$310</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>High blood pressure:</strong> Yes</td><td style="text-align:right; padding:4px;"><strong>↑ +\$180</strong></td></tr>
#                         <tr><td style="padding:4px;"><strong>Physical health:</strong> Good</td><td style="text-align:right; padding:4px;"><strong>↓ −\$90</strong></td></tr>
#                     </tbody>
#                 </table>
#                 </details>
#                 <details style="margin-bottom:8px;">
#                 <summary style="cursor:pointer;"><strong>How you compare to others</strong> <i>(click to expand)</i></summary>
#                 <table style="width:100%; border-collapse:collapse; font-size:0.85em;">
#                     <tbody>
#                         <tr><th scope="row" style="text-align:left; padding:4px;">Your plan-around estimate</th><td style="text-align:right; padding:4px;">\$1,350</td></tr>
#                         <tr><th scope="row" style="text-align:left; padding:4px;">Typical American</th><td style="text-align:right; padding:4px;">\$268</td></tr>
#                         <tr><th scope="row" style="text-align:left; padding:4px;">Typical for ages 65+</th><td style="text-align:right; padding:4px;">\$657</td></tr>
#                     </tbody>
#                 </table>
#                 <p style="font-size:0.85em; color:#555;">The app will show these amounts as a bar chart to make the differences easier to see.</p>
#                 </details>
#                 <br>
#                 <b>About this estimate</b><br>
#                 <span style="font-size:0.85em; color:#555;">This is a planning estimate of yearly out-of-pocket costs for one adult, not a specific medical bill. It uses 2023 U.S. survey data, adjusted to current dollars. Premiums and over-the-counter costs are excluded. New diagnoses, accidents, hospital stays, or your insurance plan’s rules can make actual costs higher.</span>
#             </td>
#         </tr>
#     </table>
#     App Implementation: For "Which answers shaped your estimate?", use a Gradio accordion (<code>gr.Accordion(open=False)</code>) containing a Markdown table.
# </div>

# %% [markdown]
# <div style="background-color:#2c699d; color:white; padding:15px; border-radius:6px;">
#     <h1 style="margin:0px">Model Explainability (SHAP)</h1>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ SHapley Additive exPlanations (SHAP) will be used for both model audit and user-facing prediction explanations.
#     <br><br>
#     <strong>SHAP Approach</strong><br>
#     SHAP will be used in two ways:
#     <ol>
#         <li><strong>Feature Importance Analysis for Model Audit:</strong> Rank the features by mean absolute SHAP value (<code>mean(|SHAP|)</code>) across many predictions (survey-weighted) to identify which features have the largest dollar impact on predicted median costs (postprocessed q50). Compare this SHAP feature importance with native XGBoost importance to check whether the most important features make sense for predicting costs.</li>
#         <li><strong>User-Facing Explanations as a Product Feature:</strong> Use individual SHAP values to show which answers moved that user's plan-around estimate above or below the SHAP baseline. This is a product feature, not just a diagnostic. It makes the prediction more useful for financial planning by explaining the largest contributions. Use cautious wording ("moved the estimate") and avoid causal language.</li>
#     </ol>
#     <strong>Explained Output</strong><br>
#     SHAP explanations focus on the q50 plan-around estimate (predicted median cost). The q25, q75, and q90 outputs define the typical range and safety cushion, but should not be mixed into the q50 explanation. A separate explanation of q90 could show different feature contributions.
#     <br><br>
#     <strong>SHAP Prediction Function</strong><br>
#     SHAP can explain a callable prediction function, not only a raw model object. The saved <code>xgb_quantile_model</code> is a <code>TransformedTargetRegressor</code> wrapping the inner XGBoost estimator, but the explainer calls <code>predict_median_cost</code> instead. This callable converts 27 preprocessor input features into 40 model-ready features, predicts all four quantiles, applies the inverse target transformation, enforces non-negative and monotonic quantiles (<code>q25 ≤ q50 ≤ q75 ≤ q90</code>), and selects q50. Medical-cost inflation remains outside the callable and is applied only during API/UI output formatting.
#     <br><br>
#     Postprocessed q50 is appropriate as the explained output because it matches the plan-around estimate and the impact of postprocessing on q50 is negligible. On the test set, non-negative clipping affects 1.1% of the weighted test population with a maximum adjustment of \$0.37, and monotonic quantile enforcement affects 0.2% with a maximum adjustment of \$0.01.
#     <br><br>
#     <strong>Why Not TreeExplainer?</strong><br>
#     TreeExplainer is faster for raw tree models, but it would explain only the inner XGBoost estimator operating on the 40 model-ready features. It would not include the fitted preprocessor, inverse target transformation, non-negative and monotonic quantile postprocessing, or q50 selection. Use <code>shap.Explainer(..., algorithm="permutation")</code> with the <code>predict_median_cost</code> prediction function so SHAP explains the q50 estimate based on the 27 preprocessor input features. These preprocessor input features are interpretable, semantically meaningful features.
#     <br><br>
#     <strong>Shared Code</strong><br> 
#     <code>src/prediction.py</code> contains the core model inference logic. It takes the preprocessor input features through the fitted preprocessing pipeline and quantile model, converts predictions back to 2023 dollars, postprocesses the four quantiles, and optionally selects q50. It does not cover the complete API/UI prediction request: user-input validation and mapping, inflation adjustment, and response formatting remain outside this module.<br>
#     <code>src/explainability.py</code> contains the SHAP explanation logic for building the explainer and generating prediction explanations. This notebook, the SHAP benchmarking script, the SHAP feature importance script, and the future app import these modules so they all use the same prediction and explanation logic.
#     <br><br>
#     <strong>Feature Importance</strong><br>
#     SHAP feature importance is based on the preprocessor input features produced by several MEPS data preparation steps, but before the preprocessor performs imputation, medical feature engineering, scaling, and one-hot encoding. The callable follows the core model inference flow: <code>27 preprocessor input features → preprocessor → 40 model-ready features → quantile model prediction → inverse target transformation → quantile postprocessing → q50</code>.
#     <br><br>
#     XGBoost native feature importance is based on all quantiles (q25, q50, q75, q90) and the 40 model-ready features. These are the scaled numerical features, one-hot encoded nominal features, passed-through binary features, and derived medical features (e.g., chronic condition count) that the trees use for splits. Unlike SHAP, native importance describes each feature's role in reducing the training objective rather than its dollar contribution to q50.
#     <br><br>
#     Treat SHAP and XGBoost native importance as complementary rather than interchangeable. SHAP explains the postprocessed q50 prediction over 27 interpretable preprocessor input features and reports dollar impacts. Native <code>total_gain</code> summarizes how the joint four-quantile estimator used 40 model-ready features during training.
#     <br><br>
#     <strong>Background Data</strong><br>
#     The selected SHAP background contains 225 rows with the 27 preprocessor input features, drawn from the training data using weighted sampling with replacement. SHAP treats background rows as equal-weight, so sampling with MEPS person weights (<code>PERWT23F</code>) makes the background approximate the U.S. adult population distribution. High-weight respondents may appear more than once because duplicates represent their larger population share. The background's mean postprocessed q50 prediction is \$332, an absolute relative difference of 8.8% from the full weighted training data baseline. This passes the predetermined 10% background-validation threshold.
#     <br><br>
#     <strong>Core SHAP Explanation Latency</strong><br>
#     A normal prediction scores one user row. A SHAP explanation scores many masked versions of that row against the background. In one permutation round, SHAP reveals the input features one by one, then masks them again. With 27 preprocessor input features, that takes up to <code>2 × 27 + 1 = 55</code> masked feature combinations. Against a 225-row background, one explanation can involve up to 12,375 synthetic predictions. SHAP processes these in batches, but this work is expected to account for most of the prediction request's latency.
#     <br><br>
#     Benchmarked combinations of background size and permutation rounds, comparing their latency, background validation, and explanation stability. The 225-row background with one permutation round (<code>max_evals=55</code>) had the lowest P95 core SHAP latency among the candidates that passed the quality checks. <a href="../scripts/benchmark_shap.py"><code>scripts/benchmark_shap.py</code></a> contains the benchmark implementation; the SHAP benchmarking section below presents the results.
#     <br><br>
#     <strong>SHAP Metadata</strong><br>
#     The saved <code>app/data/shap_metadata.json</code> records the model and preprocessor artifacts, the SHAP background and explainer settings, and the background validation and final test results that support this configuration. See the <a href="../docs/specs/technical_specifications.md#shap-metadata-contract">SHAP Metadata Artifact Contract</a> in the technical specifications.
#     <br><br>
#     <strong>Communicating SHAP Values</strong>
#     <ul>
#         <li><strong>End users (overview):</strong> "These answers made the largest contributions to your plan-around estimate."</li>
#         <li><strong>End users (single contribution):</strong> "Your insurance answer, <code>Public Only</code>, moved the estimate down by about \$99."</li>
#         <li><strong>Non-technical stakeholders:</strong> "The estimate starts from an average predicted cost for a representative sample of U.S. adults. Each person's answers then move the estimate up or down from that starting point. Because each answer is evaluated in the context of that person's other answers, the same answer can have a different dollar impact for different people. For example, a <code>Public Only</code> insurance answer can affect the estimate differently for someone with several chronic conditions than for someone with none."</li>
#     </ul>
#     <strong>SHAP Limitations</strong>
#     <ul>
#         <li><strong>Not Causal:</strong> SHAP explains how each answer contributed to the model's estimate relative to the SHAP background. It does not explain what caused the person's actual costs. The explanation inherits any errors or missing relationships in the model. More fundamentally, the model learned associations from observational survey data, not the effects of changing someone's circumstances. For example, if smoking moved the estimate up by \$200, that does not mean quitting smoking would cause costs to fall by $200. Changing the smoking answer may lower the estimate, but this does not show what quitting would do to the person’s actual costs.</li>
#         <li><strong>Background-Dependent:</strong> SHAP explains a prediction relative to the selected background data. Changing that reference group can change the baseline and the contribution assigned to each answer. For example, age 70 may move an estimate up substantially when the person is compared with U.S. adults of all ages, but it may contribute much less when the reference group contains only adults aged 65 and older. The person's prediction does not change, but the explanation of how it differs from the reference does.</li>
#         <li><strong>Correlated Features:</strong> EDA shows notable correlations between ADL/IADL help (Spearman's ρ=0.60) and between arthritis/joint pain (ρ=0.56). When features are correlated, SHAP can distribute credit unevenly between them. For example, arthritis and joint pain both signal similar health burden, but one prediction may assign more dollar impact to arthritis and another to joint pain. Interpret correlated features as a group and do not treat small ranking differences between them as meaningful.</li>
#         <li><strong>Predicted, Not Actual Costs:</strong> SHAP explains the model's prediction, not the causes of actual medical costs. If the model overstates, understates, or misses a relationship, the SHAP values reflect that error. SHAP does not fix model limitations: if the model underpredicts high-cost cases, reflects noisy survey data, or lacks important predictors, SHAP explains those imperfect predictions.</li>
#     </ul>
#     <strong>App/API Implementation Plan</strong>
#     <ol>
#         <li><strong>Create Artifacts:</strong> Use <code>scripts/preprocess.py</code> to create <code>data/training_data_preprocessor_input.parquet</code> and <code>models/preprocessor.joblib</code>. Use <code>scripts/train_xgboost_quantile.py</code> to create <code>models/xgb_quantile_model.joblib</code>. Use <code>scripts/benchmark_shap.py test</code> to create <code>app/data/shap_background.joblib</code> and <code>app/data/shap_metadata.json</code> artifacts.</li>
#         <li><strong>During Application Startup:</strong> Load the preprocessor, quantile model, and SHAP background. Build the explainer once.</li>
#         <li><strong>At Inference Time:</strong> Map the user inputs to the preprocessor inputs. Predict all quantiles using the fitted preprocessor and model, postprocess them, and compute permutation SHAP for q50. Rank contributions by absolute value and select the five largest. Apply medical-cost inflation to predictions, comparison benchmarks, and the selected SHAP contributions.</li>
#     </ol>
#     API response and privacy requirements are defined in the <a href="../docs/specs/technical_specifications.md#api-contract">API Contract</a> and <a href="../docs/specs/technical_specifications.md#privacy-preserving-monitoring">Privacy-Preserving Monitoring</a> sections of the technical specifications.
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">SHAP Benchmarking</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <strong>Benchmarking Plan</strong><br>
#     <strong>Goal:</strong> Identify the lowest-latency combination of background size and permutation rounds that passes background validation and produces stable explanations.
#     <br><br>
#     <strong>Implementation:</strong> The notebook documents the evaluation plan and reviews the results. The single source of truth for the benchmarking code implementation is the executable <a href="../scripts/benchmark_shap.py"><code>scripts/benchmark_shap.py</code></a>. See the technical specification for the complete <a href="../docs/specs/technical_specifications.md#latency">latency definitions</a>.
#     <ul>
#         <li><strong>Latency requirement:</strong> For requests that include a SHAP explanation, P95 prediction request latency (server-side) must be less than one second under subsequent-call conditions on the target hardware. Measure first-call latency separately. Target end-to-end latency (user-perceived) is approximately three seconds.</li>
#         <li><strong>Core SHAP explanation latency:</strong> The benchmark measures one shared <code>calculate_shap_explanation(...)</code> call for one validation or test row at a time. This includes repeated masked predictions through the complete q50 callable: preprocessing, quantile prediction, inverse target transformation, quantile postprocessing, and q50 selection. It excludes the other server work, network transfer, and interface rendering.</li>
#         <li><strong>First-call and subsequent-call SHAP latency:</strong> For each candidate, build the explainer outside the timer and measure its first call separately. This is the first call for that explainer, not a full application cold start. Then measure the remaining rows individually and calculate p50, p90, and p95 from those subsequent calls.</li>
#         <li><strong>Background data validation:</strong> Compare the baseline (mean postprocessed q50) of each candidate background against the full weighted training data baseline. Accept a background only if the absolute relative difference is at most 10%.</li>
#         <li><strong>Preliminary screen (historical):</strong> Before the current Stage 1, an exploratory run tested background sizes <code>[50, 100, 200, 300]</code> with 3, 6, and 12 permutation rounds. Backgrounds with 200 rows or fewer failed the 10% representativeness gate. Additional rounds increased latency without meaningful stability gains. These findings motivated the refined Stage 1 grid. The results are stored as <code>models/shap_benchmark_stage1_initial_results.csv</code> and <code>models/shap_benchmark_stage1_initial_reference.csv</code>.</li>
#         <li><strong>Stage 1 candidate grid:</strong> Benchmark background sizes <code>[225, 250, 275, 300]</code> and SHAP evaluation budgets (<code>max_evals</code>) <code>[55, 110, 165]</code>, equal to 1, 2, and 3 permutation rounds. With 27 preprocessor input features, one permutation round uses <code>2 * 27 + 1 = 55</code> masks because SHAP evaluates one forward and one backward pass through a feature ordering plus the baseline mask.</li>
#         <li><strong>Reference:</strong> Compare candidates against a reference configuration with a larger background size (<code>500</code>) and higher evaluation budget (<code>max_evals=1,320</code>, or 24 permutation rounds).</li>
#         <li><strong>Explanation stability:</strong>
#             <ul>
#                 <li><strong>Top-five overlap (primary metric):</strong> Rank features by contribution size regardless of direction. For at least 90% of evaluation rows, require at least four of the candidate's top five features to also appear in the reference's top five.</li>
#                 <li><strong>Direction agreement:</strong> A matched reference contribution of at least \$25 must not change from increasing to decreasing the estimate, or vice versa.</li>
#                 <li><strong>Dollar difference:</strong> Use an initial tolerance of \$25 in 2023 dollars for the median absolute difference among matched top-five contributions.</li>
#             </ul>
#         </li>
#         <li><strong>Correctness checks:</strong> Require background validation to pass and additivity error to remain near zero.</li>
#         <li><strong>Stage 1 - Candidate Screening:</strong> Evaluate all 12 candidates on the same 20 validation rows. Mark candidates that fail background validation, are clearly too slow, or produce unstable explanations as unsuitable for Stage 2.</li>
#         <li><strong>Stage 2 - Shortlist Evaluation:</strong> Evaluate the three most promising candidates on the same 100 validation rows. Keep these rows separate from the Stage 1 and first-call rows.</li>
#         <li><strong>Final Test-Set Evaluation:</strong> Freeze the winning configuration from Stage 2. Evaluate it once on 100 test rows plus one separate first-call row. Use this final evaluation to confirm that explanation stability and correctness generalize. Afterward, measure prediction request latency (server-side) on the intended Hugging Face hardware.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load the Stage 1 results and display a decision table to shortlist Stage 2 candidates. To regenerate these results, run <code>python scripts/benchmark_shap.py stage1</code> from the project root.
# </div>

# %%
shap_stage_1_results = pd.read_csv(
    "../models/shap_benchmark_stage1_results.csv"
)

shap_stage_1_decision_table = (
    shap_stage_1_results
    .sort_values(
        ["explanation_stability_passed", "p95_subsequent_call_latency_s"],
        ascending=[False, True],
    )
    .assign(
        background_validation=lambda df: np.where(
            df["background_baseline_validation_passed"],
            "Pass",
            "Fail",
        ),
        explanation_stability_gate=lambda df: np.where(
            df["explanation_stability_passed"],
            "Pass",
            "Fail",
        ),
        p95_latency_screen=lambda df: np.where(
            df["p95_subsequent_call_latency_s"] < 1.0,
            "Pass",
            "Review",
        ),
    )
    .rename(columns={
        "background_size": "Background Rows",
        "permutation_rounds": "Permutation Rounds",
        "background_baseline_absolute_relative_difference": (
            "Background vs. Training Difference"
        ),
        "first_call_latency_s": "First-Call Latency",
        "p50_subsequent_call_latency_s": "P50 Latency",
        "p95_subsequent_call_latency_s": "P95 Latency",
        "share_rows_with_at_least_4_of_5_matches": "Top-5 Match Rate",
        "material_direction_reversal_count": "Direction Reversals",
        "median_matched_top_5_abs_delta_2023_usd": (
            "Median Contribution Difference"
        ),
        "background_validation": "Background Validation",
        "explanation_stability_gate": "Explanation Stability",
        "p95_latency_screen": "P95 < 1 s",
    })
    [[
        "Background Rows",
        "Permutation Rounds",
        "Background vs. Training Difference",
        "Background Validation",
        "First-Call Latency",
        "P50 Latency",
        "P95 Latency",
        "Top-5 Match Rate",
        "Direction Reversals",
        "Median Contribution Difference",
        "Explanation Stability",
        "P95 < 1 s",
    ]]
)

display(
    shap_stage_1_decision_table.style
    .pipe(add_table_caption, "SHAP Benchmarking Stage 1: Candidate Configurations (20 Validation Rows)")
    .format({
        "Background vs. Training Difference": "{:.1%}",
        "First-Call Latency": "{:.2f} s",
        "P50 Latency": "{:.2f} s",
        "P95 Latency": "{:.2f} s",
        "Top-5 Match Rate": "{:.0%}",
        "Direction Reversals": "{:.0f}",
        "Median Contribution Difference": DOLLAR + "{:,.2f}",
    })
    .background_gradient(
        cmap="RdYlGn_r",
        subset=["P95 Latency"],
    )
    .map(
        style_status_cells,
        subset=[
            "Background Validation",
            "Explanation Stability",
            "P95 < 1 s",
        ],
    )
    .hide()
)

# %% [markdown]
# <em>Note: P50 and P95 summarize subsequent SHAP explanation calls after the separately measured first call. They exclude other prediction-request work. All candidates passed the additivity check: the SHAP baseline plus all 27 feature contributions reproduced q50 to floating-point precision.</em>

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>Insights:</strong>
#     <ul>
#         <li>All 12 candidate SHAP configurations passed background validation, explanation stability, and the additivity check.</li>
#         <li>Every candidate matched at least four of the reference top-five features for all 20 validation rows, with no material direction reversals. Additional rounds reduced the median contribution difference but increased latency.</li>
#         <li><strong>Stage 2 Shortlist:</strong>
#             <ul>
#                 <li><code>225 background rows, 1 round</code>: the fastest configuration, with a P95 latency of 0.18 seconds.</li>
#                 <li><code>250 background rows, 1 round</code>: tests whether the smaller contribution differences and closer background baseline justify using a larger background and increasing P95 latency to 0.19 seconds.</li>
#                 <li><code>225 background rows, 2 rounds</code>: tests whether the even smaller contribution differences justifies adding a second permutation round and increasing P95 latency to 0.41 seconds.</li>
#             </ul>
#         </li>
#         <li>Stage 2 will compare these configurations on 100 separate validation rows.</li>
#     </ul>
# </div>
#

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load the Stage 2 results and display a decision table to select the production configuration. To regenerate these results, run <code>python scripts/benchmark_shap.py stage2</code> from the project root.
# </div>

# %%
shap_stage_2_results = pd.read_csv(
    "../models/shap_benchmark_stage2_results.csv"
)

shap_stage_2_decision_table = (
    shap_stage_2_results
    .sort_values(
        [
            "explanation_stability_passed",
            "p95_subsequent_call_latency_s",
        ],
        ascending=[False, True],
    )
    .assign(
        background_validation=lambda df: np.where(
            df["background_baseline_validation_passed"],
            "Pass",
            "Fail",
        ),
        explanation_stability_gate=lambda df: np.where(
            df["explanation_stability_passed"],
            "Pass",
            "Fail",
        ),
        p95_latency_screen=lambda df: np.where(
            df["p95_subsequent_call_latency_s"] < 1.0,
            "Pass",
            "Review",
        ),
    )
    .rename(columns={
        "background_size": "Background Rows",
        "permutation_rounds": "Permutation Rounds",
        "background_baseline_absolute_relative_difference": (
            "Background vs. Training Difference"
        ),
        "first_call_latency_s": "First-Call Latency",
        "p50_subsequent_call_latency_s": "P50 Latency",
        "p95_subsequent_call_latency_s": "P95 Latency",
        "share_rows_with_at_least_4_of_5_matches": "Top-5 Match Rate",
        "material_direction_reversal_count": "Direction Reversals",
        "median_matched_top_5_abs_delta_2023_usd": (
            "Median Contribution Difference"
        ),
        "background_validation": "Background Validation",
        "explanation_stability_gate": "Explanation Stability",
        "p95_latency_screen": "P95 < 1 s",
    })
    [[
        "Background Rows",
        "Permutation Rounds",
        "Background vs. Training Difference",
        "Background Validation",
        "First-Call Latency",
        "P50 Latency",
        "P95 Latency",
        "Top-5 Match Rate",
        "Direction Reversals",
        "Median Contribution Difference",
        "Explanation Stability",
        "P95 < 1 s",
    ]]
)

display(
    shap_stage_2_decision_table.style
    .pipe(add_table_caption, "SHAP Benchmarking Stage 2: Shortlisted Configurations (100 Validation Rows)")
    .format({
        "Background vs. Training Difference": "{:.1%}",
        "First-Call Latency": "{:.2f} s",
        "P50 Latency": "{:.2f} s",
        "P95 Latency": "{:.2f} s",
        "Top-5 Match Rate": "{:.0%}",
        "Direction Reversals": "{:.0f}",
        "Median Contribution Difference": DOLLAR + "{:,.2f}",
    })
    .background_gradient(
        cmap="RdYlGn_r",
        subset=["P95 Latency"],
    )
    .map(
        style_status_cells,
        subset=[
            "Background Validation",
            "Explanation Stability",
            "P95 < 1 s",
        ],
    )
    .hide()
)

# %% [markdown]
# <em>Note: P50 and P95 summarize subsequent SHAP explanation calls after the separately measured first call. They exclude other prediction-request work. All candidates passed the additivity check: the SHAP baseline plus all 27 feature contributions reproduced q50 to floating-point precision.</em>

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>Insights:</strong>
#     <ul>
#         <li><strong>Decision:</strong> <code>225 background rows, 1 permutation round</code> (<code>max_evals=55</code>).</li>
#         <li>All three shortlisted SHAP configurations passed background validation, explanation stability, and the additivity check.</li>
#         <li>The selected configuration was the fastest, with a P95 latency of 0.21 seconds. It matched at least four of the reference top-five features for 99 of 100 validation rows, had no material direction reversals, and had a median contribution difference of \$6.10.</li>
#         <li>Increasing the background to 250 rows produced the same 99% top-five match rate and reduced the median contribution difference by only \$0.22, while increasing P95 latency from 0.21 to 0.22 seconds. This small gain does not justify the larger background.</li>
#         <li>Using two rounds increased the match rate from 99% to 100% and reduced the median contribution difference by \$2.01, but approximately doubled P95 latency from 0.21 to 0.41 seconds. This does not justify the additional permutation round.</li>
#         <li>Next, confirm the selected configuration once on 100 held-out test rows.</li>
#     </ul>
# </div>
#
# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load the final test-set result for the fixed production configuration (225 background rows and 1 permutation round). To regenerate it, run <code>python scripts/benchmark_shap.py test</code> from the project root.
# </div>

# %%
shap_test_results = pd.read_csv(
    "../models/shap_benchmark_test_results.csv"
)

shap_test_evaluation_table = (
    shap_test_results
    .assign(
        background_validation=lambda df: np.where(
            df["background_baseline_validation_passed"],
            "Pass",
            "Fail",
        ),
        explanation_stability=lambda df: np.where(
            df["explanation_stability_passed"],
            "Pass",
            "Fail",
        ),
        additivity_check=lambda df: np.where(
            df["p95_additivity_abs_error_2023_usd"] <= 0.01,
            "Pass",
            "Fail",
        ),
        final_evaluation=lambda df: np.where(
            df["background_baseline_validation_passed"]
            & df["explanation_stability_passed"]
            & (df["p95_additivity_abs_error_2023_usd"] <= 0.01),
            "Pass",
            "Fail",
        ),
    )
    .rename(columns={
        "background_size": "Background Rows",
        "permutation_rounds": "Permutation Rounds",
        "background_baseline_absolute_relative_difference": (
            "Background vs. Training Difference"
        ),
        "first_call_latency_s": "First-Call Latency",
        "p50_subsequent_call_latency_s": "P50 Latency",
        "p95_subsequent_call_latency_s": "P95 Latency",
        "share_rows_with_at_least_4_of_5_matches": "Top-5 Match Rate",
        "material_direction_reversal_count": "Direction Reversals",
        "median_matched_top_5_abs_delta_2023_usd": (
            "Median Contribution Difference"
        ),
        "background_validation": "Background Validation",
        "explanation_stability": "Explanation Stability",
        "additivity_check": "Additivity Check",
        "final_evaluation": "Final Evaluation",
    })
    [[
        "Background Rows",
        "Permutation Rounds",
        "Background vs. Training Difference",
        "Background Validation",
        "First-Call Latency",
        "P50 Latency",
        "P95 Latency",
        "Top-5 Match Rate",
        "Direction Reversals",
        "Median Contribution Difference",
        "Explanation Stability",
        "Additivity Check",
        "Final Evaluation",
    ]]
)

display(
    shap_test_evaluation_table.style
    .pipe(add_table_caption, "SHAP Benchmarking: Final Configuration Evaluation (100 Test Rows)")
    .format({
        "Background vs. Training Difference": "{:.1%}",
        "First-Call Latency": "{:.2f} s",
        "P50 Latency": "{:.2f} s",
        "P95 Latency": "{:.2f} s",
        "Top-5 Match Rate": "{:.0%}",
        "Direction Reversals": "{:.0f}",
        "Median Contribution Difference": DOLLAR + "{:,.2f}",
    })
    .map(
        style_status_cells,
        subset=[
            "Background Validation",
            "Explanation Stability",
            "Additivity Check",
            "Final Evaluation",
        ],
    )
    .hide()
)

# %% [markdown]
# <em>Note: P50 and P95 summarize subsequent SHAP explanation calls after the separately measured first call. They exclude other prediction-request work and do not replace complete request-latency measurement on the target Hugging Face hardware.</em>

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>Insights:</strong>
#     <ul>
#         <li><strong>Final evaluation:</strong> The selected configuration passed background validation, explanation stability, and the additivity check on 100 held-out test rows.</li>
#         <li>All 100 rows matched at least four of the reference top-five features. There were no material direction reversals, and the median contribution difference was \$6.47.</li>
#         <li>Core SHAP explanation latency was 0.17 seconds at P50 and 0.20 seconds at P95, consistent with the 0.21-second P95 measured on the Stage 2 validation rows.</li>
#         <li>The remaining latency check is to measure the complete prediction request on the target Hugging Face hardware.</li>
#     </ul>
# </div>
#

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">SHAP Explainer Setup</h2>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Load the saved artifacts and build the selected SHAP explainer.
# </div>

# %%
# SHAP uses the same ordered input features as the preprocessing pipeline.
SHAP_INPUT_FEATURES = (
    PIPELINE_NUMERICAL_FEATURES
    + PIPELINE_NOMINAL_FEATURES
    + PIPELINE_BINARY_FEATURES
)

preprocessor = load_model("../models/preprocessor.joblib", verbose=False)
xgb_quantile_model = load_model("../models/xgb_quantile_model.joblib", verbose=False)
predictor = CostPredictor(preprocessor, xgb_quantile_model, SHAP_INPUT_FEATURES)

# %%
# Load the selected SHAP configuration and background data.
shap_background = load_model(SHAP_BACKGROUND_PATH, verbose=False)
shap_metadata = load_metrics(SHAP_METADATA_PATH, verbose=False)

if len(shap_background) != shap_metadata["background_sample"]["rows"]:
    raise ValueError("Production SHAP background row count does not match its metadata.")
if not shap_metadata["final_test_evaluation"]["passed"]:
    raise ValueError("Production SHAP background did not pass final test set evaluation.")

explainer = build_shap_explainer(predictor, shap_background, random_state=RANDOM_STATE)

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Local Prediction Explanation</h2>
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Calculate a SHAP explanation for one example test row.
# </div>

# %%
X_test_preprocessor_input = pd.read_parquet(
    TEST_PREPROCESSOR_INPUT_DATA_PATH,
    columns=SHAP_INPUT_FEATURES,
)

example_idx = 0
X_test_example = X_test_preprocessor_input.iloc[[example_idx]]
shap_explanation = calculate_shap_explanation(
    explainer,
    X_test_example,
    max_evals=shap_metadata["explainer_contract"]["max_evals"],
    random_state=RANDOM_STATE,
)

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Explanation summary (for single row).
# </div>

# %%
baseline = shap_explanation.base_values[0]
example_prediction = predictor.predict_median_cost(X_test_example)[0]
example_actual = y_test.loc[X_test_example.index[0]]
example_shap_sum = shap_explanation.values[0].sum()

example_shap_result = pd.DataFrame({
    "Metric": [
        "Predicted median cost",
        "Baseline",
        "Feature contribution sum",
        "Baseline + SHAP sum",
        "Additivity error",
        "Actual cost",
    ],
    "Value": [
        example_prediction,
        baseline,
        example_shap_sum,
        baseline + example_shap_sum,
        abs(example_prediction - (baseline + example_shap_sum)),
        example_actual,
    ],
})

display(
    example_shap_result.style
    .pipe(add_table_caption, f"SHAP Explanation Summary (Test Row {example_idx})")
    .format({"Value": lambda value: f"{'-' if value < 0 else ''}${abs(value):,.2f}"})
    .hide()
)
# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Interpretation:</b>
#     <ul>
#         <li><strong>For non-technical stakeholders:</strong> The explanation uses \$332 as its comparison point. This is the average of the model’s predicted median costs across a representative group of U.S. adults. This person’s inputs moved the model estimate down by \$250, resulting in a predicted median cost of \$82.</li>
#         <li><strong>For end users:</strong> Your estimate is \$82, which is \$250 below the Medical Cost Planner&rsquo;s average estimate of \$332 for U.S. adults. <br><small>Note: This comparison amount is based on estimates for a representative group of U.S. adults.</small></li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Contribution breakdown by feature (for single row).
# </div>

# %%
def format_shap_input(feature, value):
    """Return one preprocessor input value in a readable format."""
    if pd.isna(value):
        return "Missing"

    category_labels = CATEGORY_LABELS_EDA.get(feature)
    if category_labels is not None:
        try:
            category_key = int(value)
        except (TypeError, ValueError):
            category_key = value
        value = category_labels.get(category_key, value)

    if isinstance(value, (int, float, np.integer, np.floating)):
        if np.isclose(value, round(value)):
            return f"{value:,.0f}"
        return f"{value:,.1f}"
    return value


example_row = X_test_example.iloc[0]
example_shap_feature_values = pd.DataFrame({
    "Feature": [
        DISPLAY_LABELS.get(feature, feature)
        for feature in SHAP_INPUT_FEATURES
    ],
    "Input Value": [
        format_shap_input(feature, example_row[feature])
        for feature in SHAP_INPUT_FEATURES
    ],
    "SHAP Contribution (2023 USD)": shap_explanation.values[0],
}).sort_values(
    "SHAP Contribution (2023 USD)",
    key=lambda values: values.abs(),
    ascending=False,
)

display(
    example_shap_feature_values.style
    .pipe(
        add_table_caption,
        f"SHAP Contribution Breakdown by Feature (Test Row {example_idx})",
    )
    .format({
        "SHAP Contribution (2023 USD)": lambda value: f"{'-' if value < 0 else ''}${abs(value):,.1f}",
    })
    .hide()
)

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Interpretation:</b>
#     <ul>
#         <li><strong>Education (-\$135):</strong> The answer &ldquo;No Degree&rdquo; moved the plan-around estimate down.</li>
#         <li><strong>Insurance (-\$97):</strong> The answer &ldquo;Public Only&rdquo; moved the estimate down.</li>
#         <li><strong>Usual Source of Care (-\$82):</strong> The answer &ldquo;No&rdquo; moved the estimate down.</li>
#         <li><strong>Age (+\$51):</strong> The entered age of 70 moved the estimate up.</li>
#         <li><strong>High Cholesterol (+\$43):</strong> The answer &ldquo;Yes&rdquo; moved the estimate up.</li>
#     </ul>
#     <em>Note: These are local contributions relative to the SHAP background and depend on the person's other answers. They are not comparisons with specific alternative answers. They explain predicted, not actual, costs and should not be interpreted causally. For example, they do not show how changing public to private insurance or stopping to smoke would change a person's costs.</em>
# </div>

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 id="test-set-prediction-example" style="margin:0px">Test-Set Prediction Example</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Use a fixed test-set case for the README and presentation example: a high cost profile (69 years, arthritis). Its high predicted q90 triggers the underbudgeting-risk planning note. Adjust dollar amounts using the latest medical inflation factor persisted in <a href="../app/data/medical_inflation.json"><code>app/data/medical_inflation.json</code></a>.
# </div>

# %%
PREDICTION_EXAMPLE_ID = "2817769101"  # 69-year-old with arthritis, high blood pressure, and high predicted q90
output_input = X_test_preprocessor_input.loc[[PREDICTION_EXAMPLE_ID]]
output_row = output_input.iloc[0]
output_quantiles_2023 = pd.Series(
    predictor.predict_quantiles(output_input)[0],
    index=["q25", "q50", "q75", "q90"],
)
output_shap = calculate_shap_explanation(
    explainer,
    output_input,
    max_evals=shap_metadata["explainer_contract"]["max_evals"],
    random_state=RANDOM_STATE,
)

output_inflation = load_metrics(
    "../app/data/medical_inflation.json", verbose=False,
)
output_factor = output_inflation["medical_cost_inflation_factor"]
output_price_column = f"{output_inflation['target_period']} USD"
output_quantiles = output_quantiles_2023 * output_factor
output_condition_count = int(
    output_row[MedicalFeatureDeriver.CHRONIC_CONDITION_FEATURES].sum()
)
output_notice_metadata = load_metrics(
    "../app/data/prediction_metadata.json", verbose=False,
)
output_notice_flags = {
    "UNDERBUDGETING_RISK": bool(
        output_quantiles_2023["q90"] >= output_notice_metadata[
            "high_predicted_uncertainty"
        ]["cutoff_2023_dollars"]
        or output_row["MNHLTH31"] == 5
        or output_row["POVCAT23"] == 3
        or output_row["HIDEG"] == 6
    ),
}
print(
    f"Test case {PREDICTION_EXAMPLE_ID}: {int(output_row['AGE23X'])} years, "
    f"{output_condition_count} chronic conditions."
)

output_estimates = pd.DataFrame({
    "Estimate": ["Plan around", "Typical range", "Safety cushion"],
    output_price_column: [
        f"{DOLLAR}{output_quantiles['q50']:,.0f}",
        f"{DOLLAR}{output_quantiles['q25']:,.0f}–{DOLLAR}{output_quantiles['q75']:,.0f}",
        f"{DOLLAR}{output_quantiles['q90']:,.0f}",
    ],
})
display(
    output_estimates.style
    .pipe(add_table_caption, "Test-Set Prediction Example")
    .hide()
)
print("Planning note triggers:", ", ".join(
    flag for flag, triggered in output_notice_flags.items() if triggered
))

# %% [markdown]
# Plan around gives you an estimate of your typical costs. The typical range shows how much those costs usually vary. The safety cushion helps you budget for a higher-cost year. Costs can still be higher.

# %%
output_shap_table = pd.DataFrame({
    "Feature": [DISPLAY_LABELS.get(feature, feature) for feature in SHAP_INPUT_FEATURES],
    "Input Value": [
        format_shap_input(feature, output_row[feature])
        for feature in SHAP_INPUT_FEATURES
    ],
    output_price_column: output_shap.values[0] * output_factor,
}).sort_values(output_price_column, key=lambda values: values.abs(), ascending=False).head(5)
display(
    output_shap_table.style
    .pipe(add_table_caption, "Which Answers Shaped the Plan-Around Estimate?")
    .format({
        output_price_column: lambda value: f"{'-' if value < 0 else '+'}{DOLLAR}{abs(value):,.0f}",
    })
    .hide()
)

# %%
output_benchmarks = load_metrics(
    "../app/data/cost_benchmarks.json", verbose=False,
)
output_age_group = str(pd.cut(
    [output_row["AGE23X"]], bins=age_bins, labels=age_labels, right=False,
)[0])
output_age_benchmark = next(
    group["median_cost"]
    for group in output_benchmarks["age_groups"]
    if group["label"] == output_age_group
)
output_comparisons = pd.DataFrame({
    "Comparison": [
        "Your plan-around estimate", "U.S. adult median",
        f"Age {output_age_group} median",
    ],
    output_price_column: [
        output_quantiles["q50"],
        output_benchmarks["national"]["median_cost"] * output_factor,
        output_age_benchmark * output_factor,
    ],
})
display(
    output_comparisons.style
    .pipe(add_table_caption, "How You Compare to Others")
    .format({output_price_column: "${:,.0f}"})
    .hide()
)

# %% [markdown]
# <div style="background-color:#3d7ab3; color:white; padding:12px; border-radius:6px;">
#     <h2 style="margin:0px">Feature Importance</h2>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Feature importance will be evaluated with two complementary approaches:
#     <ul>
#         <li><strong>SHAP feature importance</strong> ranks the 27 preprocessor input features by their mean absolute SHAP contribution across predictions (survey-weighted). It shows which interpretable inputs have the largest average impact on the postprocessed q50 prediction, measured in 2023 dollars.</li>
#         <li><strong>XGBoost native feature importance</strong> ranks the 40 model-ready features primarily by their share of <code>total_gain</code>. It shows how much each feature reduced the training objective across the joint q25, q50, q75, and q90 estimator. It is not q50-specific and is not measured in dollars.</li>
#     </ul>
#     The rankings are not directly comparable because they use different features, outputs, units, and data stages. Neither approach is causal or measures a feature's true effect on medical costs. Instead, they provide complementary views: SHAP shows which features contribute most to the model's q50 predictions, while native importance shows what the model used during training. Agreement strengthens confidence that the model relies on plausible signals. Differences identify features, transformations, derived features, or correlations that need closer review.
# </div>

# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">SHAP</h3>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ SHAP feature importance is examined with four complementary plots:
#     <ul>
#         <li><strong>Overall Feature Importance (Bar Plot):</strong> Shows which features matter most overall by ranking their mean absolute SHAP contributions (survey-weighted). It shows typical contribution size, not whether a feature usually moves estimates up or down.</li>
#         <li><strong>Contribution Distributions (Beeswarm Plot):</strong> Shows whether features move estimates up or down and how much their contributions vary across people. For categorical features, it doesn't show which category produced each contribution.</li>
#         <li><strong>Contributions by Category (Interval Plot):</strong> Shows contribution for each category (median and percentile ranges) of unordered categorical features (survey-weighted). This reveals which categories move estimates up or down and how much contributions vary within each category.</li>
#         <li><strong>Contributions Across Ordered Values (Dependence and Interval Plots):</strong> Zooms in on the highest-ranked numerical or ordinal features (Age, Family Income, Family Size). It shows how contributions change across their values, revealing gradients, nonlinear patterns, and plateaus that the broader beeswarm plot cannot show precisely.</li>
#     </ul>
#     <code>scripts/audit_shap_feature_importance.py</code> calculates SHAP contributions on the test set and saves row-level contributions to <code>models/shap_test_contributions.parquet</code> and the survey-weighted feature-importance ranking to <code>models/shap_feature_importance_test.csv</code>. Both files are included in the repository, so this notebook can create the plots below without rerunning the full audit.
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Overall Feature Importance: Table</strong><br>
#     📌 Load the SHAP feature importances from the test set and display a table of all 27 features.
# </div>

# %%
# Load SHAP feature importances from .csv into a DataFrame
shap_feature_importance_test = pd.read_csv(
    "../models/shap_feature_importance_test.csv"
)
shap_feature_importance_test = (
    shap_feature_importance_test
    .rename(columns={
        "rank": "Rank",
        "feature": "Feature Code",
        "feature_label": "Feature",
        "mean_absolute_contribution_2023_usd": (
            "Mean Absolute Contribution"
        ),
        "share_of_total_importance": "Share of Total Importance",
    })
    [[
        "Rank",
        "Feature Code",
        "Feature",
        "Mean Absolute Contribution",
        "Share of Total Importance",
    ]]
)

# Display table of SHAP feature importance for all 27 preprocessor input features
display(
    shap_feature_importance_test
    .drop(columns="Feature Code")
    .style
    .pipe(
        add_table_caption,
        "SHAP Feature Importance (Test Set)",
    )
    .format({
        "Mean Absolute Contribution": "${:,.2f}",
        "Share of Total Importance": "{:.1%}",
    })
    .hide()
)

# %% [markdown]
# <em>Note: Mean absolute contributions are averaged across test rows using MEPS survey weights and shown in 2023 USD.</em>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Overall Feature Importance: Bar Plot</strong><br>
#     📌 Create a bar chart of the top 15 features on the test set.
# </div>

# %%
shap_top_15 = shap_feature_importance_test.head(15).sort_values(
    "Mean Absolute Contribution"
)
top_15_importance_share = shap_top_15[
    "Share of Total Importance"
].sum()

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(
    shap_top_15["Feature"],
    shap_top_15["Mean Absolute Contribution"],
    color=POP_COLOR,
)
ax.bar_label(
    bars,
    labels=[
        f"${contribution:,.0f} ({share:.1%})"
        for contribution, share in zip(
            shap_top_15["Mean Absolute Contribution"],
            shap_top_15["Share of Total Importance"],
        )
    ],
    padding=4,
    fontsize=9,
)
ax.set_xlim(
    0,
    shap_top_15["Mean Absolute Contribution"].max() * 1.20,
)
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, _: f"${value:,.0f}")
)
ax.set_title(
    "SHAP Feature Importance: Top 15 Features (Test Set)",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax.text(
    0.5,
    0.99,
    f"Top 15 share of total importance: {top_15_importance_share:.1%}",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    fontweight="normal",
)
ax.set_xlabel("Mean Absolute Contribution")
ax.set_ylabel("")
ax.grid(axis="x", alpha=0.20)
ax.set_axisbelow(True)
sns.despine(ax=ax, left=True)

fig.text(
    0.01,
    0.01,
    (
        "Note: Test-set mean absolute contributions use MEPS survey weights and 2023 USD. Percentages show each feature's share of total importance\n"
        "across all 27 features."
    ),
    ha="left",
    va="bottom",
    fontsize=9,
    style="italic",
    color="#4A4A4A",
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(
    "../figures/evaluation/shap_feature_importance.png",
    bbox_inches="tight",
    dpi=200,
)
plt.show()

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul style="margin-top:10px; margin-bottom:8px">
#         <li><strong>The model draws on four types of information:</strong>
#             <ul>
#                 <li><strong>Medical need (7 features; 30.5% of total importance):</strong> Joint Pain, High Cholesterol, Walking Limitation, High Blood Pressure, Arthritis, Cancer, and Asthma.</li>
#                 <li><strong>Demographic (4 features; 26.0% of total importance):</strong> Family Size, Sex, Age, and Marital Status.</li>
#                 <li><strong>Healthcare access (2 features; 18.3% of total importance):</strong> Insurance and Usual Source of Care.</li>
#                 <li><strong>Socioeconomic (2 features; 17.7% of total importance):</strong> Family Income and Education.</li>
#             </ul>
#         </li>
#         <li><strong>Importance is concentrated but not dominated by one feature:</strong> The top five features account for 46% of total importance, while the top 15 account for 93%. Insurance ranks first at 12.3%, followed by Family Income at 10.3%, but the model still distributes importance across many inputs.</li>
#         <li><strong>Age remains important and ranks fourth:</strong> This analysis explains median (q50) out-of-pocket costs after accounting for health conditions, limitations, insurance, and other features that capture part of the age-related signal. MEPS also top-codes age at 85, so the model cannot distinguish among people aged 85 and older. Age importance could differ for mean costs or upper quantiles, where rare high-cost cases have more influence.</li>
#         <li><strong>SHAP broadly agrees with EDA but adds model context:</strong>
#             <ul>
#                 <li>EDA correlations describe one-feature-at-a-time relationships with actual out-of-pocket costs. SHAP importance describes how the fitted model combines features to predict median out-of-pocket costs. Agreement supports model plausibility, while differences highlight nonlinear effects, interactions, shared information, or model limitations.</li>
#                 <li>Across the 20 features included in both analyses, absolute correlation strength and SHAP importance show strong rank agreement (Spearman's ρ = 0.82). Joint Pain, Usual Source of Care, and Walking Limitation have similar relative importance.</li>
#                 <li>Family Size and Sex become more important in the model, while Arthritis becomes less important, suggesting nonlinear effects or information shared with other features.</li>
#                 <li>Mental Health, ADL Help, IADL Help, Stroke, and Smoking show weak relationships in both analyses. Their low SHAP importance therefore mirrors weak observed relationships with actual out-of-pocket costs.</li>
#             </ul>
#         </li>
#         <li><strong>SHAP bar plot shows size, not direction:</strong> The bars show the average size of each feature's contribution, not whether it moves estimates up or down. The contribution distribution plot below shows direction and variation across people.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Contribution Distributions: Beeswarm Plot</strong><br>
#     📌 Create a contribution distribution plot for the top 15 features. Because the beeswarm plot does not accept survey weights, use weighted bootstrap sampling with replacement so the displayed dot density approximates the U.S. adult population represented by MEPS.
# </div>

# %%
# Create a sample of the test set that is representative for the population by using the same weighted bootstrap approach as in the EDA notebook.
SHAP_BEESWARM_SAMPLE_N = 5000
shap_test_contributions = pd.read_parquet(
    "../models/shap_test_contributions.parquet"
)
shap_beeswarm_sample = shap_test_contributions.sample(
    n=SHAP_BEESWARM_SAMPLE_N,
    weights=WEIGHT_COLUMN,
    replace=True,
    random_state=RANDOM_STATE,
)

# Keep the exact top 15 features from the global SHAP importance table.
shap_top_feature_names = (
    shap_feature_importance_test.head(15)["Feature Code"].tolist()
)
shap_top_feature_labels = (
    shap_feature_importance_test.head(15)["Feature"].tolist()
)

# Align the corresponding test inputs used only to color the plotted dots.
shap_beeswarm_feature_values = X_test_preprocessor_input.loc[
    shap_beeswarm_sample.index,
    shap_top_feature_names,
].copy()

# Keep unordered categories neutral instead of implying a low-to-high order.
shap_beeswarm_neutral_features = PIPELINE_NOMINAL_FEATURES + [
    "EMPST31_GRP"
]
for feature in shap_beeswarm_neutral_features:
    if feature in shap_beeswarm_feature_values:
        shap_beeswarm_feature_values[feature] = (
            shap_beeswarm_feature_values[feature].astype("category")
        )

# Plot-only mapping: blue for Male and red for Female.
if "SEX" in shap_beeswarm_feature_values:
    shap_beeswarm_feature_values["SEX"] = (
        1 - shap_beeswarm_feature_values["SEX"]
    )

shap_beeswarm_explanation = shap.Explanation(
    values=shap_beeswarm_sample[shap_top_feature_names].to_numpy(),
    data=shap_beeswarm_feature_values,
    feature_names=shap_top_feature_labels,
)

# Create beeswarm plot
fig, ax = plt.subplots(figsize=(10, 7))

# Make SHAP's dot jitter reproducible without changing NumPy's global random state.
numpy_random_state = np.random.get_state()
np.random.seed(RANDOM_STATE)
try:
    shap.plots.beeswarm(
        shap_beeswarm_explanation,
        max_display=15,
        order=np.arange(len(shap_top_feature_names)),
        color=shap.plots.colors.red_blue,
        alpha=0.45,
        s=12,
        color_bar=False,
        group_remaining_features=False,
        plot_size=None,
        ax=ax,
        show=False,
    )
finally:
    np.random.set_state(numpy_random_state)


ax.set_title(
    "SHAP Contribution Distributions: Top 15 Features (Test Set)",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("SHAP Contribution to Predicted Median Cost", labelpad=10)
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(
        lambda value, _: (
            f"−${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"
        )
    )
)
ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)
ax.tick_params(axis="y", pad=-8)

fig.text(
    0.01,
    0.01,
    (
        "Note: Dots are test rows sampled with replacement using MEPS survey weights. Contributions are in 2023 USD. Color shows input values: blue to red\n"
        "means lower to higher, No to Yes, or Male to Female; unordered categories and missing inputs are gray."
    ),
    ha="left",
    va="bottom",
    fontsize=9,
    style="italic",
    color="#4A4A4A",
)
fig.tight_layout(rect=(0, 0.06, 1, 0.99))
fig.savefig(
    "../figures/evaluation/shap_contribution_distributions.png",
    bbox_inches="tight",
    dpi=200,
)
plt.show()

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul style="margin-top:10px; margin-bottom:8px">
#         <li><strong>Contribution direction and size vary across people:</strong> The same feature can move predicted median costs up for some people and down for others. The wide spreads show that a feature's contribution can also be much larger for some people than for others, depending on the feature value and the other features.</li>
#         <li><strong>Directional patterns by feature group:</strong>
#             <ul>
#                 <li><strong>Medical need:</strong> Conditions and limitations generally move estimates up when present and down when absent.</li>
#                 <li><strong>Demographic:</strong> Older ages, Female, and smaller families move estimates up. Younger ages, Male, and larger families move them down.</li>
#                 <li><strong>Socioeconomic:</strong> Lower family income tends to move estimates down, middle income usually moves estimates down but closer to zero, and high income moves estimates up.</li>
#                 <li><strong>Healthcare access:</strong> Having a usual source of care moves estimates up, while not having one moves them down.</li>
#             </ul>
#         </li>
#         <li><strong>Unordered categories need a closer look:</strong> Insurance has substantial contributions in both directions, but its gray dots do not reveal which insurance category produced each one. Education and Marital Status have the same limitation. The next plot separates the categories.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Contributions by Category: Interval Plot</strong><br>
#     📌 Compare SHAP contributions for Insurance, Education, and Marital Status. Show the median and percentile ranges for each category (survey-weighted) so contribution direction and variation are easy to compare.
# </div>

# %%
# Summarize categorical SHAP contribution distributions with exact survey weights.
SHAP_CATEGORICAL_FEATURES = ["INSCOV23", "HIDEG", "MARRY31X_GRP"]
SHAP_CATEGORICAL_QUANTILES = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
shap_total_test_weight = shap_test_contributions[WEIGHT_COLUMN].sum()

shap_categorical_summary_rows = []
for feature in SHAP_CATEGORICAL_FEATURES:
    category_labels = (
        X_test_preprocessor_input[feature]
        .map(CATEGORY_LABELS_EDA[feature])
        .fillna("Missing")
    )
    category_order = [
        category
        for category in CATEGORY_LABELS_EDA[feature].values()
        if category_labels.eq(category).any()
    ]
    if category_labels.eq("Missing").any():
        category_order.append("Missing")

    for category in category_order:
        category_mask = category_labels.eq(category)
        contribution_quantiles = weighted_quantile(
            shap_test_contributions.loc[category_mask, feature],
            shap_test_contributions.loc[category_mask, WEIGHT_COLUMN],
            SHAP_CATEGORICAL_QUANTILES,
        )
        shap_categorical_summary_rows.append({
            "Feature": feature,
            "Category": category,
            "Population Share": (
                shap_test_contributions.loc[
                    category_mask,
                    WEIGHT_COLUMN,
                ].sum()
                / shap_total_test_weight
            ),
            "P10": contribution_quantiles[0],
            "P25": contribution_quantiles[1],
            "Median": contribution_quantiles[2],
            "P75": contribution_quantiles[3],
            "P90": contribution_quantiles[4],
        })

shap_categorical_summary = pd.DataFrame(shap_categorical_summary_rows)

category_counts = [
    shap_categorical_summary["Feature"].eq(feature).sum()
    for feature in SHAP_CATEGORICAL_FEATURES
]
fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(10, 8),
    sharex=True,
    gridspec_kw={"height_ratios": category_counts},
)
shap_currency_formatter = plt.FuncFormatter(
    lambda value, _: (
        f"−${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"
    )
)

for ax, feature in zip(axes, SHAP_CATEGORICAL_FEATURES):
    feature_summary = (
        shap_categorical_summary
        .loc[shap_categorical_summary["Feature"].eq(feature)]
        .reset_index(drop=True)
    )
    category_positions = np.arange(len(feature_summary))

    ax.hlines(
        category_positions,
        feature_summary["P10"],
        feature_summary["P90"],
        color="#AEB8C2",
        linewidth=2,
    )
    ax.hlines(
        category_positions,
        feature_summary["P25"],
        feature_summary["P75"],
        color=POP_COLOR,
        linewidth=6,
    )
    ax.scatter(
        feature_summary["Median"],
        category_positions,
        color=POP_COLOR,
        edgecolor="white",
        linewidth=0.8,
        s=45,
        zorder=3,
    )
    ax.axvline(0, color="#4A4A4A", linewidth=1)
    category_tick_labels = [
        f"{category} ({population_share:.0%})"
        for category, population_share in zip(
            feature_summary["Category"],
            feature_summary["Population Share"],
        )
    ]
    ax.set_yticks(category_positions, category_tick_labels)
    ax.set_ylim(len(feature_summary) - 0.5, -0.5)
    ax.set_title(
        DISPLAY_LABELS[feature],
        loc="left",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelbottom=True)
    ax.xaxis.set_major_formatter(shap_currency_formatter)

axes[-1].set_xlabel(
    "SHAP Contribution to Predicted Median Cost",
    labelpad=10,
)
fig.suptitle(
    "SHAP Contributions by Category (Test Set)",
    fontsize=13,
    fontweight="bold",
    x=0.5,
    y=0.99,
)
fig.text(
    0.01,
    0.01,
    (
        "Note: Dots show survey-weighted medians, blue bars the 25th–75th percentiles, and gray lines the 10th–90th. Values are in 2023 USD.\n"
        "Percentages show weighted population shares."
    ),
    ha="left",
    va="bottom",
    fontsize=9,
    style="italic",
    color="#4A4A4A",
)
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.8)
fig.savefig(
    "../figures/evaluation/shap_categorical_contributions.png",
    bbox_inches="tight",
    dpi=200,
)
plt.show()

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul style="margin-top:10px; margin-bottom:8px">
#         <li><strong>Insurance contributions vary by coverage:</strong> Among test respondents, "Any Private" typically moved the estimate by +\$66, "Public Only" moved it by -\$142, and "Uninsured" moved it by -\$82 (survey-weighted medians). In this test set, the insurance contribution was positive for everyone in "Any Private" and negative for everyone in "Public Only" or "Uninsured".</li>
#         <li><strong>Higher education generally moves estimates up:</strong> No Degree, GED, and HS Diploma generally move estimates down, while Bachelor's, Master's, and Doctorate generally move them up. The pattern is not perfectly ordered, with Master's showing the largest positive median contribution.</li>
#         <li><strong>Marital Status plays a smaller role:</strong> Married, Widowed, and Divorced move estimates slightly up, Never Married moves them down, and Separated is centered near zero.</li>
#         <li><strong>Possible explanation:</strong> Positive contributions from higher family income, higher education, private insurance, and a usual source of care broadly match the EDA patterns. Greater access to care and insurance cost sharing may play a role.</li>
#         <li><strong>Contribution size varies within categories:</strong> The percentile ranges show that people in the same category can have different contributions, depending on their other feature inputs.</li>
#         <li><strong>Sparse categories:</strong> Interpret results for Separated (1%), Doctorate (3%), GED (4%), and Missing Education (1%) cautiously.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Contributions Across Ordered Values: Dependence and Interval Plots</strong><br>
#     📌 Zoom in on features with ordered values (numerical and ordinal). Use a dependence plot for numerical features (Age) and an interval plot for ordinal features (Family Income, Family Size) to show how SHAP contributions change across ordered values.
# </div>

# %%
# Calculate a five-year rolling weighted median for the Age dependence plot.
age_values = X_test_preprocessor_input["AGE23X"]
age_trend_rows = []
for age in range(int(age_values.min()), int(age_values.max()) + 1):
    age_window = age_values.between(age - 2, age + 2)
    age_trend_rows.append({
        "Age": age,
        "Median": weighted_quantile(
            shap_test_contributions.loc[age_window, "AGE23X"],
            shap_test_contributions.loc[age_window, WEIGHT_COLUMN],
            0.50,
        ),
    })
age_trend = pd.DataFrame(age_trend_rows)

# Summarize the ordered Family Income and Family Size contributions.
shap_ordered_summary_rows = []
for income_value, income_label in CATEGORY_LABELS_EDA["POVCAT23"].items():
    income_mask = X_test_preprocessor_input["POVCAT23"].eq(income_value)
    income_quantiles = weighted_quantile(
        shap_test_contributions.loc[income_mask, "POVCAT23"],
        shap_test_contributions.loc[income_mask, WEIGHT_COLUMN],
        SHAP_CATEGORICAL_QUANTILES,
    )
    shap_ordered_summary_rows.append({
        "Feature": "POVCAT23",
        "Value": income_label,
        "Population Share": (
            shap_test_contributions.loc[
                income_mask,
                WEIGHT_COLUMN,
            ].sum()
            / shap_total_test_weight
        ),
        "P10": income_quantiles[0],
        "P25": income_quantiles[1],
        "Median": income_quantiles[2],
        "P75": income_quantiles[3],
        "P90": income_quantiles[4],
    })

family_size_groups = [
    (str(family_size), X_test_preprocessor_input["FAMSZE23"].eq(family_size))
    for family_size in range(1, 6)
]
family_size_groups.append(("6+", X_test_preprocessor_input["FAMSZE23"].ge(6)))
for family_size_label, family_size_mask in family_size_groups:
    family_size_quantiles = weighted_quantile(
        shap_test_contributions.loc[family_size_mask, "FAMSZE23"],
        shap_test_contributions.loc[family_size_mask, WEIGHT_COLUMN],
        SHAP_CATEGORICAL_QUANTILES,
    )
    shap_ordered_summary_rows.append({
        "Feature": "FAMSZE23",
        "Value": family_size_label,
        "Population Share": (
            shap_test_contributions.loc[
                family_size_mask,
                WEIGHT_COLUMN,
            ].sum()
            / shap_total_test_weight
        ),
        "P10": family_size_quantiles[0],
        "P25": family_size_quantiles[1],
        "Median": family_size_quantiles[2],
        "P75": family_size_quantiles[3],
        "P90": family_size_quantiles[4],
    })

shap_ordered_summary = pd.DataFrame(shap_ordered_summary_rows)

# Create one figure with a wide Age panel above two compact interval plots.
fig = plt.figure(figsize=(12, 9))
grid = fig.add_gridspec(
    nrows=2,
    ncols=2,
    height_ratios=[1.2, 1],
    hspace=0.30,
    wspace=0.20,
)
age_ax = fig.add_subplot(grid[0, :])
income_ax = fig.add_subplot(grid[1, 0], sharey=age_ax)
family_size_ax = fig.add_subplot(grid[1, 1], sharey=age_ax)

# Plot weighted-bootstrap test rows for Age without changing NumPy's global state.
age_plot_rng = np.random.default_rng(RANDOM_STATE)
age_plot_values = X_test_preprocessor_input.loc[
    shap_beeswarm_sample.index,
    "AGE23X",
].to_numpy()
age_plot_jitter = age_plot_rng.uniform(-0.20, 0.20, len(age_plot_values))
age_ax.scatter(
    age_plot_values + age_plot_jitter,
    shap_beeswarm_sample["AGE23X"],
    color=POP_COLOR,
    alpha=0.15,
    edgecolors="none",
    s=12,
    rasterized=True,
)
age_ax.plot(
    age_trend["Age"],
    age_trend["Median"],
    color=POP_COLOR,
    linewidth=2.5,
)
age_ax.set_xlim(age_values.min() - 1, age_values.max() + 1)
age_ticks = [18, 25, 35, 45, 55, 65, 75, 85]
age_ax.set_xticks(age_ticks, [*map(str, age_ticks[:-1]), "85+"])

age_ax.set_title("Age", loc="left", fontsize=11, fontweight="bold", pad=10)


def plot_ordered_shap_intervals(ax, feature, title):
    """Plot weighted SHAP medians and percentile intervals by ordered value."""
    feature_summary = (
        shap_ordered_summary
        .loc[shap_ordered_summary["Feature"].eq(feature)]
        .reset_index(drop=True)
    )
    positions = np.arange(len(feature_summary))
    ax.vlines(
        positions,
        feature_summary["P10"],
        feature_summary["P90"],
        color="#AEB8C2",
        linewidth=2,
    )
    ax.vlines(
        positions,
        feature_summary["P25"],
        feature_summary["P75"],
        color=POP_COLOR,
        linewidth=6,
    )
    ax.plot(
        positions,
        feature_summary["Median"],
        color=POP_COLOR,
        linewidth=1.5,
        alpha=0.65,
    )
    ax.scatter(
        positions,
        feature_summary["Median"],
        color=POP_COLOR,
        edgecolor="white",
        linewidth=0.8,
        s=45,
        zorder=3,
    )
    value_labels = feature_summary["Value"].astype(str).tolist()
    if feature == "FAMSZE23":
        value_labels = [
            f"{value} person" if value == "1" else f"{value} people"
            for value in value_labels
        ]
    tick_labels = [
        f"{value}\n({population_share:.0%})"
        for value, population_share in zip(
            value_labels,
            feature_summary["Population Share"],
        )
    ]
    ax.set_xticks(positions, tick_labels)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)


plot_ordered_shap_intervals(income_ax, "POVCAT23", "Family Income")
plot_ordered_shap_intervals(family_size_ax, "FAMSZE23", "Family Size")
income_ax.tick_params(axis="x", labelrotation=20)
for label in income_ax.get_xticklabels():
    label.set_horizontalalignment("right")



plotted_contribution_min = min(
    shap_test_contributions["AGE23X"].min(),
    shap_ordered_summary["P10"].min(),
)
plotted_contribution_max = max(
    shap_test_contributions["AGE23X"].max(),
    shap_ordered_summary["P90"].max(),
)
y_min = np.floor(plotted_contribution_min / 50) * 50
y_max = np.ceil(plotted_contribution_max / 50) * 50
for ax in (age_ax, income_ax, family_size_ax):
    ax.axhline(0, color="#4A4A4A", linewidth=1)
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(shap_currency_formatter)

fig.supylabel(
    "SHAP Contribution to Predicted Median Cost",
    x=0.01,
)
fig.suptitle(
    "SHAP Contributions Across Ordered Values (Test Set)",
    fontsize=13,
    fontweight="bold",
    x=0.5,
    y=0.99,
)
fig.text(
    0.01,
    0.01,
    (
        "Note: Age dots are test rows sampled with replacement using MEPS survey weights, and the blue line shows the five-year rolling weighted median. "
        "Family Income and Family Size dots\n"
        "show weighted medians, blue bars show the 25th–75th percentiles, and gray lines the 10th–90th. Values are in 2023 USD. Percentages show weighted population shares."
    ),
    ha="left",
    va="bottom",
    fontsize=9,
    style="italic",
    color="#4A4A4A",
)
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.92)
fig.savefig(
    "../figures/evaluation/shap_ordered_feature_contributions.png",
    bbox_inches="tight",
    dpi=200,
)
plt.show()

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <b>Insights:</b>
#     <ul style="margin-top:10px; margin-bottom:8px">
#         <li><strong>Age contributions change most after the mid-50s:</strong> Age generally moves estimates down at younger ages through middle adulthood. Contributions start rising in the mid-50s and move estimates up around age 60. Contributions also vary much more among older adults.</li>
#         <li><strong>Only High Income moves estimates up:</strong> Poor through Middle Income generally move estimates down, while High Income moves them up.</li>
#         <li><strong>Family Size changes direction after two people:</strong> Contributions generally move estimates up for family sizes one and two and down for sizes three or more, with little additional change beyond five people.</li>
#     </ul>
# </div>
# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">XGBoost</h3>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ <strong>How Native XGBoost Feature Importance Works</strong><br>
#     Native XGBoost feature importance summarizes how the 40 model-ready features were used across the fitted trees. This model has 400 boosting rounds. Each round adds one tree for each of the four quantiles, producing 400 trees per quantile and 1,600 trees in total.
#     <br><br>
#     The training objective combines the MEPS-weighted pinball loss for q25, q50, q75, and q90 on log-transformed costs, plus penalties that limit tree complexity. Pinball loss weighs underprediction and overprediction differently for each quantile. Each quantile contributes its own loss component, and each quantile tree is built to reduce that component.
#     <br><br>
#     Each internal tree split uses one feature and has a gain, which measures how much the split improved its quantile's part of the training objective. Each split belongs to one quantile tree. XGBoost calculates feature importance by aggregating these split statistics across all 1,600 trees and therefore across q25, q50, q75, and q90.
#     <br><br>
#     XGBoost provides several native importance measures:
#     <ul>
#         <li><code>total_gain</code> is the total training-objective improvement from all splits using a feature. It combines how often the feature was used with how valuable those splits were. Use it as the primary diagnostic.</li>
#         <li><code>gain</code> is the average objective improvement per split. It shows how valuable those splits were, but not how often the feature was used.</li>
#         <li><code>weight</code> is the number of splits using the feature (split count). It shows how frequently the model relied on that feature, not how valuable those splits were.</li>
#     </ul>
#     Use gain and weight are supporting diagnostics that explain whether high total gain came from frequent modest improvements or fewer high-value splits. For example, Mental Health was used in 797 splits, slightly more often than Uninsured at 733 splits. However, its average gain was only 1.0 compared with 12.8 for Uninsured. Mental Health therefore accounts for 0.7% of total gain, while Uninsured accounts for 8.0%. This shows why split count alone can give a misleading importance ranking.
#     <br><br>
#     These measures are based on training data, are not q50-specific, and are not measured in dollars or shares of predictive accuracy.
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Model-Ready Feature Importance: Table</strong><br>
#     📌 Extract <code>total_gain</code>, <code>gain</code>, and <code>weight</code> from the fitted XGBoost. Rank features by their share of total gain and display all 40 model-ready features in a table.
# </div>

# %%
def format_model_ready_feature(feature):
    """Return a readable label for a model-ready feature."""
    for source_feature in PIPELINE_NOMINAL_FEATURES:
        prefix = f"{source_feature}_"
        if feature.startswith(prefix):
            category = feature.removeprefix(prefix)
            return f"{DISPLAY_LABELS[source_feature]}: {category}"
    return DISPLAY_LABELS.get(
        feature,
        feature.replace("_", " ").title(),
    )


xgb_booster = xgb_quantile_model.regressor_.get_booster()
model_ready_features = X_train_preprocessed.columns.tolist()
if xgb_booster.feature_names != model_ready_features:
    raise ValueError(
        "XGBoost booster features do not match the model-ready training features."
    )

native_total_gain = xgb_booster.get_score(importance_type="total_gain")
native_gain = xgb_booster.get_score(importance_type="gain")
native_weight = xgb_booster.get_score(importance_type="weight")

# get_score omits unused features, so explicitly retain all model inputs with zeros.
xgb_native_feature_importance = pd.DataFrame({
    "Feature Code": model_ready_features,
    "Feature": [
        format_model_ready_feature(feature)
        for feature in model_ready_features
    ],
    "Total Gain": [
        native_total_gain.get(feature, 0.0)
        for feature in model_ready_features
    ],
    "Average Gain per Split": [
        native_gain.get(feature, 0.0)
        for feature in model_ready_features
    ],
    "Split Count (Weight)": [
        native_weight.get(feature, 0.0)
        for feature in model_ready_features
    ],
})

total_native_gain = xgb_native_feature_importance["Total Gain"].sum()
if total_native_gain <= 0:
    raise ValueError("XGBoost total gain must be greater than zero.")

xgb_native_feature_importance["Share of Total Gain"] = (
    xgb_native_feature_importance["Total Gain"]
    / total_native_gain
)
xgb_native_feature_importance = (
    xgb_native_feature_importance
    .sort_values("Total Gain", ascending=False)
    .reset_index(drop=True)
)
xgb_native_feature_importance.insert(
    0,
    "Rank",
    np.arange(1, len(xgb_native_feature_importance) + 1),
)

display(
    xgb_native_feature_importance[[
        "Rank",
        "Feature",
        "Total Gain",
        "Share of Total Gain",
        "Average Gain per Split",
        "Split Count (Weight)",
    ]]
    .style
    .pipe(
        add_table_caption,
        "XGBoost Quantile Feature Importance (Model-Ready Features, Training)",
    )
    .format({
        "Total Gain": "{:,.0f}",
        "Share of Total Gain": "{:.1%}",
        "Average Gain per Split": "{:,.1f}",
        "Split Count (Weight)": "{:,.0f}",
    })
    .hide()
)

# %% [markdown]
# <em>Note: Feature importance measures are aggregated across the q25, q50, q75, and q90 trees. Total gain and average gain are improvements in the weighted quantile training objective on log-transformed costs, not dollar amounts.</em>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Model-Ready Feature Importance: Bar Plot</strong><br>
#     📌 Plot the top 15 model-ready features by share of total gain.
# </div>

# %%
xgb_native_top_15 = (
    xgb_native_feature_importance
    .head(15)
    .sort_values("Share of Total Gain")
)
xgb_native_top_15_share = xgb_native_top_15[
    "Share of Total Gain"
].sum()

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(
    xgb_native_top_15["Feature"],
    xgb_native_top_15["Share of Total Gain"],
    color=POP_COLOR,
)
ax.bar_label(
    bars,
    labels=[
        f"{share:.1%}"
        for share in xgb_native_top_15["Share of Total Gain"]
    ],
    padding=4,
    fontsize=9,
)
ax.set_xlim(
    0,
    xgb_native_top_15["Share of Total Gain"].max() * 1.14,
)
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, _: f"{value:.0%}")
)
ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.set_title(
    "XGBoost Quantile Feature Importance (Model-Ready Features, Training)",
    fontsize=13,
    fontweight="bold",
    pad=16,
)
ax.text(
    0.5,
    0.99,
    (
        "Top 15 model-ready features account for "
        f"{xgb_native_top_15_share:.1%} of total gain"
    ),
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    fontweight="normal",
)
ax.set_xlabel("Share of Total Gain")
ax.set_ylabel("")
ax.grid(axis="x", alpha=0.20)
ax.set_axisbelow(True)
sns.despine(ax=ax, left=True)

fig.text(
    0.01,
    0.01,
    (
        "Note: Percentages show each feature's share of total gain across 40 model-ready features. Total gain aggregates improvements in the weighted quantile\n"
        "training objective across the q25, q50, q75, and q90 trees. They describe training split improvements, not improvements in prediction accuracy."
    ),
    ha="left",
    va="bottom",
    fontsize=9,
    style="italic",
    color="#4A4A4A",
)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(
    "../figures/evaluation/xgb_quantile_model_ready_feature_importance.png",
    bbox_inches="tight",
    dpi=200,
)
plt.show()

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Consolidated Feature Importance: Table</strong><br>
#     📌 Combine the one-hot encoded columns that belong to the same source feature. Sum their total gain and split counts, then recalculate average gain per split. Keep derived features such as Chronic Conditions Count and Limitations Count separate. Display the 29 consolidated features in a table: the 27 preprocessor inputs plus two derived features.
# </div>

# %%
def get_consolidated_feature_code(model_ready_feature):
    """Return the consolidated feature code for a model-ready feature."""
    for source_feature in PIPELINE_NOMINAL_FEATURES:
        if model_ready_feature.startswith(f"{source_feature}_"):
            return source_feature
    return model_ready_feature


xgb_consolidated_feature_importance = (
    xgb_native_feature_importance
    .assign(**{
        "Consolidated Feature Code": xgb_native_feature_importance[
            "Feature Code"
        ].map(get_consolidated_feature_code),
    })
    .groupby("Consolidated Feature Code", as_index=False, sort=False)
    .agg({
        "Total Gain": "sum",
        "Split Count (Weight)": "sum",
    })
)

if not np.isclose(
    xgb_consolidated_feature_importance["Total Gain"].sum(),
    total_native_gain,
):
    raise ValueError("Consolidated total gain does not match model-ready total gain.")

xgb_consolidated_feature_importance["Feature"] = (
    xgb_consolidated_feature_importance["Consolidated Feature Code"].map(
        lambda feature: DISPLAY_LABELS.get(
            feature,
            feature.replace("_", " ").title(),
        )
    )
)
xgb_consolidated_feature_importance["Share of Total Gain"] = (
    xgb_consolidated_feature_importance["Total Gain"]
    / total_native_gain
)
xgb_consolidated_feature_importance["Average Gain per Split"] = (
    xgb_consolidated_feature_importance["Total Gain"]
    / xgb_consolidated_feature_importance["Split Count (Weight)"].replace(0, np.nan)
).fillna(0.0)
xgb_consolidated_feature_importance = (
    xgb_consolidated_feature_importance
    .sort_values("Total Gain", ascending=False)
    .reset_index(drop=True)
)
xgb_consolidated_feature_importance.insert(
    0,
    "Rank",
    np.arange(1, len(xgb_consolidated_feature_importance) + 1),
)

# Display consolidated native feature importance for all source and derived features.
display(
    xgb_consolidated_feature_importance[[
        "Rank",
        "Feature",
        "Total Gain",
        "Share of Total Gain",
        "Average Gain per Split",
        "Split Count (Weight)",
    ]]
    .style
    .pipe(
        add_table_caption,
        "XGBoost Quantile Feature Importance (Consolidated Features, Training)",
    )
    .format({
        "Total Gain": "{:,.0f}",
        "Share of Total Gain": "{:.1%}",
        "Average Gain per Split": "{:,.1f}",
        "Split Count (Weight)": "{:,.0f}",
    })
    .hide()
)

# %% [markdown]
# <em>Note: One-hot encoded columns are combined by source feature. Derived features remain separate. Feature importance measures are aggregated across the q25, q50, q75, and q90 trees.</em>

# %% [markdown]
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     <strong>Consolidated Feature Importance: Bar Plot</strong><br>
#     📌 Plot the top 15 consolidated features by share of total gain.
# </div>

# %%
xgb_consolidated_top_15 = (
    xgb_consolidated_feature_importance
    .head(15)
    .sort_values("Share of Total Gain")
)
xgb_consolidated_top_15_share = xgb_consolidated_top_15[
    "Share of Total Gain"
].sum()

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(
    xgb_consolidated_top_15["Feature"],
    xgb_consolidated_top_15["Share of Total Gain"],
    color=POP_COLOR,
)
ax.bar_label(
    bars,
    labels=[
        f"{share:.1%}"
        for share in xgb_consolidated_top_15["Share of Total Gain"]
    ],
    padding=4,
    fontsize=9,
)
ax.set_xlim(
    0,
    xgb_consolidated_top_15["Share of Total Gain"].max() * 1.14,
)
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, _: f"{value:.0%}")
)
ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.set_title(
    "XGBoost Quantile Feature Importance: Top 15 Features (Training)",
    fontsize=13,
    fontweight="bold",
    pad=16,
)
ax.text(
    0.5,
    0.99,
    (
        f"Top 15 share of total gain: {xgb_consolidated_top_15_share:.1%}"
    ),
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    fontweight="normal",
)
ax.set_xlabel("Share of Total Gain")
ax.set_ylabel("")
ax.grid(axis="x", alpha=0.20)
ax.set_axisbelow(True)
sns.despine(ax=ax, left=True)

fig.text(
    0.01,
    0.01,
    (
        "Note: The full set contains 27 preprocessor inputs (with one-hot columns combined) and two derived features, 29 in total. Total gain sums split\n"
        "improvements in the survey-weighted training objective across the q25, q50, q75, and q90 trees. It does not measure test-set performance."
    ),
    ha="left",
    va="bottom",
    fontsize=9,
    style="italic",
    color="#4A4A4A",
)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(
    "../figures/evaluation/xgb_quantile_consolidated_feature_importance.png",
    bbox_inches="tight",
    dpi=200,
)
plt.show()

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>Insights:</strong>
#     <ul>
#         <li>Chronic Conditions Count accounts for the largest share of training split gain (18.6%), followed by Family Income and Insurance (15.0% each). The fitted trees found aggregate medical burden, income, and insurance particularly useful for splits across the four quantiles.</li>
#         <li>This ranking identifies where the trees gained most during training, not the direction or dollar impact of a feature's contribution or its effect on test-set performance.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>SHAP vs. XGBoost:</strong>
#     <ul>
#         <li>The SHAP and consolidated XGBoost rankings share 12 of their top 15 features, including Insurance, Family Income, Age, Education, Family Size, and Usual Source of Care.</li>
#         <li>Chronic Conditions Count and Limitations Count have no SHAP feature importance score because they are derived during preprocessing. SHAP reflects these counts through their source inputs such as individual chronic conditions and limitations.</li>
#         <li>Prioritize SHAP for product-facing interpretation: it measures test-set contributions to the plan-around estimate (q50) in 2023 dollars. Native gain remains a training diagnostic across all four quantiles, so ranks and percentages are not directly comparable.</li>
#     </ul>
# </div>

# %% [markdown]
# <div style="background-color:#4e8ac8; color:white; padding:10px; border-radius:6px;">
#     <h3 style="margin:0px">Leaving Out Recent Life Transition</h3>
# </div>
#
# <div style="background-color:#e8f4fd; padding:15px; border:3px solid #d0e7fa; border-radius:6px;">
#     ℹ️ Recent Life Transition has the lowest SHAP feature importance of all 27 inputs. It would also be hard to ask about in the web form:
#     <ul>
#         <li><strong>Unclear question:</strong> The feature is Yes for people who recently married, separated, divorced, or were widowed, and for people who recently lost a job or are away from a job they can return to. Starting a new job does not count. A short question would not make this clear.</li>
#         <li><strong>Completion time:</strong> The form should take less than 90 seconds, and explaining the question would add to that.</li>
#     </ul>
#     The model still expects a value for this input. This analysis checks how much predictions change if the web app does not ask about it and always uses No instead. It uses the validation set because the result informs a design decision.
# </div>
#
# <div style="background-color:#fff6e4; padding:15px; border-width:3px; border-color:#f5ecda; border-style:solid; border-radius:6px">
#     📌 Compare validation predictions based on the reported answers with predictions that use No for everyone.
# </div>

# %%
# Predict with the reported answers and with No for everyone
X_val_reported, y_val_reported, w_val_reported = load_preprocessor_input_split(
    VAL_PREPROCESSOR_INPUT_DATA_PATH
)
X_val_always_no = X_val_reported.copy()
X_val_always_no["RECENT_LIFE_TRANSITION"] = 0

y_val_pred_reported = predictor.predict_quantiles(X_val_reported)
y_val_pred_always_no = predictor.predict_quantiles(X_val_always_no)

# Measure how much predictions change for people who reported a transition
has_transition = X_val_reported["RECENT_LIFE_TRANSITION"] == 1
population_share_with_transition = np.average(has_transition, weights=w_val_reported)
prediction_change = (y_val_pred_always_no - y_val_pred_reported)[has_transition]

transition_comparison = []
for i, (quantile, estimate) in enumerate([
    (0.25, "q25"),
    (0.50, "Plan-around estimate (q50)"),
    (0.75, "q75"),
    (0.90, "Safety cushion (q90)"),
]):
    estimate_change = prediction_change[:, i]
    transition_comparison.append({
        "Estimate": estimate,
        "Pinball Loss (Reported Answer)": mean_pinball_loss(
            y_val_reported, y_val_pred_reported[:, i], alpha=quantile, sample_weight=w_val_reported
        ),
        "Pinball Loss (Always No)": mean_pinball_loss(
            y_val_reported, y_val_pred_always_no[:, i], alpha=quantile, sample_weight=w_val_reported
        ),
        "Median Change": np.median(estimate_change),
        "Largest Change": estimate_change[np.abs(estimate_change).argmax()],
    })


def format_dollar_change(change):
    sign = "-" if round(change) < 0 else ""
    return f"{sign}${abs(change):,.0f}"


print(f"Reported a transition: {has_transition.sum()} of {len(has_transition):,} people ({population_share_with_transition:.1%} of the population, survey-weighted)")
display(
    pd.DataFrame(transition_comparison)
    .style
    .pipe(
        add_table_caption,
        "Recent Life Transition: Reported Answer vs. Always No (Validation Set)",
    )
    .format({
        "Pinball Loss (Reported Answer)": "{:,.2f}",
        "Pinball Loss (Always No)": "{:,.2f}",
        "Median Change": format_dollar_change,
        "Largest Change": format_dollar_change,
    })
    .hide()
)

# %% [markdown]
# <em>Note: Pinball loss covers all people in the validation set and uses MEPS survey weights. The change columns cover only people who reported a transition and show how always using No changes their predictions in 2023 USD.</em>

# %% [markdown]
# <div style="background-color:#f7fff8; padding:15px; border:3px solid #e0f0e0; border-radius:6px;">
#     💡 <strong>Insights:</strong>
#     <ul>
#         <li><strong>Overall prediction error stays almost the same:</strong> Pinball loss is nearly identical for all four estimates, partly because so few people are affected. Only 3% of the population reported a transition, and predictions for everyone else stay the same.</li>
#         <li><strong>The effect on people who reported a transition is more meaningful:</strong>
#             <ul>
#                 <li><strong>The plan-around estimate barely changes:</strong> It typically stays the same, and the largest change is \$10.</li>
#                 <li><strong>The safety cushion changes more:</strong> It is typically \$27 lower, and \$692 lower in the most extreme case. Leaving out the question can therefore understate the risk of high costs for a few people.</li>
#             </ul>
#         </li>
#     </ul>
#     <strong>Decision:</strong> Leave Recent Life Transition out of the web app and always use No. Overall pinball loss is almost unchanged, and even for people who reported a transition, predictions typically change little. Larger decreases mostly affect the safety cushion, and only for a few people. This small effect does not justify an unclear question and a longer form. Consider removing the feature from the model if it is retrained.
# </div>
