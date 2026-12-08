# Git Conventions

Conventions for writing Git commit messages in this machine learning project.

## 1. The Format

Conventional structure of a commit message with an optional scope, body, and
footer:

```text
<type>(<scope>): <subject>
<type>: <subject>

<body>

<footer>
```

**The Header**

- **Type**: Describes **what** changed.
  - `feat`: A new feature (e.g., adding a new API endpoint).
  - `fix`: A bug fix.
  - `docs`: Documentation only changes.
  - `style`: Formatting, import ordering, or other non-functional code-style
    changes.
  - `refactor`: Refactoring production code (no new features or bug fixes).
  - `perf`: Performance improvements.
  - `test`: Adding or refactoring tests.
  - `chore`: Build tasks, package manager configs, etc.
- **Scope** (optional): Describes **where** it changed, i.e. the specific
  section of the codebase. Use a scope when it adds useful context. Omit it
  when it does not, and do not invent one solely to fill the format. Choose
  the most specific scope for the change's main responsibility, rather than
  its file location. For this project, use:
  - `data`: Data loading, data cleaning, handling duplicates, filtering rows,
    filtering columns, or handling data types.
  - `transformer`: Custom scikit-learn transformers in `src/transformers.py`.
  - `pipeline`: Pipeline definitions in `src/pipeline.py`.
  - `eda`: Exploratory data analysis.
  - `model`: Model architecture, training logic, or hyperparameter tuning.
  - `eval`: Model evaluation, metric calculations, feature importance or error
    analysis.
  - `notebook`: Jupyter Notebook.
  - `app`: Shared application logic, including input schemas and validation,
    the prediction service, core model inference, and prediction result models.
  - `ui`: Gradio controls, event handlers, form-specific input cleanup, and
    human-readable presentation of results and errors.
  - `api`: FastAPI routes, HTTP request handling, status codes, and JSON
    serialization.
  - `deploy`: Deployment scripts, Dockerfiles, or serving code.
  - `readme`: README.md file.
  - `prd`: Product Requirements Document.
  - `tech-spec`: Technical Specifications Document.
  - `input-spec`: Prediction Inputs Specification.
- **Subject**: A concise description of the change (maximum 50 characters).

**The Body** (optional)

- More detailed explanation of **what** and **why**.
- Wrap lines at 72 characters.
- Separate from the header with a blank line.

**The Footer** (optional)

- References to issues (e.g., `Closes #123`) or notes on breaking changes.

## 2. Best Practices

1. **Imperative Mood**: Write the subject line as a command.
   - ✅ `feat(model): train random forest classifier`
   - ❌ `feat(model): trained random forest classifier`
   - ❌ `feat(model): training random forest classifier`
2. **Atomic Commits**: Keep commits focused on a single task. Do not mix
   unrelated fixes and features. Include the tests and documentation needed to
   validate the same change.
3. **Jupyter Notebooks**:
   - **Clear Outputs**: Clear notebook cell outputs before committing to keep
     diffs small and readable.
   - **Description**: Use the **Body** of the commit message to list key
     findings or changes when a notebook diff is hard to review.
4. **No Large Files**: Do not commit generated datasets or model binaries
   (`.pkl`, `.joblib`, `.h5`) directly. Use DVC when the project tracks the
   artifact, or commit the script that generates it. The small evaluation
   results explicitly allowlisted in `.gitignore` are an exception.
5. **Header Formatting**: Use lowercase for the type, scope, and subject,
   except for proper nouns or acronyms (e.g., `FastAPI`, `JSON`). Do not end the
   subject with a period.
6. **Body Formatting**: Use standard English grammar, capitalization, and
   punctuation for prose. Omit trailing periods for bullet points.

## 3. Examples

**Data Preprocessing**

```text
feat(data): implement standard scaling for numerical features

Added StandardScaler to the preprocessing pipeline to normalize
age and bmi columns before training.
```

**Exploratory Data Analysis**

```text
feat(eda): analyze correlation between smoking and charges

- Created scatter plots for bmi vs charges
- Calculated Pearson correlation coefficients
- Found strong positive correlation for smokers
```

**Model Training**

```text
feat(model): switch from LinearRegression to XGBoost

Linear models were underfitting the data. XGBoost provides
better handling of non-linear relationships.
```

**Hyperparameter Tuning**

```text
chore(model): update learning rate and max_depth

- Increased learning rate to 0.01
- Reduced max_depth to 5 to prevent overfitting
```

**Model Evaluation**

```text
feat(eval): add RMSE and MAE metrics
```

**API**

```text
feat(api): add /predict endpoint using FastAPI

Created the main inference route that accepts JSON input and returns the
predicted medical cost.
```

**Breaking Change**

```text
feat(api): change input format for prediction endpoint

The API now expects a list of dictionaries instead of a single dictionary
to support batch predictions.

BREAKING CHANGE: The /predict endpoint payload structure has changed.
Closes #42
```
