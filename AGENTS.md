## Project

Predicts annual US out-of-pocket healthcare costs from MEPS 2023 data
(Python 3.13, Windows, Git Bash). Preprocessing, EDA, model training,
evaluation, and SHAP explanations are done. The app is partly built:
Pydantic input validation in `app/schemas.py`, an early Gradio form in
`app/ui.py`, and app artifacts in `app/data/`. The FastAPI API is not
started yet.

## Environments

Run commands from the project root with Git Bash paths (forward slashes):
- Training, notebooks, DVC: `./.venv-train/Scripts/python`
- App: `./.venv-app/Scripts/python -m app.ui`
- Tests: `./.venv-test/Scripts/python -m pytest -m unit`

Exception: the `cmd:` entries in `dvc.yaml` use Windows backslashes because
DVC runs them through `cmd.exe`. Do not change them.

## Notebooks

- Edit the Jupytext scripts (`notebooks/*.py`), not the `.ipynb` files,
  unless asked. The scripts are large: search for the cell, then edit it.
- After editing a script, sync its `.ipynb` pair:
  `./.venv-train/Scripts/jupytext --sync notebooks/<name>.py`
- Do not execute notebooks unless the task requires it. They must run with
  `notebooks/` as the working directory.

## Pipeline and Artifacts

- `dvc.yaml` defines three stages: preprocess, baseline, and quantile.
  Baseline and quantile both build on preprocess but not on each other.
  Changing `src/constants.py` invalidates all three stages. Check the `deps:`
  lists for other files.
- `src/display.py` is not a DVC dependency. Edit it for labels and wording
  without triggering reruns.
- Ask before running the tuning scripts, `scripts/benchmark_llm.py` (paid
  API calls), or `scripts/benchmark_shap.py`. They are slow and overwrite
  saved results in `models/` and `app/data/`.
- Never read `.env`.
- DVC training expects MLflow to be running: `./run_mlflow_ui.sh`.

## Working Style

- Keep changes focused on the requested outcome and preserve existing
  behavior outside its scope.
- Finish the requested change without stopping between steps. Settle minor
  choices yourself and mention them in your summary.
- Ask first when the work would grow well beyond the request, when a choice
  the request leaves open would change model results or what app users see,
  or before an action that cannot be undone, such as deleting untracked data
  or models or discarding uncommitted changes.

## Architecture Rules

- Keep the sklearn pipeline lean: core preprocessing and ML logic only.
- Handle UI/API formatting and user-input cleanup at the interface layer.
- Pass `WEIGHT_COLUMN` (`PERWT23F`) from `src/constants.py` as
  `sample_weight` during model training. Use survey-weighted metrics and
  benchmarks when estimating population-level performance.

## Reference Docs

The specs are long. Search for the relevant section rather than reading them
whole:
- `docs/specs/product_requirements.md`: product goals and requirements
- `docs/specs/technical_specifications.md`: technical design
- `docs/specs/prediction_inputs.md`: input meanings, allowed values, and
  conversions for the UI, API, and preprocessor

## Unit Tests

- When writing or revising unit tests, use `tests/unit/test_prediction.py`
  as the style reference. Prefer behavior-focused names, concrete inputs
  and expected outputs, and a clear setup/action/assertion structure. Split
  unrelated behaviors and parameterize closely related cases with
  descriptive IDs.
- `pytest.ini` uses `--strict-markers`. Mark each test module, for example
  with `pytestmark = pytest.mark.unit`.

## Commits

- Commit only when I ask.
- After changing project files, check the current Git status and suggest
  one atomic commit message that follows `docs/git_conventions.md`.
