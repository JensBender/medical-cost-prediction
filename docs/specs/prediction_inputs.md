# Prediction Inputs

This document specifies the prediction inputs for the web UI, API, and
preprocessor. It records input meanings, supported values, key conversions,
and decisions that guide implementation and tests.

> **Status:** In progress. The Pydantic input-validation schema exists and is
> being refined. Web form controls, input conversions, and prediction service
> mappings are at different stages of design and implementation.

## How the inputs fit together

```mermaid
flowchart LR
    Form[Web form] --> Handler[UI handler]
    Client[API client] --> API[API]
    Handler --> Validation[Input validation]
    API --> Validation
    Validation --> Service[Prediction service]
    Service --> Preprocessor
    subgraph Inference[Core model inference]
        Preprocessor[Preprocessor] --> Model[Model]
        Model --> Postprocessing[Postprocessing]
    end
```

The planned UI handler converts form answers to Python values. API clients
supply JSON. Both entry points validate inputs against the Pydantic schema
[`PredictionInput`](../../app/schemas.py) and call the prediction service.
The prediction service maps validated inputs to preprocessor columns and
calls [`CostPredictor`](../../src/prediction.py), the Python class that runs
core model inference: preprocessing, model prediction, and quantile
postprocessing.
[Direct Python callers](#direct-python-inputs) call the core model inference
directly and must provide the inputs in the preprocessor format.

## Input mapping

### Birth year

- **Web form and API:** Require `birth_year` as a whole number.
- **Input validation:** Derives
  `age = current_year - birth_year`, the age on December 31 of the current
  year.
- **Supported range:** The derived age must be 18–125 inclusive. Values
  outside this range are rejected. The validation error identifies
  `birth_year` as the field to correct.
- **Preprocessor mapping:** The prediction service uses the validated age
  for `AGE23X`, capped at 85 to match MEPS.

For example, a validated age of 90 becomes `AGE23X = 85`.

See [Prediction Period](product_requirements.md#prediction-period) for why
age uses the current year.

### Sex

`sex` is required. The API and UI handler must supply one of the values
listed below. The prediction service maps these values to `SEX`. The
pipeline accepts either the string label or the numeric code.

| Web form label | API and UI handler (`sex`) | Pipeline (`SEX`) |
| --- | --- | --- |
| Male | `male` | `"Male"` or `1` |
| Female | `female` | `"Female"` or `0` |

### Health insurance

`insurance_status` is required. The API and UI handler must supply one of
the values listed below. The prediction service maps these values to
`INSCOV23`. The pipeline accepts either the string label or the numeric code.

| Web form label | API and UI handler (`insurance_status`) | Pipeline (`INSCOV23`) |
| --- | --- | --- |
| Private insurance (with or without public coverage) | `any_private` | `"Any Private"` or `1` |
| Public insurance only | `public_only` | `"Public Only"` or `2` |
| No health insurance | `uninsured` | `"Uninsured"` or `3` |

### Education

`education` is required and refers to the highest completed qualification.
The API and UI handler must supply one of the values listed below. The
prediction service maps these values to `HIDEG`. The pipeline accepts
either the string label or the numeric code.

| Web form label | API and UI handler (`education`) | Pipeline (`HIDEG`) |
| --- | --- | --- |
| No Degree | `no_degree` | `"No Degree"` or `1` |
| GED | `ged` | `"GED"` or `2` |
| High School Diploma | `high_school_diploma` | `"HS Diploma"` or `3` |
| Associate's Degree | `associate_degree` | `"Other"` or `7` |
| Bachelor's Degree | `bachelors_degree` | `"Bachelor's"` or `4` |
| Master's Degree | `masters_degree` | `"Master's"` or `5` |
| Doctorate or Professional (MD, JD, etc.) | `doctorate` | `"Doctorate"` or `6` |
| Other | `other` | `"Other"` or `7` |

The web form lists associate's degrees explicitly so users do not have to
infer that they belong under `Other`. Both map to the pipeline's `Other`
category.

### Family size

Family size counts the people in the home related by blood, marriage, or
adoption, including the person.

- **Web form:** Offers 1–13 and “14 or more”, which sends `14`.
- **API:** Requires `family_size` as a whole number from 1 to 20. Values
  outside this range are rejected.
- **Preprocessor mapping:** The prediction service uses the validated family
  size for `FAMSZE23`, capped at 14, the largest family in the training data.

## Boolean and missing-value rules

For yes/no questions, the UI handler supplies Python `True` for Yes and
`False` for No. API callers send JSON `true` and `false`. The prediction
service maps `True` to `1` and `False` to `0` for all Boolean fields.

Required fields must always be answered. The schema rejects a request if a
required field is missing or `None` (JSON `null`). Optional fields can be left
blank, and the preprocessor fills in the gap.

Use exact category values, integer birth years and family sizes, and
Booleans for yes/no answers. For example, `"very_good"`, family size `2`, and
Python `False` (JSON `false`) are valid. The schema rejects `"Very Good"`,
`"2"`, and `"false"`, as well as unknown fields.

## Remaining inputs

Each input below gets its own section under [Input mapping](#input-mapping)
once it is decided and implemented. The notes come from earlier planning.

| Input | Schema field | Preprocessor column | Notes |
| --- | --- | --- | --- |
| State | `region` | `REGION23` | Offer all 50 states and DC. Map each to its [Census region](https://www2.census.gov/geo/pdfs/maps-data/maps/reference/us_regdiv.pdf): `northeast` 1, `midwest` 2, `south` 3, `west` 4. |
| Physical and mental health | `physical_health`, `mental_health` | `RTHLTH31`, `MNHLTH31` | Excellent, Very good, Good, Fair, Poor → 1–5. |
| Family income | `family_income` | `POVCAT23` | Dollar ranges by family size → share of the poverty line: under 100%, 100–125%, 125–200%, 200–400%, 400%+ → 1–5. The [draft ranges](technical_specifications.md#draft-family-income-ranges) have a gap ($18,100 / $18,200). Clear the selected range when family size changes. |
| Marital status | `marital_status` | `MARRY31X_GRP` | Married, Widowed, Divorced, Separated, Never married → 1–5. |
| Employment status | `employment_status` | `EMPST31_GRP` | `employed` 1, `not_employed` 0. Training counts “job to return to” as not employed. |
| Recent life transition | `recent_life_transition` | `RECENT_LIFE_TRANSITION` | Marital or job change. Wording and look-back period open. |
| Usual source of care | `usual_source_of_care` | `HAVEUS42` | Yes/no. |
| Current cigarette smoking | `smoker` | `ADSMOK42` | Yes/no. |
| Conditions checklist | `hypertension`, `high_cholesterol`, `diabetes`, `coronary_heart_disease`, `stroke`, `cancer`, `arthritis`, `asthma` | `HIBPDX`, `CHOLDX`, `DIABDX_M18`, `CHDDX`, `STRKDX`, `CANCERDX`, `ARTHDX`, `ASTHDX` | Ever diagnosed by a doctor or other health professional. Decide how an empty checklist is handled. |
| Limitations and symptoms checklist | `receives_personal_care_help`, `receives_daily_tasks_help`, `walking_limitation`, `cognitive_limitation`, `joint_pain` | `ADLHLP31`, `IADLHP31`, `WLKLIM31`, `COGLIM31`, `JTPAIN31_M18` | Help includes supervision. Joint symptoms are in the past 12 months. Align the walking and cognitive wording with the schema. |

## Direct Python inputs

This section is for developers calling `CostPredictor` directly for core
model inference. It runs the preprocessor, model, and quantile postprocessing.

Pass `CostPredictor` a DataFrame with all 27 preprocessor columns. Use
`numpy.nan` for missing values. This path skips request validation and the
prediction service mappings.

Use `85` for `AGE23X` when the person is 85 or older.

For categorical columns (nominal and binary), the preprocessor accepts
numerical labels and case-insensitive string labels. For example, `REGION23`
accepts `2`, `"Midwest"`, or `"midwest"`.
See [`CATEGORY_LABELS_PIPELINE`](../../src/constants.py) for the label mappings.

Physical health, mental health, and family income take numerical labels only.

For both UI and API requests, missing optional fields default to Python
`None`. An explicit Python `None` or JSON `null` also becomes `None` in the
validated request. The planned prediction service converts `None` to
`numpy.nan` so the preprocessor can fill in the value.
