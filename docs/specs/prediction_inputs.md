# Prediction Inputs

This document specifies the prediction inputs for the web UI, API, and
preprocessor. It records input meanings, supported values, key conversions,
and decisions that guide implementation and tests.

> **Status:** In progress. The Pydantic input-validation schema exists and is
> being refined. Web form inputs, input conversions, and prediction service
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

The web form's inputs return the same values that API clients send. The
planned UI handler passes them on as Python values, and API clients supply
JSON. Both entry points validate inputs against the Pydantic schema
[`PredictionInput`](../../app/schemas.py) and call the prediction service.
The prediction service maps validated inputs to preprocessor columns and
calls [`CostPredictor`](../../src/prediction.py), the Python class that runs
core model inference: preprocessing, model prediction, and quantile
postprocessing.
[Direct Python callers](#direct-python-inputs) call the core model inference
directly and must provide the inputs in the preprocessor format.

## Shared rules

These rules apply to every input.

### Strict input validation

Input validation accepts only exact values and rejects unknown fields.

- **Categories:** Exact API values, such as `"very_good"`. Rejects
  `"Very Good"`.
- **Numbers:** Whole numbers, such as family size `2`. Rejects `"2"`, `2.0`,
  and `true`.
- **Yes/no answers:** Booleans, such as `false`. Rejects `"false"` and `0`.

### Categorical answers

The UI handler and API clients supply one of the API values listed for each
input. The prediction service maps it to the preprocessor column. The
pipeline accepts either the string label or the numeric code.

### Yes/no answers

- **Web form:** The UI handler supplies Python `True` for Yes and `False` for
  No.
- **API:** Clients send JSON `true` and `false`.
- **Prediction service:** Maps `True` to `1` and `False` to `0`.

### Checklists

A checklist asks about several yes/no fields in one question. Its last option
is “None of these”, which tells a user with nothing to check apart from one
who skipped the question.

Each field gets its own value:

| Web form answer | API value | Pipeline |
| --- | --- | --- |
| Option checked | `true` | `"Yes"` or `1` |
| Option not checked, but another option or “None of these” is | `false` | `"No"` or `0` |
| Nothing checked | `null` or omitted | `numpy.nan` |

- **Web form:** Checking “None of these” clears the other options, and
  checking another option clears “None of these”.
- **API:** Clients send each field separately. There is no “None of these”
  value, and an omitted field is a [missing answer](#missing-answers), not a
  No.

### Missing answers

- **Web form:** The UI handler supplies `None` for a blank answer.
- **API:** An omitted optional field defaults to `None`. JSON `null` also
  becomes `None`.
- **Input validation:** Rejects a request if a required field is missing or
  `None`.
- **Prediction service:** Converts `None` to `numpy.nan`, and the
  preprocessor fills in the value.

## Input mapping

Each input is described by a list in data-flow order: whether it is required
or optional, the exact web form wording (label, and hint or placeholder if
any), web form behavior, API field, input validation, and preprocessor column.
Web form behavior and input validation appear only when the input has rules
beyond the [shared rules](#shared-rules). Categorical inputs add a table of
their values.

This document is the source of truth for the web form wording. Change it here
first, then in the code.

### Birth year

- **Status:** Required
- **Label:** “Year of birth”
- **Placeholder:** “e.g. 1985”
- **API field:** `birth_year`, a whole number.
- **Input validation:** Derives `age = current_year - birth_year`, the age
  on December 31 of the current year. Rejects birth years where this age
  falls outside 18–125, and names `birth_year` as the field to correct.
- **Preprocessor column:** `AGE23X`. The prediction service uses the
  validated age, capped at 85, the highest age in the training data. For
  example, an age of 90 becomes `85`.

See [Prediction Period](product_requirements.md#prediction-period) for why
age uses the current year.

### Sex

- **Status:** Required
- **Label:** “Sex”
- **API field:** `sex`
- **Preprocessor column:** `SEX`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Male | `male` | `"Male"` or `1` |
| Female | `female` | `"Female"` or `0` |

### Health insurance

- **Status:** Required
- **Label:** “Health insurance”
- **Hint:** “Private includes employer, marketplace, Medigap, and TRICARE
  plans. Public includes Medicare and Medicaid.”
- **API field:** `insurance_status`
- **Preprocessor column:** `INSCOV23`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Private insurance (with or without public coverage) | `any_private` | `"Any Private"` or `1` |
| Public insurance only | `public_only` | `"Public Only"` or `2` |
| No health insurance | `uninsured` | `"Uninsured"` or `3` |

### Education

- **Status:** Required
- **Label:** “Education”
- **API field:** `education`
- **Preprocessor column:** `HIDEG`

Education refers to the highest completed qualification.

| Web form label | API value | Pipeline |
| --- | --- | --- |
| No degree | `no_degree` | `"No Degree"` or `1` |
| GED | `ged` | `"GED"` or `2` |
| High school diploma | `high_school_diploma` | `"HS Diploma"` or `3` |
| Associate's degree | `associate_degree` | `"Other"` or `7` |
| Bachelor's degree | `bachelors_degree` | `"Bachelor's"` or `4` |
| Master's degree | `masters_degree` | `"Master's"` or `5` |
| Doctorate or professional degree (MD, JD, etc.) | `doctorate` | `"Doctorate"` or `6` |
| Other | `other` | `"Other"` or `7` |

The web form lists associate's degrees explicitly so users do not have to
infer that they belong under `Other`. Both map to the pipeline's `Other`
category.

### Family size

- **Status:** Required
- **Label:** “Family size”
- **Hint:** “You, your spouse or partner, and relatives you live with.”
- **Web form:** Offers 1–13 and “14 or more”, which sends `14`.
- **API field:** `family_size`, a whole number.
- **Input validation:** Rejects values outside 1–20.
- **Preprocessor column:** `FAMSZE23`. The prediction service caps the value
  at 14, the largest family in the training data.

### State

- **Status:** Optional
- **Label:** “State”
- **Web form:** Offers the 50 states and DC by name. Typing filters the list.
- **API field:** `state`, a two-letter USPS code such as `"CA"` or `"DC"`.
- **Input validation:** Rejects other values, including territories such as
  `"PR"`, which the training data does not cover.
- **Preprocessor column:** `REGION23`. The prediction service maps each state
  to its
  [Census region](https://www2.census.gov/geo/pdfs/maps-data/maps/reference/us_regdiv.pdf):
  `northeast` → `1`, `midwest` → `2`, `south` → `3`, `west` → `4`.

### Physical and mental health

- **Status:** Optional
- **Labels:**
  - Physical health: “In general, compared to other people your age, would
    you say your health is:”
  - Mental health: “In general, would you say your mental health is:”
- **API fields:** `physical_health`, `mental_health`
- **Preprocessor columns:** `RTHLTH31`, `MNHLTH31`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Excellent | `excellent` | `1` |
| Very good | `very_good` | `2` |
| Good | `good` | `3` |
| Fair | `fair` | `4` |
| Poor | `poor` | `5` |

The pipeline treats these columns as numerical features, so it accepts only
the numeric codes.

### Marital status

- **Status:** Optional
- **Label:** “Marital status”
- **API field:** `marital_status`
- **Preprocessor column:** `MARRY31X_GRP`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Married | `married` | `"Married"` or `1` |
| Widowed | `widowed` | `"Widowed"` or `2` |
| Divorced | `divorced` | `"Divorced"` or `3` |
| Separated | `separated` | `"Separated"` or `4` |
| Never married | `never_married` | `"Never Married"` or `5` |

### Employment status

- **Status:** Optional
- **Label:** “Employment status”
- **Hint:** “Employed includes self-employed and part-time work.”
- **API field:** `employment_status`
- **Preprocessor column:** `EMPST31_GRP`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Employed | `employed` | `"Employed"` or `1` |
| Not employed | `not_employed` | `"Not Employed"` or `0` |

The training data counts people temporarily away from a job (0.5% of adults)
or employed only earlier in the reference period (1.1%) as not employed. The
web form does not ask about these cases.

### Usual source of care

- **Status:** Optional
- **Label:** “Is there a particular doctor's office, clinic, health center, or
  other place that you usually go to if you are sick or need advice about your
  health?”
- **API field:** `usual_source_of_care`
- **Preprocessor column:** `HAVEUS42`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Yes | `true` | `"Yes"` or `1` |
| No | `false` | `"No"` or `0` |

### Smoker

- **Status:** Optional
- **Label:** “Do you currently smoke?”
- **API field:** `smoker`
- **Preprocessor column:** `ADSMOK42`

| Web form label | API value | Pipeline |
| --- | --- | --- |
| Yes | `true` | `"Yes"` or `1` |
| No | `false` | `"No"` or `0` |

### Chronic conditions

- **Status:** Optional
- **Label:** “Have you ever been told by a doctor or other health professional
  that you had:”
- **Hint:** “Don't count conditions you only had during pregnancy.”
- **Web form:** A [checklist](#checklists) with the options below, followed by
  “None of these”.
- **API fields and preprocessor columns:** One yes/no field and one column per
  condition, with the values listed under [Checklists](#checklists).

| Web form label | API field | Preprocessor column |
| --- | --- | --- |
| High blood pressure | `hypertension` | `HIBPDX` |
| High cholesterol | `high_cholesterol` | `CHOLDX` |
| Diabetes | `diabetes` | `DIABDX_M18` |
| Coronary heart disease | `coronary_heart_disease` | `CHDDX` |
| Stroke or ministroke | `stroke` | `STRKDX` |
| Cancer of any kind | `cancer` | `CANCERDX` |
| Arthritis | `arthritis` | `ARTHDX` |
| Asthma | `asthma` | `ASTHDX` |

### Limitations and symptoms

- **Status:** Optional
- **Label:** “Do any of these apply to you?”
- **Hint:** “Only count help or difficulties caused by an impairment or a
  physical or mental health problem.”
- **Web form:** A [checklist](#checklists) with the options below, followed by
  “None of these”.
- **API fields and preprocessor columns:** One yes/no field and one column per
  option, with the values listed under [Checklists](#checklists).

| Web form label | API field | Preprocessor column |
| --- | --- | --- |
| I receive help or supervision with personal care, such as bathing, dressing, or getting around the house | `receives_personal_care_help` | `ADLHLP31` |
| I receive help or supervision using the telephone, paying bills, taking medications, preparing light meals, doing laundry, or going shopping | `receives_daily_tasks_help` | `IADLHP31` |
| I have difficulty walking, climbing stairs, lifting, or bending | `walking_limitation` | `WLKLIM31` |
| I have confusion, memory loss, or problems making decisions that interfere with daily activities | `cognitive_limitation` | `COGLIM31` |
| I had pain, aching, stiffness, or swelling around a joint in the past 12 months | `joint_pain` | `JTPAIN31_M18` |

If `arthritis` is `true`, the prediction service sets `JTPAIN31_M18` to `1`,
whatever the `joint_pain` answer. This matches the training data: the survey
skipped the joint pain question for 90% of people with arthritis, and data
preparation set their answers to Yes.

### Recent life transition

- **Status:** Not collected. The web form does not ask about it, and there is no
  API field.
- **Preprocessor column:** `RECENT_LIFE_TRANSITION`. The prediction service
  always sets it to `0` (No).

The model expects this column, but the form leaves it out for three reasons:

- **Little effect:** It has the lowest feature importance of all 27 inputs.
  Always using No only affects the 3% of adults with a recent transition. For
  them, the plan-around estimate changes by at most $10, and the safety cushion
  is typically $27 lower (validation set). See “Leaving Out Recent Life
  Transition” in the [modeling notebook](../../notebooks/2_modeling.ipynb).
- **Unclear question:** Recent marital changes and job loss count as Yes, but
  starting a new job does not. A short question would not make this clear.
- **Completion time:** Leaving it out helps keep the form close to its
  90-second goal.

## Remaining inputs

Family income still needs its own section under [Input mapping](#input-mapping).
It is optional. The notes come from earlier planning.

| Input | API field | Preprocessor column | Notes |
| --- | --- | --- | --- |
| Family income | `family_income` | `POVCAT23` | Draft question: “What is your family's total yearly income from all sources?” Dollar ranges by family size → share of the poverty line: under 100%, 100–125%, 125–200%, 200–400%, 400%+ → 1–5. The [draft ranges](technical_specifications.md#draft-family-income-ranges) have a gap ($18,100 / $18,200). Clear the selected range when family size changes. |

## Direct Python inputs

This section is for developers calling `CostPredictor` directly for core
model inference. It runs the preprocessor, model, and quantile postprocessing.

Pass `CostPredictor` a DataFrame with all 27 preprocessor columns. Use
`numpy.nan` for missing values. This path skips request validation and the
prediction service mappings.

Use `85` for `AGE23X` when the person is 85 or older. Use `1` for
`JTPAIN31_M18` when `ARTHDX` is `1`.

For categorical columns (nominal and binary), the preprocessor accepts
numerical labels and case-insensitive string labels. For example, `REGION23`
accepts `2`, `"Midwest"`, or `"midwest"`.
See [`CATEGORY_LABELS_PIPELINE`](../../src/constants.py) for the label mappings.

Physical health, mental health, and family income take numerical labels only.
