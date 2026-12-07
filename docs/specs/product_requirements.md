# Product Requirements Document (PRD)
| **Project Name** | Medical Cost Prediction |
| :--- | :--- |
| **Status** | Model Development |
| **Created** | 2025-12-05 |
| **Last Updated** | 2026-11-09 |
| **Data Source** | Medical Expenditure Panel Survey (MEPS) |


## Executive Summary
The **Medical Cost Planner** is a consumer-facing web application that uses machine learning to predict annual out-of-pocket healthcare costs.

**The Problem:** Healthcare pricing is a "black box." While insurance portals show prices for individual treatments (e.g., an MRI), consumers lack tools to predict their total expected costs for the year. Existing calculators are often too generic (ignoring health conditions) or too complex (requiring specific procedure codes).

**Our Solution:** A personalized forecasting tool based on accessible inputs. Users simply enter demographic and health details such as age, insurance status, and chronic conditions to receive a cost estimate for the upcoming year. This empowers users to make data-driven decisions for FSA/HSA contributions and emergency planning.

**How it works:** The web app is powered by a machine learning model trained on the Medical Expenditure Panel Survey (MEPS), the gold standard for U.S. healthcare data. By analyzing what people with similar demographic and health profiles actually spent, our model learns real-world cost patterns and translates them into actionable financial insights without requiring complex medical records.


## User Personas
| Persona | Description | Primary Need |
| :--- | :--- | :--- |
| **The Open Enrollment Planner** | Employees deciding how much to contribute to FSAs/HSAs during open enrollment. | "Should I contribute $1,000 or $3,000?" |
| **The Budgeter** | Individuals with tight budgets needing to anticipate potential medical expenses. | "How much cushion should I set aside for a higher-cost year?" |
| **The Newly Diagnosed** | Users recently diagnosed with a chronic condition (e.g., Diabetes). | "How does this diagnosis impact my financial bottom line?" |
| **The Gig Worker** | Uninsured or underinsured individuals weighing coverage options. | "What's the financial risk of skipping coverage vs. buying a plan?" |
| **The Caregiver** | The "sandwich generation" estimating costs for an elderly parent. | "How much should I budget for my parent's healthcare?" |


## User Flow
```
┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│  1. LAND ON  │      │ 2. FILL OUT  │      │  3. VIEW     │
│     PAGE     │─────▶│     FORM     │────▶│   RESULTS    │
└──────────────┘      └──────────────┘      └──────────────┘
       │                     │                     │
  See headline,        Answer a few          See cost range,
  understand value     quick questions       cost drivers,
  proposition          (< 90 seconds)        benchmarks
```

**Happy Path:** User lands → fills out form → sees prediction → leaves with actionable number for budgeting.

**Edge Cases:**
| Scenario | System Response |
| :--- | :--- |
| User skips optional inputs | Imputation applied (median/mode); prediction proceeds; missing-input note displayed |
| High predicted uncertainty | Dynamic high-uncertainty guidance displayed when predicted tail risk or interval width crosses model-version thresholds |
| Predicted cost = $0 | Valid result; display "minimal expected costs" messaging |
| Uninsured user | Note that OOP ≈ total cost |
| Server error / timeout | Display friendly error message; suggest retry |


## Competitive Positioning

### Market Gap
Current tools are either too complex or their predictions are too generic. No existing solution is easy to use, delivers personalized predictions, and is powered by machine learning (ML).

1.  **Procedure Estimators** (FAIR Health, Bluebook): Too specific. Great for checking the price of one MRI, useless for budgeting a whole year.
2.  **Premium Calculators** (KFF, Exchanges): Too broad. They estimate insurance bills, not medical spending.
3.  **FSA/HSA Calculators** (FSAFEDS): Circular logic. They ask you to input your expected costs, the very number you are trying to find.

**Closest Competitor:** The KFF Household Health Spending Calculator uses broad demographic averages (e.g., "Health: Good vs. Bad"). It ignores important details like specific health conditions and produces generic estimates that fail to capture the complex interactions of multiple risk factors in individual users.

### Our Differentiation
We stand apart as the first consumer-centric planner for out-of-pocket healthcare costs. By leveraging machine learning, we prioritize ease of use without compromising predictive performance.

| **Our ML Approach** | **Competitor Approaches** |
| :--- | :--- |
| **Personalized Model**: Trained on 28k+ real profiles (MEPS). | **Averages**: Broad demographic buckets. |
| **Granular Health Inputs**: Specific conditions (Diabetes, Hypertension) & 5-point health scales. | **Binary**: Often just "Good" vs. "Poor". |
| **Explainable**: SHAP values reveal *why* costs are high (e.g., "Tobacco use: +$500"). | **Black Box**: No context provided. |
| **Probabilistic**: Output includes a 25th-75th percentile typical range and a 90th percentile budget-safe estimate. | **Deterministic**: Single point estimates that imply false precision. |
| **Frictionless**: Quick, easy, and free to use, no login required. | **High Friction**: Requires CPT codes, logins, or deep insurance knowledge. |

### UX-First Rationale
**Simplicity > Perfection**: Users need a "ballpark" estimate for decision making (e.g., $1k vs $3k FSA contribution), not a medical bill audit. Form completion in **under 90 seconds** is a soft goal. Related inputs are grouped into checklists to keep the form easy to complete. User effort and completion time matter more than a strict input feature count.


## Out of Scope
The following are explicitly **not** part of this project:

| Category | What's Excluded | Rationale |
| :--- | :--- | :--- |
| **Population** | Children (< 18 years) | MEPS pediatric data has different cost drivers; adult-focused MVP product release. See [Future Consideration](#future-considerations). |
| **Population** | Family/household aggregation | Predicts individual costs only; users can run multiple times |
| **Features** | Specific procedure predictions | We predict annual totals, not "How much will my MRI cost?" |
| **Features** | Insurance plan comparison | We don't recommend plans; users input their current plan |
| **Features** | Historical trends / user tracking | No user accounts, no longitudinal user records, and no default collection of follow-up actual spend |
| **Integrations** | Insurance portal integration | No API connections to external systems |
| **Integrations** | Medical record imports | Users self-report; no clinical data ingestion |
| **Data** | Real-time pricing data | Model uses MEPS survey data, not live cost databases |
| **Compliance** | HIPAA-regulated data handling | Not applicable — no PHI collected; user-provided inputs are self-reported, anonymous, and not stored |


## Functional Requirements

### User Inputs
> **MVP Decision:** Retain the current feature set. Consider feature reduction only if user testing shows that completing the form takes substantially longer than 90 seconds and harms the user experience.

**UX Budget:**
* Completion Time Goal: < 90 seconds (soft goal)
* Planned UI interactions: 16

The UI must be a simple form on a single page. A multi-select checklist (e.g., chronic conditions) counts as one UI interaction. User inputs are mapped to MEPS variables with correct temporal alignment (beginning-of-year status for prospective prediction).

Plan one optional question that covers both marital and employment changes.

See the [prediction inputs specification](prediction_inputs.md) for supported
inputs, value ranges, and conversions across the web UI, API, and preprocessor. The
[candidate features document](technical_specifications.md#candidate-features)
and [feature research](../research/candidate_features.md) explain why each
feature is included.

**Single-Selection Interactions** (14 UI interactions)
| ID | UI Label | UI Question | UI Element | Value Range | MEPS Variable |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **IN-01** | Birth year | Year of birth | `gr.Number` | Year of birth. The person must be aged 18–125 on December 31 of the current year. | `AGE23X` |
| **IN-02** | Sex | Sex | `gr.Radio` | ["Male", "Female"] | `SEX` |
| **IN-03** | State | State of residence | `gr.Dropdown` | ["Alabama", "Alaska", "Arizona", ...] (50 states + DC) | `REGION23` (Mapped from State) |
| **IN-04** | Marital status | Marital status | `gr.Dropdown` | ["Married", "Widowed", "Divorced", "Separated", "Never married"] | `MARRY31X_GRP` |
| **IN-04b** | Recent life transition | Ask about recent changes in marital status or employment. Exact wording and time period to decide. | To decide | Optional. Yes if either kind of change applies. | `RECENT_LIFE_TRANSITION` |
| **IN-05a** | Family size | Family size | `gr.Dropdown` | 1–13, 14 or more | `FAMSZE23` |
| **IN-05b** | Family income | What is your family's total yearly income from all sources? | `gr.Dropdown` | Dynamic ranges based on family size (IN-05a). Map to 2023 family-income categories relative to the poverty line. | `POVCAT23` |
| **IN-06** | Education | Education | `gr.Dropdown` | ["No degree", "GED", "High school diploma", "Associate's degree", "Bachelor's degree", "Master's degree", "Doctorate or professional degree (MD, JD, etc.)", "Other"] | `HIDEG` |
| **IN-07** | Employment status | What is your current employment status? | `gr.Dropdown` | ["Employed", "Not employed"] | `EMPST31_GRP` |
| **IN-08** | Health insurance | Health insurance | `gr.Dropdown` | ["Private insurance (with or without public coverage)", "Public insurance only", "No health insurance"] | `INSCOV23` |
| **IN-09** | Physical health | Compared with others your age, how would you rate your overall health? | `gr.Radio` | ["Excellent", "Very good", "Good", "Fair", "Poor"] | `RTHLTH31` |
| **IN-10** | Mental health | In general, how would you rate your mental health? | `gr.Radio` | ["Excellent", "Very good", "Good", "Fair", "Poor"] | `MNHLTH31` |
| **IN-11** | Usual source of care | Is there a particular doctor's office, clinic, health center, or other place you usually go if you are sick or need medical advice? | `gr.Radio` | ["Yes", "No"] | `HAVEUS42` |
| **IN-12** | Smoker | Do you currently smoke? | `gr.Radio` | ["Yes", "No"] | `ADSMOK42` |

**Multi-Selection Interactions** (2 UI interactions, 13 inputs)

Users can skip either checklist. Whether to offer a **None of these** choice
is still open.

| ID | UI Label | UI Question | UI Element | Options | MEPS Variables |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **IN-13** | Chronic conditions checklist (8 inputs) | Have you ever been told by a doctor or other health professional that you: | `gr.CheckboxGroup` | (1) have hypertension, also called high blood pressure, (2) have high cholesterol, (3) have diabetes or sugar diabetes, (4) have coronary heart disease, (5) had a stroke, (6) had cancer or a malignancy of any kind, (7) have arthritis, (8) have asthma | `HIBPDX`, `CHOLDX`, `DIABDX_M18`, `CHDDX`, `STRKDX`, `CANCERDX`, `ARTHDX`, `ASTHDX` |
| **IN-14** | Limitations and symptoms checklist (5 inputs) | Do any of the following apply to you? | `gr.CheckboxGroup` | (1) I receive help or supervision with personal care such as bathing, dressing, or getting around the house, (2) I receive help or supervision with using the telephone, paying bills, taking medications, preparing light meals, doing laundry, or going shopping, (3) I have serious difficulty walking or climbing stairs, (4) I have serious difficulty concentrating, remembering, or making decisions, (5) During the past 12 months, I had pain, aching, stiffness, or swelling in or around a joint | `ADLHLP31`, `IADLHP31`, `WLKLIM31`, `COGLIM31`, `JTPAIN31_M18` |


### Prediction Engine
| ID | Requirement | Details |
| :--- | :--- | :--- |
| **FR-01** | **Imputation** | If optional fields are skipped, default to the mode for categorical features and the median for numerical features. |
| **FR-02** | **Medical-Cost Inflation Adjustment** | Adjust all displayed medical-cost amounts from 2023 to current dollars using medical-cost inflation. This includes the plan around amount, prediction range, safety cushion, comparison benchmarks, and SHAP impacts. |
| **FR-03** | **Cost Range** | Generate 25th–75th percentile range (typical range) and 90th percentile (budget-safe estimate) to communicate prediction uncertainty. Never output a single point estimate. |
| **FR-04** | **Cost Drivers** | Compute SHAP values for the plan-around estimate to explain which input features moved the model estimate higher or lower. Display the five largest contributions as inflation-adjusted dollar impacts. |
| **FR-05** | **Comparison Benchmarks** | Compare user's prediction to (1) the typical American and (2) the typical person in their age group. Pre-compute weighted median benchmarks from the MEPS training set. |
| **FR-06** | **Planning Note Policy** | Generate actionable planning notes for risks of substantial underbudgeting identified through predicted costs or subgroup evaluation, missing optional inputs, and public insurance policy changes. |

### Result Display
| ID | Component | Description | UI Element | Example |
| :--- | :--- | :--- | :--- | :--- |
| **UI-01** | **Cost Summary** | Large, prominent display of the plan-around estimate, typical range, and safety cushion. | `gr.Markdown` | "**Your Estimated Yearly Out-of-Pocket Costs:** **Plan around:** $1,350, **Typical range:** $520–$2,400, **Safety cushion:** $5,200" |
| **UI-02** | **Cost Drivers** | The five answers with the largest absolute SHAP contributions to the plan-around estimate, shown in current dollars. | `gr.Markdown` | **These five answers contributed most to your plan-around estimate:** "Age: 68, +$480; Diabetes: Yes, +$370; Physical health: Good, -$90" |
| **UI-03** | **Comparison Benchmarks** | Bar chart comparing the user with national and age-group benchmarks. | `gr.Plot` | "Typical American: $248 vs. Typical for ages 35-49: $170"<br> |
| **UI-04** | **Limitations Notice** | Always-on guidance to help users interpret their prediction and understand the rare-tail limitation. | `gr.Markdown` | "**About this estimate**<br>This is a planning estimate of yearly out-of-pocket costs for one adult, not a specific medical bill. It uses 2023 U.S. survey data, adjusted to current dollars. Premiums and over-the-counter costs are excluded. New diagnoses, accidents, hospital stays, or your insurance plan’s rules can make actual costs higher." |
| **UI-05** | **Planning Note** | Dynamic planning note displayed only when it is actionable and based on the current prediction or selected user inputs. | `gr.Markdown` | "**Planning note**<br>Costs for profiles like yours can vary a lot. To reduce the risk of underbudgeting, consider planning closer to the safety cushion." |
| **UI-06** | **Permanent Footer** | Always-visible disclaimer at the bottom of the page. Covers legal liability and data aging limitations. | `gr.Markdown` | *"Not intended as medical, financial, or legal advice. Based on 2023 U.S. national survey data."* |

### Prediction Period

**Decision:** The app estimates out-of-pocket costs for one year without naming a calendar year or start date.

- Results describe costs as "yearly" (UI-01, UI-04).
- Age is `current_year - birth_year`, the age at the end of the current year (IN-01).
- Inflation adjustment uses the latest month's prices, without projecting future inflation (FR-02).

**Rationale:**

- The model learned calendar-year totals (`TOTSLF23`), with age at the end of that year (`AGE23X`). It estimates a year of costs for a profile, not costs for a specific period.
- Users plan for the upcoming year during open enrollment (October–December) and for the current year early in the year. "Yearly" fits both.
- Naming a year or a 12-month window would imply more precision than the data supports. The choice of year would change only age, by at most one year, and the inflation adjustment, and projecting inflation would add uncertainty. For users planning the upcoming year, the resulting underestimate is small compared with the typical range.
- More explanation would add text most users won't read (see [UX-First Rationale](#ux-first-rationale)).

### Planning Note Policy
Planning notes explain relevant prediction limitations and suggest a practical action. Guidance to consider planning closer to the safety cushion is shown for:

- **High predicted costs:** Actual high spenders showed substantial underprediction. Since actual costs are unknown at prediction time, predicted Q90 is used as a proxy for identifying users who may face high costs.
- **Poor mental health, low income, or doctorate holders:** These groups showed typical-range undercoverage, with much larger typical misses above the range than below it. This makes underbudgeting the more consequential concern and motivates additional planning guidance.

Either condition sets `UNDERBUDGETING_RISK` and shows the shared planning note.

| Warning Flag | Trigger | User-Facing Guidance |
| :--- | :--- | :--- |
| `UNDERBUDGETING_RISK` | Predicted safety cushion (`q90`) meets or exceeds the fixed validation-derived high-cost cutoff, or supplied answers indicate poor mental health, low income, or a doctorate degree | Show a note suggesting planning closer to the safety cushion. Do not name the subgroup, to avoid stigmatization. |
| `MISSING_OPTIONAL_INPUTS` | One or more optional inputs are skipped and imputed | Explain that typical training values were used and that more complete inputs may make the estimate more tailored |
| `PUBLIC_INSURANCE_POLICY_CHANGE` | User selects public-only coverage | Explain that policy changes after 2023, especially Medicare drug-cost caps, may lower actual costs compared with estimates based on 2023 survey data |

The always-on limitations notice remains the primary way to communicate that rare high-cost events cannot always be identified from pre-year user inputs.

Show each triggered note once in a single compact panel below the estimates. Keep the always-on scope disclaimer separate.

## Non-Functional Requirements

### Privacy & Security
| ID | Requirement | Details |
| :--- | :--- | :--- |
| **NFR-01** | Ephemeral Sessions | No user data written to disk or database. All inputs remain in browser/RAM session state only. |
| **NFR-02** | No PII Collection | No names, emails, addresses, or social security numbers shall be requested. |
| **NFR-03** | Aggregate Monitoring Only | Monitoring for the MVP product release may use aggregate, non-identifying counters for app health, completion rate, input drift, and prediction drift. By default, do not persist user-level input rows, predictions, SHAP explanations, app-level IP logs, user-agent logs, or session identifiers. |

**Hosting Boundary:** The planned Hugging Face Hub and Hugging Face Spaces deployment may involve provider-level infrastructure logging under Hugging Face's own policies. The product privacy promise is that the Medical Cost Planner app does not intentionally collect, persist, expose, or join IP addresses, user agents, session identifiers, user-provided inputs, per-user predictions, or SHAP explanations for model monitoring.

### Performance & Usability
| ID | Requirement | Details |
| :--- | :--- | :--- |
| **NFR-04** | Latency | For requests that include a SHAP explanation, P95 prediction request latency (server-side) must be < 1 second under subsequent-call conditions on the target hardware. Measure first-call latency separately. Target end-to-end latency (user-perceived) is ~3 seconds. |
| **NFR-05** | Responsive Design | Expect ~65% desktop, ~35% mobile (typical for Hugging Face Spaces). Gradio handles responsive layouts natively. Ensure form inputs remain usable on smaller screens. |
| **NFR-06** | Fallback Mode | If user skips an input, display informative message or impute value. |


## UI/UX Guidelines

| Aspect | Guideline | Gradio Implementation |
| :--- | :--- | :--- |
| **Tone** | Helpful, calm, non-judgmental. Avoid medical jargon (e.g., "High blood pressure" not "Hypertension"). | Use plain language in all UI text elements. |
| **Casing** | Sentence case for all labels, hints, and options. Capitalize only the first word, proper nouns, and acronyms. | Applies to labels, `info` hints, and choice labels. |
| **Visuals** | Trust-building colors (Blues/Greens). Clean, modern design. | Use `gr.themes.Soft()` or custom CSS via `gr.Blocks(css=...)`. |


## Technical Approach
For technical implementation details such as data preprocessing, machine learning modeling, and web app deployment, see [Technical Specifications](./technical_specifications.md).


## Success Metrics
*   **Predictive Performance:** Median Absolute Error (MdAE) for the median/q50 estimate on the unseen test set is < $500. This is the hard release gate for the MVP; the MVP product launch performance target is < $350 on test.
*   **Interval Calibration:** Predicted ranges must demonstrate high reliability:
    *   **Typical Range (25th–75th%):** 50% ± 5% of actual costs fall within the predicted range.
    *   **Safety Cushion (90th%):** 90% ± 5% of actual costs fall below the predicted budget-safe estimate.
*   **Interval Width:** Prediction intervals should be narrow enough to support decisions. The model should not meet coverage targets by returning overly wide ranges for most users.
*   **Stratified Reliability:** Report MdAE and interval coverage by cost tier (e.g., low, middle, high) and key user groups before launch to confirm that strong overall metrics are not hiding weak subgroup performance.
*   **Privacy-Preserving Monitoring:** After launch, monitor aggregate app health, completion rate, input drift, prediction drift, and warning-flag rates without retaining user-level records, app-level IP addresses, user agents, or session identifiers.  Aggregate counters should be created during prediction handling and stored only as bucketed counts, not by saving individual rows for later aggregation. True post-launch calibration requires observed annual out-of-pocket spending and is out of scope for the privacy-first MVP product release.
*   **Completion Rate:** > 70% of users who enter at least one value (e.g., select an age) successfully generate a cost prediction.
*   **User Satisfaction:** Positive sentiment on "Was this helpful?" feedback (optional).


## Risk Assessment & Mitigation
| Risk | Example | Mitigation Strategy |
| :--- | :--- | :--- |
| **Outlier Prediction** | Model predicts extreme costs ($100k+) for a standard user. | Consider implementing display guardrails such as a model-version cap plus `UNDERBUDGETING_RISK`, so the user sees a planning note rather than a falsely precise extreme number. |
| **Bias/Fairness** | Model consistently under-predicts needs for low-income users due to historical access barriers. | Perform a fairness audit, document subgroup caveats, and provide user-facing planning notes based on the current prediction or selected user inputs. |
| **Data Aging** | 2023 data becomes outdated. | Display permanent footer (UI-06) and limitations notice (UI-04). Use the medical-cost inflation adjustment in FR-02 to keep displayed estimates in current dollars. |
| **Policy Changes** | Policy changes enacted after 2023 data collection (e.g., Medicare Part D $2k cap, ACA marketplace adjustments) create systemic over/under-prediction for specific insurance groups. | Covered by permanent footer (UI-06). For Medicare/Medicaid users, show the `PUBLIC_INSURANCE_POLICY_CHANGE` planning note. |
| **Unobserved Outcomes** | App users usually will not return one year later with reliable actual out-of-pocket spending, and collecting linked follow-up outcomes would weaken the anonymous, zero-retention privacy promise. | Do not claim production calibration from default app telemetry. Use aggregate drift monitoring only to detect shifts in usage and predictions. Evaluate true calibration by testing the deployed model on future MEPS survey years when available, or through a separately approved opt-in study. |


## Future Considerations  
The following features and improvements are planned for future releases beyond the MVP product release:

**Two-Part (Hurdle) Modeling**  
*   **Goal**: Improve accuracy for users with zero or very low expected medical spending.
*   **Technical Strategy**: Implement a **Two-Part Model** to handle zero-inflation in healthcare costs:
    *   **Part 1 (Classifier)**: Predict the probability that a user will have *any* out-of-pocket costs (Cost > $0 vs. Cost = $0).
    *   **Part 2 (Regressor)**: For those predicted to have costs, predict the specific dollar amount.
*   **Value**: This approach prevents the model from "averaging" zero-cost and high-cost users together, which can lead to biased estimates for healthy individuals.

**Optional Outcome Study for True Calibration Monitoring**  
*   **Goal**: Measure real-world calibration against actual annual out-of-pocket spending if the product strategy ever changes to support collecting data on actual out-of-pocket costs one year later.
*   **Privacy Constraint**: This is not part of the MVP product release. It would require explicit opt-in, clear consent language, data minimization, retention limits, and a review of whether the product still satisfies the anonymous/no-account positioning.
*   **Feasibility Caveat**: User-reported annual spend is likely noisy because MEPS derives `TOTSLF23` through detailed event and payment questions. A lightweight recall question may be useful for directional research but should not be treated as MEPS-equivalent ground truth.
*   **Default Alternative**: When a future MEPS full-year file becomes available, run the deployed model on the newer survey year and repeat the same weighted metrics and subgroup audit. Treat retraining or recalibration as a separate model-refresh decision if caveats persist or worsen.

**Support for Under 18 Population**  
*   **Rationale for 18+ in current model**:
    *   **Distinct Cost Drivers**: Pediatric costs are driven by development, vaccinations, and acute illness, whereas adult costs are driven by chronic disease and aging.
    *   **Feature Incompatibility**: Key adult predictors (e.g., Marital Status, Employment, Education) are inapplicable to children, necessitating a different feature set.
    *   **Data Constraints**: Many MEPS chronic condition variables are only recorded for respondents aged 18+.
    *   **Model Precision**: A unified 0–85 model risks lower accuracy by conflating two very different healthcare utilization patterns. 
*   **Goal**: Expand the app to support users under the age of 18.
*   **Technical Strategy**: Implement a **Two-Model Architecture**.
    *   **Adult Model (18+)**: Continue using the current model specialized for chronic disease and aging drivers.
    *   **Pediatric Model (< 18)**: Train a separate model using child-specific features (e.g., asthma, ADHD, well-child visits, and birth-related costs).
*   **UX/UI Impact**: Add an initial age selection that dynamically adjusts the rest of the form questions (e.g., hiding "Employment", "Education", and "Marital Status" for children).


## Appendix

### Policy Changes (2024-2026)
Since the collection of the 2023 MEPS data, key policy changes have been enacted that affect out-of-pocket costs. This section documents these changes for awareness and transparency.

**Note**: The app predicts **total out-of-pocket costs** (`TOTSLF23`), not costs itemized by category. This limits our ability to apply policy-specific hard caps (e.g., prescription drug cap). The medical-cost inflation factor in FR-02 accounts for broad changes in medical costs, it does not model insurance plan or policy changes.

**1. Inflation Reduction Act (IRA) - Medicare Part D**
*   **2025 Change**: Annual out-of-pocket cap of **$2,000** for prescription drugs for Medicare Part D beneficiaries.
*   **Impact**: Model may over-predict costs for Medicare users with high prescription spending, as 2023 training data includes seniors who spent >$2,000 on drugs.
*   **Mitigation**: Display the `PUBLIC_INSURANCE_POLICY_CHANGE` planning note for "Public (Medicare/Medicaid)" users: *"Recent public insurance policy changes, especially Medicare prescription drug cost caps, may lower actual costs for some users compared with this estimate."*

**2. ACA Marketplace Adjustments**
*   **Cost Sharing Limits**: For 2025, the maximum out-of-pocket limit is **$9,200** (individual) for ACA marketplace plans.
*   **Subsidy Expiration Risk**: Enhanced premium tax credits expire December 31, 2025. If not renewed, unsubsidized premiums could increase significantly in 2026.
*   **Mitigation**: Covered by permanent footer (UI-06). Cannot apply hard cap because app does not differentiate marketplace from employer insurance within the "Private" insurance category.

**3. Medicare Part B Increases**
*   **Deductibles**: Increased to $257 in 2025 (up from $226 in 2023).
*   **Premiums**: Standard premium rose to $185.00/month in 2025 (up from $164.90 in 2023).
*   **Mitigation**: Do not make a separate Part B adjustment. The target excludes premiums, and the medical-cost inflation factor is not a policy-specific model of deductibles or benefits. Retain the general policy-change limitation notice where relevant.

### Glossary
| Term | Definition |
| :--- | :--- |
| **FSA** | Flexible Spending Account. Employer-sponsored account for tax-free healthcare savings. "Use it or lose it" annually. |
| **HSA** | Health Savings Account. Tax-advantaged account for healthcare expenses. Funds roll over year to year. |
| **MdAE** | Median Absolute Error. Primary evaluation metric measuring the median difference between predicted and actual costs. |
| **MEPS** | Medical Expenditure Panel Survey. Federal survey by the Agency for Healthcare Research and Quality tracking U.S. healthcare utilization and expenditures. |
| **Model Artifact** | The serialized trained model/pipeline used for inference. It is not the product by itself. |
| **MVP Product Release** | The first end-to-end releasable version of the Medical Cost Planner, including the selected model artifact, prediction service, user-facing app, privacy behavior, disclaimers, and deployment configuration. |
| **Noninstitutionalized Civilian Population** | The specific U.S. population segment represented by MEPS. Includes people in households and dorms; **excludes** active-duty military and people in institutions (nursing homes, prisons). |
| **Out-of-Pocket (OOP)** | Healthcare costs paid directly by the patient (deductibles, copays, coinsurance). Excludes premiums. |
| **Prediction Service** | The inference/API layer that validates user inputs, calls the model artifact, applies post-processing, and returns prediction outputs to the app. |
| **Product** | The user-facing Medical Cost Planner experience and promise, not just the machine-learning model. |
| **SHAP** | SHapley Additive exPlanations. Method for explaining ML predictions by showing each feature's contribution. |
| **TOTSLF23** | MEPS variable representing total out-of-pocket healthcare expenditure for 2023. |

### Related Documentation
*   [U.S. Healthcare Costs Guide](./us_healthcare_costs_guide.md): Primer on U.S. healthcare payment structures, terminology, and why Americans need to predict out-of-pocket costs.
*   [ML with MEPS](./ml_with_meps.md): Literature review of existing machine learning projects using MEPS data, informing competitive positioning.
*   [Technical Specifications](./technical_specifications.md): Implementation details for data preprocessing, machine learning modeling, and web app deployment.
