# Run from the project root: ./.venv-app/Scripts/python -m app.ui
# For reload mode, run PYTHONPATH=. ./.venv-app/Scripts/gradio app/ui.py --demo-name app

import gradio as gr

from app.states import STATE_NAMES


# Stack radio options vertically so a wrapped row cannot obscure their order.
CSS = """
.stacked-radio .wrap {
    flex-direction: column;
    align-items: flex-start;
}
"""


def keep_none_of_these_exclusive(selected: list[str]) -> list[str]:
    """Prevent "None of these" from being checked together with other options."""
    # Gradio lists checked options in click order, so the last one is the newest.
    if selected and selected[-1] == "none_of_these":
        return ["none_of_these"]
    return [option for option in selected if option != "none_of_these"]


# Opt out of sending Gradio usage telemetry.
with gr.Blocks(title="Medical Cost Planner", analytics_enabled=False) as app:
    gr.Markdown("# Medical Cost Planner")

    # TODO: Once all inputs, the predict and reset buttons, and the results exist,
    # decide the page layout (desktop vs. mobile priority, input/result arrangement)
    # and revisit control types such as radios vs. dropdowns for ratings.

    with gr.Row():
        gr.Number(
            value="",  # Gradio 6.0.1 displays zero when value is None.
            label="Year of birth",
            placeholder="e.g. 1985",
            min_width=280,
            interactive=True,
        )
        gr.Radio(
            [("Male", "male"), ("Female", "female")],
            label="Sex",
            value=None,
            min_width=280,
            interactive=True,
        )

    with gr.Row():
        gr.Dropdown(
            [
                ("Private insurance (with or without public coverage)", "any_private"),
                ("Public insurance only", "public_only"),
                ("No health insurance", "uninsured"),
            ],
            label="Health insurance",
            info=(
                "Private includes employer, marketplace, Medigap, and TRICARE plans. "
                "Public includes Medicare and Medicaid."
            ),
            value=None,
            min_width=280,
            interactive=True,
        )
        gr.Dropdown(
            [(str(n), n) for n in range(1, 14)] + [("14 or more", 14)],
            label="Family size",
            info="You, your spouse or partner, and relatives you live with.",
            value=None,
            min_width=280,
            interactive=True,
        )

    gr.Dropdown(
        [
            ("No degree", "no_degree"),
            ("GED", "ged"),
            ("High school diploma", "high_school_diploma"),
            ("Associate's degree", "associate_degree"),
            ("Bachelor's degree", "bachelors_degree"),
            ("Master's degree", "masters_degree"),
            ("Doctorate or professional degree (MD, JD, etc.)", "doctorate"),
            ("Other", "other"),
        ],
        label="Education",
        value=None,
        interactive=True,
    )

    gr.Dropdown(
        [(name, code) for code, name in STATE_NAMES.items()],
        label="State",
        value=None,
        interactive=True,
    )

    gr.Dropdown(
        [
            ("Married", "married"),
            ("Widowed", "widowed"),
            ("Divorced", "divorced"),
            ("Separated", "separated"),
            ("Never married", "never_married"),
        ],
        label="Marital status",
        value=None,
        interactive=True,
    )

    gr.Radio(
        [("Employed", "employed"), ("Not employed", "not_employed")],
        label="Employment status",
        info="Employed includes self-employed and part-time work.",
        value=None,
        interactive=True,
    )

    gr.Radio(
        [("Yes", True), ("No", False)],
        label=(
            "Is there a particular doctor's office, clinic, health center, or other place "
            "that you usually go to if you are sick or need advice about your health?"
        ),
        value=None,
        interactive=True,
    )

    gr.Radio(
        [("Yes", True), ("No", False)],
        label="Do you currently smoke?",
        value=None,
        interactive=True,
    )

    health_ratings = [
        ("Excellent", "excellent"),
        ("Very good", "very_good"),
        ("Good", "good"),
        ("Fair", "fair"),
        ("Poor", "poor"),
    ]
    with gr.Row():
        gr.Radio(
            health_ratings,
            label="In general, compared to other people your age, would you say your health is:",
            value=None,
            min_width=280,
            elem_classes="stacked-radio",
            interactive=True,
        )
        gr.Radio(
            health_ratings,
            label="In general, would you say your mental health is:",
            value=None,
            min_width=280,
            elem_classes="stacked-radio",
            interactive=True,
        )

    chronic_conditions = gr.CheckboxGroup(
        [
            ("High blood pressure", "hypertension"),
            ("High cholesterol", "high_cholesterol"),
            ("Diabetes", "diabetes"),
            ("Coronary heart disease", "coronary_heart_disease"),
            ("Stroke or ministroke", "stroke"),
            ("Cancer of any kind", "cancer"),
            ("Arthritis", "arthritis"),
            ("Asthma", "asthma"),
            ("None of these", "none_of_these"),
        ],
        label=(
            "Have you ever been told by a doctor or other health professional "
            "that you had:"
        ),
        info="Don't count conditions you only had during pregnancy.",
        interactive=True,
    )

    limitations = gr.CheckboxGroup(
        [
            (
                "I receive help or supervision with personal care, such as bathing, "
                "dressing, or getting around the house",
                "receives_personal_care_help",
            ),
            (
                "I receive help or supervision using the telephone, paying bills, "
                "taking medications, preparing light meals, doing laundry, or going shopping",
                "receives_daily_tasks_help",
            ),
            (
                "I have difficulty walking, climbing stairs, lifting, or bending",
                "walking_limitation",
            ),
            (
                "I have confusion, memory loss, or problems making decisions that "
                "interfere with daily activities",
                "cognitive_limitation",
            ),
            (
                "I had pain, aching, stiffness, or swelling around a joint "
                "in the past 12 months",
                "joint_pain",
            ),
            ("None of these", "none_of_these"),
        ],
        label="Do any of these apply to you?",
        info=(
            "Only count help or difficulties caused by an impairment or a physical "
            "or mental health problem."
        ),
        interactive=True,
    )

    for checklist in (chronic_conditions, limitations):
        # Use input rather than select, which passes the selection from before the click.
        checklist.input(
            keep_none_of_these_exclusive,
            inputs=checklist,
            outputs=checklist,
            show_progress="hidden",
        )


if __name__ == "__main__":
    # Keep Gradio's traffic dashboard off under our aggregate-only monitoring policy.
    app.launch(server_name="127.0.0.1", share=False, enable_monitoring=False, css=CSS)
