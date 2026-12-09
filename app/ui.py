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


if __name__ == "__main__":
    # Keep Gradio's traffic dashboard off under our aggregate-only monitoring policy.
    app.launch(server_name="127.0.0.1", share=False, enable_monitoring=False, css=CSS)
