# Run from the project root: ./.venv-app/Scripts/python -m app.ui
# For reload mode, run ./.venv-app/Scripts/gradio app/ui.py --demo-name app

import gradio as gr


# Opt out of sending Gradio usage telemetry.
with gr.Blocks(title="Medical Cost Planner", analytics_enabled=False) as app:
    gr.Markdown("# Medical Cost Planner")

    with gr.Row():
        gr.Number(
            value="",  # Gradio 6.0.1 displays zero when value is None.
            label="Year of birth",
            placeholder="e.g. 1985",
            min_width=280,
            interactive=True,
        )
        gr.Radio(
            ["Male", "Female"],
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
            info="People in your home related to you by blood, marriage, or adoption, including yourself.",
            value=None,
            min_width=280,
            interactive=True,
        )

    gr.Dropdown(
        [
            "No Degree", "GED", "High School Diploma", "Associate's Degree",
            "Bachelor's Degree", "Master's Degree", "Doctorate or Professional (MD, JD, etc.)", "Other",
        ],
        label="Education",
        value=None,
        interactive=True,
    )


if __name__ == "__main__":
    # Keep Gradio's traffic dashboard off under our aggregate-only monitoring policy.
    app.launch(server_name="127.0.0.1", share=False, enable_monitoring=False)
