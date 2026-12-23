import pytest

from app.schemas import PredictionInput
from app.ui import chronic_conditions, keep_none_of_these_exclusive, limitations

pytestmark = pytest.mark.unit


# Gradio lists checked options in click order, so the last one is the newest.
@pytest.mark.parametrize(
    "selected, expected_selection",
    [
        pytest.param(
            ["diabetes", "asthma", "none_of_these"], ["none_of_these"],
            id="none_of_these_checked_after_conditions",
        ),
        pytest.param(
            ["none_of_these", "diabetes"], ["diabetes"],
            id="condition_checked_after_none_of_these",
        ),
        pytest.param(
            ["diabetes", "asthma"], ["diabetes", "asthma"],
            id="only_conditions_checked",
        ),
        pytest.param([], [], id="nothing_checked"),
    ],
)
def test_none_of_these_cannot_be_combined_with_other_options(
    selected, expected_selection,
):
    assert keep_none_of_these_exclusive(selected) == expected_selection


# Checklist option values in app/ui.py must match field names in app/schemas.py.
@pytest.mark.parametrize(
    "checklist",
    [
        pytest.param(chronic_conditions, id="chronic_conditions"),
        pytest.param(limitations, id="limitations"),
    ],
)
def test_checklist_options_are_prediction_input_fields(checklist):
    option_values = [value for _, value in checklist.choices]

    assert option_values[-1] == "none_of_these"
    # For sets, <= checks that every item on the left is also on the right
    # (the right can include more).
    assert set(option_values[:-1]) <= set(PredictionInput.model_fields)
