import pytest

from app.schemas import PredictionInput
from app.ui import chronic_conditions, limitations

pytestmark = pytest.mark.unit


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
