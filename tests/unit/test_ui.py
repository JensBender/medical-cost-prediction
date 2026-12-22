import pytest

from app.ui import keep_none_of_these_exclusive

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
