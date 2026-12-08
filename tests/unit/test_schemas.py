from datetime import date
from typing import get_args

import pytest
from pydantic import ValidationError

from app.schemas import PredictionInput, StateCode
from app.states import STATE_NAMES

pytestmark = pytest.mark.unit


@pytest.fixture
def current_year(monkeypatch):
    class FixedDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 1, 1)

    monkeypatch.setattr("app.schemas.date", FixedDate)


@pytest.fixture
def valid_prediction_input(current_year):
    return {
        "birth_year": 1984,
        "sex": "female",
        "insurance_status": "any_private",
        "family_size": 2,
        "education": "bachelors_degree",
    }


@pytest.mark.parametrize(
    "birth_year, expected_age",
    [
        pytest.param(1984, 42, id="typical_age"),
        pytest.param(2008, 18, id="minimum_age"),
        pytest.param(1940, 86, id="above_model_age_cap"),
        pytest.param(1901, 125, id="maximum_age"),
    ],
)
def test_prediction_input_derives_age_from_birth_year(
    valid_prediction_input, birth_year, expected_age,
):
    # Someone born in 2008 gets age 18, even if their birthday is after
    # January 1, 2026. We use age at the end of the year.
    prediction_input = valid_prediction_input.copy()
    prediction_input["birth_year"] = birth_year

    validated_input = PredictionInput.model_validate(prediction_input)

    assert validated_input.birth_year == birth_year
    assert validated_input.age == expected_age


@pytest.mark.parametrize(
    "birth_year, expected_error_type, expected_error_context",
    [
        pytest.param(2009, "less_than_equal", {"le": 2008}, id="below_minimum_age"),
        pytest.param(1900, "greater_than_equal", {"ge": 1901}, id="above_maximum_age"),
    ],
)
def test_prediction_input_raises_birth_year_errors_with_range_details(
    valid_prediction_input, birth_year, expected_error_type, expected_error_context,
):
    prediction_input = valid_prediction_input.copy()
    prediction_input["birth_year"] = birth_year

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    validation_errors = validation_error_info.value.errors()
    assert len(validation_errors) == 1
    birth_year_error = validation_errors[0]
    assert birth_year_error["loc"] == ("birth_year",)
    assert birth_year_error["type"] == expected_error_type
    assert birth_year_error["ctx"] == expected_error_context


def test_prediction_input_raises_birth_year_and_family_size_range_errors(
    valid_prediction_input,
):
    # Check that our custom birth-year validation error is collected alongside
    # a built-in range error from another input, using family size as an example.
    prediction_input = valid_prediction_input.copy()
    prediction_input["birth_year"] = 2009
    prediction_input["family_size"] = 0

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    errors = validation_error_info.value.errors()
    assert len(errors) == 2
    assert {(error["loc"], error["type"]) for error in errors} == {
        (("birth_year",), "less_than_equal"),
        (("family_size",), "greater_than_equal"),
    }


@pytest.mark.parametrize(
    "family_size",
    [
        pytest.param(1, id="minimum"),
        pytest.param(15, id="above_model_cap"),
        pytest.param(20, id="maximum"),
    ],
)
def test_prediction_input_accepts_family_size_in_range(
    valid_prediction_input, family_size,
):
    prediction_input = valid_prediction_input.copy()
    prediction_input["family_size"] = family_size

    validated_input = PredictionInput.model_validate(prediction_input)

    assert validated_input.family_size == family_size


@pytest.mark.parametrize(
    "family_size, expected_error_type",
    [
        pytest.param(0, "greater_than_equal", id="below_minimum"),
        pytest.param(21, "less_than_equal", id="above_maximum"),
    ],
)
def test_prediction_input_rejects_family_size_out_of_range(
    valid_prediction_input, family_size, expected_error_type,
):
    prediction_input = valid_prediction_input.copy()
    prediction_input["family_size"] = family_size

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    errors = validation_error_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("family_size",)
    assert errors[0]["type"] == expected_error_type


@pytest.mark.parametrize("field_name", ["birth_year", "family_size"])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(42.5, id="fractional_number"),
        pytest.param(42.0, id="integer_as_float"),
        pytest.param("42", id="numeric_string"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="none"),
    ],
)
def test_prediction_input_requires_integer_types_for_integer_fields(
    valid_prediction_input, field_name, value,
):
    prediction_input = valid_prediction_input.copy()
    prediction_input[field_name] = value

    with pytest.raises(ValidationError) as exc_info:
        PredictionInput.model_validate(prediction_input)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == (field_name,)
    assert errors[0]["type"] == "int_type"


def test_prediction_input_rejects_age_as_input(valid_prediction_input):
    prediction_input = valid_prediction_input.copy()
    prediction_input["age"] = 42

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    errors = validation_error_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("age",)
    # extra="forbid" in the model config rejects undeclared inputs.
    assert errors[0]["type"] == "extra_forbidden"


def test_prediction_input_rejects_misspelled_required_field(current_year):
    prediction_input = {
        "birth_yaer": 1984,
        "sex": "female",
        "insurance_status": "any_private",
        "family_size": 2,
        "education": "bachelors_degree",
    }

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    errors = validation_error_info.value.errors()
    assert len(errors) == 2
    assert {(error["loc"], error["type"]) for error in errors} == {
        (("birth_yaer",), "extra_forbidden"),
        (("birth_year",), "missing"),
    }


@pytest.mark.parametrize(
    "field_name, value",
    [
        pytest.param("sex", "female", id="sex_female"),
        pytest.param("sex", "male", id="sex_male"),
        pytest.param("insurance_status", "any_private", id="insurance_any_private"),
        pytest.param("insurance_status", "public_only", id="insurance_public_only"),
        pytest.param("insurance_status", "uninsured", id="insurance_uninsured"),
        pytest.param("education", "no_degree", id="education_no_degree"),
        pytest.param("education", "ged", id="education_ged"),
        pytest.param("education", "high_school_diploma", id="education_high_school_diploma"),
        pytest.param("education", "associate_degree", id="education_associate_degree"),
        pytest.param("education", "bachelors_degree", id="education_bachelors_degree"),
        pytest.param("education", "masters_degree", id="education_masters_degree"),
        pytest.param("education", "doctorate", id="education_doctorate"),
        pytest.param("education", "other", id="education_other"),
        pytest.param("state", "CA", id="state_california"),
        pytest.param("state", "DC", id="state_district_of_columbia"),
    ],
)
def test_prediction_input_accepts_supported_category_values(
    valid_prediction_input, field_name, value,
):
    prediction_input = valid_prediction_input.copy()
    prediction_input[field_name] = value

    validated_input = PredictionInput.model_validate(prediction_input)

    assert getattr(validated_input, field_name) == value


@pytest.mark.parametrize(
    "field_name, value",
    [
        pytest.param("sex", None, id="sex_none"),
        pytest.param("sex", "", id="sex_empty_string"),
        pytest.param("sex", "unknown_category", id="sex_unknown_category"),
        pytest.param("sex", "Female", id="sex_wrong_case"),
        pytest.param("sex", 0, id="sex_pipeline_code"),
        pytest.param("insurance_status", None, id="insurance_none"),
        pytest.param("insurance_status", "", id="insurance_empty_string"),
        pytest.param("insurance_status", "unknown_category", id="insurance_unknown_category"),
        pytest.param("insurance_status", "Any Private", id="insurance_pipeline_label"),
        pytest.param("insurance_status", 1, id="insurance_pipeline_code"),
        pytest.param("education", None, id="education_none"),
        pytest.param("education", "", id="education_empty_string"),
        pytest.param("education", "unknown_category", id="education_unknown_category"),
        pytest.param("education", "Bachelor's", id="education_pipeline_label"),
        pytest.param("education", 4, id="education_pipeline_code"),
        pytest.param("state", "", id="state_empty_string"),
        pytest.param("state", "ca", id="state_wrong_case"),
        pytest.param("state", "California", id="state_full_name"),
        pytest.param("state", "PR", id="state_territory"),
        pytest.param("state", "south", id="state_region"),
    ],
)
def test_prediction_input_rejects_invalid_category_values(
    valid_prediction_input, field_name, value,
):
    prediction_input = valid_prediction_input.copy()
    prediction_input[field_name] = value

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    errors = validation_error_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == (field_name,)
    assert errors[0]["type"] == "literal_error"


@pytest.mark.parametrize(
    "field_name",
    ["birth_year", "sex", "insurance_status", "family_size", "education"],
)
def test_prediction_input_rejects_missing_required_fields(
    valid_prediction_input, field_name,
):
    prediction_input = valid_prediction_input.copy()
    del prediction_input[field_name]

    with pytest.raises(ValidationError) as validation_error_info:
        PredictionInput.model_validate(prediction_input)

    errors = validation_error_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == (field_name,)
    assert errors[0]["type"] == "missing"


@pytest.mark.parametrize(
    "state_input",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"state": None}, id="explicit_none"),
    ],
)
def test_prediction_input_sets_missing_state_to_none(
    valid_prediction_input, state_input,
):
    prediction_input = valid_prediction_input | state_input

    validated_input = PredictionInput.model_validate(prediction_input)

    assert validated_input.state is None


def test_state_codes_match_state_names():
    # The schema and the web form must offer the same states.
    assert get_args(StateCode) == tuple(STATE_NAMES)
