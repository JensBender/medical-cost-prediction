"""Prediction input validation for the UI and API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticKnownError


HealthRating = Literal["excellent", "very_good", "good", "fair", "poor"]
# USPS codes for the 50 states and DC. Must match app/states.py.
StateCode = Literal[
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL",
    "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME",
    "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI",
    "WY",
]


class PredictionInput(BaseModel):
    # strict=True rejects strings such as "42" or "false" for integer or boolean fields.
    # extra="forbid" raises an error for any unknown field, such as "diabtes".
    model_config = ConfigDict(strict=True, extra="forbid")

    birth_year: int = Field(
        ...,
        description="Birth year corresponding to an age of 18–125 at the end of the current year.",
    )
    sex: Literal["female", "male"]
    insurance_status: Literal["any_private", "public_only", "uninsured"] = Field(
        description="If the person has both private and public insurance, choose any_private."
    )
    family_size: int = Field(
        ...,
        ge=1,
        le=20,
        description=(
            "Counts the person, their spouse or partner, and relatives living in the same home. "
            "Values above 14, the training maximum, are predicted as 14."
        ),
    )
    education: Literal[
        "no_degree",
        "ged",
        "high_school_diploma",
        "associate_degree",
        "bachelors_degree",
        "masters_degree",
        "doctorate",
        "other",
    ] = Field(
        description="Highest completed qualification. Doctorate includes PhD, MD, and JD."
    )

    state: StateCode | None = Field(
        default=None,
        description="Two-letter USPS code of the state of residence, such as CA or DC.",
    )
    physical_health: HealthRating | None = Field(
        default=None,
        description="Self-rated overall health compared with others the same age.",
    )
    mental_health: HealthRating | None = Field(
        default=None,
        description="Self-rated mental health.",
    )
    # TODO: Finalize the UI income ranges and how API callers should provide
    # family income, including how to map their input to these categories.
    family_income: Literal[
        "poor", "near_poor", "low_income", "middle_income", "high_income"
    ] | None = None
    marital_status: Literal[
        "married", "widowed", "divorced", "separated", "never_married"
    ] | None = Field(default=None, description="Current marital status.")
    employment_status: Literal["employed", "not_employed"] | None = Field(
        default=None,
        description="Current employment status. Employed includes self-employed and part-time work.",
    )
    recent_life_transition: bool | None = None
    usual_source_of_care: bool | None = Field(
        default=None,
        description=(
            "Whether the person has a particular doctor's office, clinic, health center, "
            "or other place they usually go to when sick or needing health advice."
        ),
    )
    smoker: bool | None = Field(
        default=None,
        description="Whether the person currently smokes.",
    )

    hypertension: bool | None = Field(
        default=None,
        description="Ever diagnosed with high blood pressure by a doctor or other health professional, other than during pregnancy.",
    )
    high_cholesterol: bool | None = Field(
        default=None,
        description="Ever diagnosed with high cholesterol by a doctor or other health professional.",
    )
    diabetes: bool | None = Field(
        default=None,
        description="Ever diagnosed with diabetes by a doctor or other health professional, other than during pregnancy.",
    )
    coronary_heart_disease: bool | None = Field(
        default=None,
        description="Ever diagnosed with coronary heart disease by a doctor or other health professional.",
    )
    stroke: bool | None = Field(
        default=None,
        description="Ever diagnosed with a stroke or ministroke by a doctor or other health professional.",
    )
    cancer: bool | None = Field(
        default=None,
        description="Ever diagnosed with cancer of any kind by a doctor or other health professional.",
    )
    arthritis: bool | None = Field(
        default=None,
        description="Ever diagnosed with arthritis by a doctor or other health professional.",
    )
    asthma: bool | None = Field(
        default=None,
        description="Ever diagnosed with asthma by a doctor or other health professional.",
    )

    receives_personal_care_help: bool | None = Field(
        default=None,
        description=(
            "Receives help or supervision with personal care, such as bathing, dressing, or getting "
            "around the house (because of an impairment or a physical or mental health problem)."
        ),
    )
    receives_daily_tasks_help: bool | None = Field(
        default=None,
        description=(
            "Receives help or supervision using the telephone, paying bills, taking medications, "
            "preparing light meals, doing laundry, or going shopping (because of an impairment or a "
            "physical or mental health problem)."
        ),
    )
    walking_limitation: bool | None = Field(
        default=None,
        description=(
            "Has difficulty walking, climbing stairs, lifting, or bending (because of an impairment "
            "or a physical or mental health problem)."
        ),
    )
    cognitive_limitation: bool | None = Field(
        default=None,
        description=(
            "Has confusion, memory loss, or problems making decisions that interfere with daily "
            "activities."
        ),
    )
    joint_pain: bool | None = Field(
        default=None,
        description="Had pain, aching, stiffness, or swelling around a joint in the past 12 months.",
    )

    @field_validator("birth_year")
    @classmethod
    def validate_birth_year(cls, birth_year: int) -> int:
        current_year = date.today().year
        age = current_year - birth_year
        # Pydantic catches these known errors and includes them in ValidationError,
        # adding the birth_year field location and rejected input automatically.
        if age < 18:
            raise PydanticKnownError("less_than_equal", {"le": current_year - 18})
        if age > 125:
            raise PydanticKnownError("greater_than_equal", {"ge": current_year - 125})
        return birth_year

    @property
    def age(self) -> int:
        """Age at the end of the current year, derived from the validated birth year."""
        return date.today().year - self.birth_year
