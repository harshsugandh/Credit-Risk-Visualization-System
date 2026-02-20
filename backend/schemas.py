from pydantic import BaseModel

class CreditInput(BaseModel):
    """
    These are the model input features.
    credit_risk is the label, so it's not included here.
    """
    # This will enforce input schema (prevents missing fields, wrong types).
    # We can also add constraints here if needed, like for age or no negative amount.
    status: int
    duration: int
    credit_history: int
    purpose: int
    amount: float
    savings: int
    employment_duration: int
    installment_rate: int
    personal_status: int
    other_debtors: int
    present_residence: int
    property: int
    age: int
    other_installment_plans: int
    housing: int
    number_credits: int
    job: int
    people_liable: int
    telephone: int
    foreign_worker: int
