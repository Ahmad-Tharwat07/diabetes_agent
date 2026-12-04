from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "diabetes_model.joblib"
ACTIVITY_LEVELS = {"low", "moderate", "high"}

# Allowed range for each number, so impossible values (age -5, BMI 0, ...) are rejected
VALID_RANGES = {"age": (1, 120), "bmi": (10, 80), "glucose_level": (20, 600)}

_model = None  # loaded once, on first use


def _load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_diabetes_risk(age: float, bmi: float, glucose_level: float,
                          physical_activity_level: str,
                          family_history: int, smoker: int) -> dict:
    """
    Predict whether a person is at risk of diabetes.

    Args:
        age: age in years
        bmi: body mass index (kg/m^2)
        glucose_level: blood glucose level (mg/dL)
        physical_activity_level: "low", "moderate" or "high"
        family_history: 1 if a close relative has diabetes, else 0
        smoker: 1 if the person smokes, else 0

    Returns:
        {"prediction": 0 or 1, "label": "At risk" / "Not at risk",
         "risk_probability": float between 0 and 1}
    """
    for name, value in (("age", age), ("bmi", bmi), ("glucose_level", glucose_level)):
        low, high = VALID_RANGES[name]
        if not low <= float(value) <= high:
            raise ValueError(f"{name}={value} is not realistic; it must be between {low} and {high}")
    activity = str(physical_activity_level).strip().lower()
    if activity not in ACTIVITY_LEVELS:
        raise ValueError(f"physical_activity_level must be one of {sorted(ACTIVITY_LEVELS)}")
    for name, value in (("family_history", family_history), ("smoker", smoker)):
        if int(value) not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1")

    features = pd.DataFrame([{
        "age": float(age),
        "bmi": float(bmi),
        "glucose_level": float(glucose_level),
        "family_history": int(family_history),
        "smoker": int(smoker),
        "physical_activity_level": activity,
    }])

    model = _load_model()
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0, 1])

    return {
        "prediction": prediction,
        "label": "At risk" if prediction == 1 else "Not at risk",
        "risk_probability": round(probability, 3),
    }


if __name__ == "__main__":
    # Quick standalone demo
    examples = [
        dict(age=55, bmi=31.0, physical_activity_level= 'low', glucose_level=140, family_history=1, smoker=0),
        # dict(age=25, bmi=21.5, glucose_level=85, physical_activity_level="high",
            #  family_history=0, smoker=0),
    ]
    for ex in examples:
        print(ex, "->", predict_diabetes_risk(**ex))
