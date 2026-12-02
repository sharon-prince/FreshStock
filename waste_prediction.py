import joblib
import pandas as pd
from pathlib import Path

from recommendations import generate_recommendations


# Locate and load the saved classification model
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "waste_classification_model.pkl"
)

waste_model = joblib.load(MODEL_PATH)


def predict_waste_risk(inventory_record):
    """
    Predict waste risk and generate recommendations.

    inventory_record must contain:
    Business_Type, Food_Category, Purchase_Quantity,
    Shelf_Life_Days, Promotion, Month
    """

    # Convert the inventory details into a DataFrame
    input_data = pd.DataFrame([inventory_record])

    # Ensure the expected feature order
    required_features = [
        "Business_Type",
        "Food_Category",
        "Purchase_Quantity",
        "Shelf_Life_Days",
        "Promotion",
        "Month"
    ]

    input_data = input_data[required_features]

    # Predict waste risk
    predicted_risk = waste_model.predict(input_data)[0]

    # Generate recommendations
    recommendations = generate_recommendations(
        inventory_record,
        predicted_risk
    )

    return {
        "Predicted_Waste_Level": predicted_risk,
        "Recommendations": recommendations
    }
