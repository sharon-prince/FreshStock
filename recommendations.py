import pandas as pd


def generate_recommendations(record, predicted_risk):
    """
    Generate inventory management recommendations
    based on predicted waste risk and inventory details.

    Parameters:
        record: Dictionary or pandas Series containing inventory details.
        predicted_risk: Predicted waste level (High, Medium, Low).

    Returns:
        A list of dictionaries containing Priority and Recommendation.
    """

    recommendations = []

    def add_recommendation(priority, message):
        recommendations.append({
            "Priority": priority,
            "Recommendation": message
        })

    # 1. Recommendations based on predicted waste risk
    if predicted_risk == "High":
        add_recommendation(
            "High",
            "High waste risk detected. Review this inventory record "
            "and take preventive action."
        )

    elif predicted_risk == "Medium":
        add_recommendation(
            "Medium",
            "Moderate waste risk detected. Monitor stock levels and "
            "sales closely."
        )

    else:
        add_recommendation(
            "Low",
            "Low waste risk detected. Continue routine inventory monitoring."
        )

    # 2. Review unusually high purchase quantities
    purchase_quantity = record.get("Purchase_Quantity")

    if pd.notna(purchase_quantity) and purchase_quantity >= 148:
        add_recommendation(
            "Medium",
            "Purchase quantity is relatively high. Review ordering "
            "levels against expected demand."
        )

    # 3. Check missing shelf-life information
    shelf_life = record.get("Shelf_Life_Days")

    if pd.isna(shelf_life):
        add_recommendation(
            "High",
            "Shelf-life information is missing. Verify the expiry "
            "details before managing this stock."
        )

    # 4. Prioritise items with short shelf life
    elif shelf_life <= 3:
        add_recommendation(
            "High",
            "Shelf life is short. Prioritise this stock using "
            "First Expired, First Out (FEFO)."
        )

    # 5. Monitor categories with higher observed risk in this dataset
    food_category = record.get("Food_Category")

    if food_category in ["Prepared Food", "Bakery"]:
        add_recommendation(
            "Medium",
            "Apply closer monitoring to this food category and "
            "review its storage and stock rotation."
        )

    return recommendations
