import joblib
import pandas as pd

# Load files once
model = joblib.load("loan_approval_model.pkl")
encoders = joblib.load("label_encoders.pkl")
feature_names = joblib.load("feature_names.pkl")


def predict_loan(user_data):
    """
    Predict loan approval from user input.

    Parameters:
        user_data (dict): User input from Streamlit.

    Returns:
        prediction (str): 'Approved' or 'Rejected'
        probabilities (dict): Probability for each class
    """

    # Convert to DataFrame
    input_df = pd.DataFrame([user_data])

    # Encode categorical columns
    for column, encoder in encoders.items():
        input_df[column] = encoder.transform(input_df[column])

    # Ensure correct column order
    input_df = input_df[feature_names]

    # Prediction
    prediction = model.predict(input_df)[0]

    # Probabilities
    probability = model.predict_proba(input_df)[0]
    probability_dict = dict(zip(model.classes_, probability))

    return prediction, probability_dict