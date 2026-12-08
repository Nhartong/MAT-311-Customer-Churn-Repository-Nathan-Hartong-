"""Utility helpers for the project."""


import os
import pandas as pd


def create_predictions(id_col: str, model, processed_test: pd.DataFrame) -> pd.DataFrame:
    """Create prediction probablities and save it to a file. Outputs prediction file to `data/submissions/submission.csv`.

    Args:
        id_col: The name of identifying column (String).
        model: The model to use to make predictions.
        processed_test: The dataframe to create predictions based off of (pd.DataFrame).

    Returns:
        pd.DataFrame of the submission dataset.
    """
    customer_ids = processed_test[id_col]

    X_submit = processed_test.drop(columns=["CustomerID"])

    X_submit = X_submit.reindex(columns=model.feature_names_in_, fill_value=0)

    predictions = model.predict_proba(X_submit)[:, 1]

    submission_df = pd.DataFrame({"CustomerID": customer_ids, "Churn": predictions})

    os.makedirs("data/submissions", exist_ok=True)

    submission_df.to_csv("data/submissions/submission.csv", index=False)

    print("Submission saved to   data/submissions/submission.csv")

    return submission_df