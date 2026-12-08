import pandas as pd
from sklearn.dummy import DummyClassifier


def train_dumb_model(X_train: pd.DataFrame, y_train: pd.Series) -> DummyClassifier:
    """Train a model that predicts randomly based on probability in training data.".

    Args:
        X_train: The X training dataset (pd.DataFrame).
        y_train: The y training dataset (pd.Series).

    Returns:
        Dumb Model
    """
    model = DummyClassifier(strategy="stratified", random_state=999)
    model.fit(X_train, y_train)
    return model
