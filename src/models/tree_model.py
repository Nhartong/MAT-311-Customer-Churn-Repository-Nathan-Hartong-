import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from ..models.train_model import plot_roc_curve


def train_tree_model(features: list, depth_limit, X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train and return decision tree model".

    Args:
        features: features to use in the model (list).
        depth_limit: depth the model will go (should be an int or None)
        X_train: The X training dataset (pd.DataFrame).
        y_train: The y training dataset (pd.Series).

    Returns:
        DecisionTreeClassifier model.
    """

    model = DecisionTreeClassifier(criterion='entropy', max_depth=depth_limit)
    model.fit(X_train[features], y_train)
    return model



def find_good_depth(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val:pd.Series, features:list) -> int:
    """Search potential depth values between 1 and 100 by testing to find the best auc.

    Args:
        X_train: The X training dataset (pd.DataFrame).
        y_train: The y training dataset (pd.Series).
        X_val: The X validation dataset (pd.DataFrame).
        y_val: The y validation dataset (pd.Series).
        features: The list of features to use (list).

    Returns:
        The best found depth (Int).
    """
    best_depth = None
    best_tree_auc = 0

    for depth in range(1, 100):
        model = train_tree_model(features, depth, X_train, y_train)
        probs = model.predict_proba(X_val[features])[:, 1]
        auc = plot_roc_curve(False, y_val, probs, f"{depth}-Depth")
        if auc > best_tree_auc:
            best_tree_auc = auc
            best_depth = depth
    print(f"Best Searched Depth: {best_depth} With AUC of: {best_tree_auc}")

    return best_depth