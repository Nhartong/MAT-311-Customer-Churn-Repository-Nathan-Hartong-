import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from ..models.train_model import plot_roc_curve


def train_knn_model(neighbors: int, X_train: pd.DataFrame, y_train: pd.Series) -> KNeighborsClassifier:
    """Train and return KNeighbor model".

    Args:
        neighbors: k/number of neighbors (int)
        X_train: The X training dataset (pd.DataFrame).
        y_train: The y training dataset (pd.Series).

    Returns:
        KNeighborsClassifier model.
    """
    model = KNeighborsClassifier(n_neighbors=neighbors)
    model.fit(X_train, y_train)
    return model


def find_good_k(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val:pd.Series, features:list) -> int:
    """Search potential K values between 1 and 100 going by fives by testing to find the best auc".

    Args:
        X_train: The X training dataset (pd.DataFrame).
        y_train: The y training dataset (pd.Series).
        X_val: The X validation dataset (pd.DataFrame).
        y_val: The y validation dataset (pd.Series).
        features: The list of features to use (list).

    Returns:
        The best found k (Int).
    """
    best_k = None
    best_k_auc = 0
    for k in range(1, 100, 5):
        test_k = k
        model = train_knn_model(test_k, X_train[features], y_train)
        probs = model.predict_proba(X_val[features])[:, 1]
        auc = plot_roc_curve(False, y_val, probs, f"{test_k}-NN")
        if auc > best_k_auc:
            best_k_auc = auc
            best_k = test_k
    print(f"Best Searched K: {best_k} With AUC of: {best_k_auc}")
    
    return (best_k)