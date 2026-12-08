from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.visualization.eda import plot_eda
from src.models.train_model import split_data, plot_roc_curve
from src.models.knn_model import train_knn_model, find_good_k
from src.models.dumb_model import train_dumb_model
from src.models.tree_model import train_tree_model, find_good_depth
from src.visualization.performance import plot_confusion_matrices, plot_performance_comparison
from src.utils.helper_functions import create_predictions
from src.features.build_features import find_features


from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd

def main() -> None:
    print("Data is Loading")
    raw_df = load_dataset("./data/raw/train.csv")
    
    print("Data is Being Cleaned")
    clean_df = clean_dataset('clean_train.csv', raw_df)

    print("Creating Visualizations")
    target_col = "Churn"
    id_col = "CustomerID"
    
    #comment this out if you dont want to have a million tabs to close.    
    plot_eda(target_col, id_col, clean_df)

    print("Converting Strings to Dummy Numbers")
    processed_df = pd.get_dummies(clean_df, drop_first=True)

    print("Splitting Data")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(target_col, processed_df)

    print("Finding Features")
    features = find_features(id_col, 0.035, target_col, processed_df) 
   
    print("Training models")

    print("Training Dumb Model")
    dumb_model = train_dumb_model(X_train, y_train)
    y_val_pred_dumb = dumb_model.predict(X_val)
    val_prob_dumb = dumb_model.predict_proba(X_val)[:, 1]


    print("Training KNN Models")

    print("Searching for good K (Will take a few minutes)")
    neighbors=find_good_k(X_train, y_train, X_val, y_val, features)

    print(f"Training KNN Model with K={neighbors}")
    knn_model = train_knn_model(neighbors, X_train[features], y_train)
    y_val_pred_knn = knn_model.predict(X_val[features])
    val_prob_knn = knn_model.predict_proba(X_val[features])[:, 1]


    print("Training Tree Models")

    print("Searching for good Depth (Will take a few minutes)")
    depth_limit=find_good_depth(X_train, y_train, X_val, y_val, features)

    print(f"Training Tree Model with Depth={depth_limit}")
    decision_model = train_tree_model(features, depth_limit, X_train, y_train)
    y_val_pred_tree = decision_model.predict(X_val[features])
    val_prob_tree = decision_model.predict_proba(X_val[features])[:, 1]



    print("Comparing Models")

    #Comment out to remove plots.
    plot_confusion_matrices(y_val, y_val_pred_dumb, y_val_pred_knn, y_val_pred_tree)
    plot_performance_comparison(y_val, y_val_pred_dumb, y_val_pred_knn, y_val_pred_tree)

    auc_dumb = plot_roc_curve(True, y_val, val_prob_dumb, "Random from Probability")
    auc_knn = plot_roc_curve(True, y_val, val_prob_knn, f"{neighbors}-NN")
    auc_tree = plot_roc_curve(True, y_val, val_prob_tree, f"Decision Tree with features of {features} and depth limit of {depth_limit}")


    auc_scores = {"Random from Probability": auc_dumb, f"{neighbors}-NN": auc_knn, f"Decision Tree with features of {features} and depth limit of {depth_limit}": auc_tree}
    best_label = max(auc_scores, key=auc_scores.get)


    if best_label == "Random from Probability": 
        best_model = dumb_model
    elif (best_label == f"{neighbors}-NN"):
        best_model = knn_model
    else:
        if auc_tree > 0.99:
            print (f"Tree model overfit with auc of {auc_tree}, going with knn model")
            best_label = f"{neighbors}-NN"
            best_model = knn_model
        else:
            best_model = decision_model

    
    print(f"Testing best model ({best_label})")

    y_test_pred = best_model.predict(X_test[features])
    test_prob = best_model.predict_proba(X_test[features])[:, 1]


    plot_roc_curve(True, y_test, test_prob, f"Test {best_label}")

    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Best Model Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


    print("Test Data is Loading")
    raw_test = load_dataset("./data/raw/test.csv")

    print("Data is Being Cleaned")
    clean_test = clean_dataset('clean_test.csv', raw_test)

    print("Converting Strings to Dummy Numbers")
    processed_test = pd.get_dummies(clean_test, drop_first=True)

    print("Creating predictions")
    create_predictions(id_col, best_model, processed_test)

    print("Done.")


if __name__ == "__main__":
    main()
