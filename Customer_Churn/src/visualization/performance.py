import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(y_test: pd.Series, y_pred_baseline, y_pred_knn, y_pred_tree) -> None:
    """Plot confusion matrices for the three models.

     Args:
        y_pred_baseline: dumb model.
        y_pred_knn: KNN model.
        y_pred_tree: Tree model.
        y_test: The y testing dataset (pd.Series).

    Returns:
        Nothing.
    """
    conf_baseline = confusion_matrix(y_test, y_pred_baseline)
    conf_knn = confusion_matrix(y_test, y_pred_knn)
    conf_tree = confusion_matrix(y_test, y_pred_tree)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))    
    sns.heatmap(conf_baseline, annot=True, fmt='d', cmap='Reds', ax=axes[0])
    axes[0].set_title('Probability')
    sns.heatmap(conf_knn, annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('K-NN')
    sns.heatmap(conf_tree, annot=True, fmt='d', cmap='Greens', ax=axes[2])
    axes[2].set_title('Decision Tree')
    plt.tight_layout()
    plt.show()


def plot_performance_comparison(y_test, y_pred_baseline, y_pred_knn, y_pred_tree) -> None:
    """Create a bar chart comparing model metrics.

     Args:
        y_pred_baseline: dumb model.
        y_pred_knn: KNN model.
        y_pred_tree: Tree model.
        y_test: The y testing dataset (pd.Series).

    Returns:
        Nothing.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    baseline_scores = [
        accuracy_score(y_test, y_pred_baseline),
        precision_score(y_test, y_pred_baseline, zero_division=0),
        recall_score(y_test, y_pred_baseline),
        f1_score(y_test, y_pred_baseline)
    ]
    knn_scores = [
        accuracy_score(y_test, y_pred_knn),
        precision_score(y_test, y_pred_knn),
        recall_score(y_test, y_pred_knn),
        f1_score(y_test, y_pred_knn)
    ]
    tree_scores = [
        accuracy_score(y_test, y_pred_tree),
        precision_score(y_test, y_pred_tree),
        recall_score(y_test, y_pred_tree),
        f1_score(y_test, y_pred_tree)
    ]
    df = pd.DataFrame({'Metric': metrics, 'k-NN': knn_scores, 'Probability': baseline_scores, 'Tree': tree_scores})
    df.plot(x='Metric', kind='bar', figsize=(8, 5))
    plt.ylim(0, 1)
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    plt.show()

