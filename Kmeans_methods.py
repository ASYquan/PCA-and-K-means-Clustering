import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

from pca_core import pca

def run_kmeans_on_iris(k_values=(2, 3, 4, 5)):
    try:
        import data_assignment3
    except ImportError:
        print("data_assignment3 not found. Skipping K-Means run.")
        return

    X, y = data_assignment3.get_iris_data()

    # 2D PCA for visualization (optional, but helpful)
    _, X_pca2 = pca(X, 2)

    # Cluster on PCA(2) for consistent plots
    y_hats = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=0)
        y_hat = km.fit_predict(X_pca2)
        y_hats.append(y_hat)

    # Plot qualitative comparison
    plt.figure(figsize=(4 * (len(k_values) + 1), 4))

    plt.subplot(1, len(k_values) + 1, 1)
    plt.title("True labels")
    plt.scatter(X_pca2[:, 0], X_pca2[:, 1], c=y, cmap='viridis', s=35)
    plt.grid(True)

    for idx, (k, y_hat) in enumerate(zip(k_values, y_hats), start=2):
        plt.subplot(1, len(k_values) + 1, idx)
        plt.title(f"K={k}")
        plt.scatter(X_pca2[:, 0], X_pca2[:, 1], c=y_hat, cmap='tab20', s=35)
        plt.grid(True)

    plt.tight_layout()
    plt.show()

    return (X, y, X_pca2, k_values, y_hats)

def evaluate_clusters_with_logreg(y_true, y_hats, one_hot: bool):
    """
    Train logistic regression to map cluster assignments -> true labels.
    Returns list of accuracies aligned with y_hats.
    """
    accs = []
    for y_hat in y_hats:
        if one_hot:
            enc = OneHotEncoder(sparse=False, handle_unknown='ignore')
            X_cluster = enc.fit_transform(y_hat.reshape(-1, 1))
        else:
            X_cluster = y_hat.reshape(-1, 1)

        clf = LogisticRegression(max_iter=1000, multi_class='auto')
        clf.fit(X_cluster, y_true)
        accs.append(accuracy_score(y_true, clf.predict(X_cluster)))
    return accs

def main():
    result = run_kmeans_on_iris()
    if result is None:
        return
    X, y, X_pca2, k_values, y_hats = result

    accs_raw = evaluate_clusters_with_logreg(y, y_hats, one_hot=False)
    accs_ohe = evaluate_clusters_with_logreg(y, y_hats, one_hot=True)

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, accs_raw, "o--", label="Raw cluster indices")
    plt.plot(k_values, accs_ohe, "s-", label="One-hot clusters")
    for k, a in zip(k_values, accs_raw):
        plt.text(k, a - 0.02, f"{a:.3f}", ha="center", color="#333")
    for k, a in zip(k_values, accs_ohe):
        plt.text(k, a + 0.02, f"{a:.3f}", ha="center", color="#333")
    plt.xlabel("k (number of clusters)")
    plt.ylabel("Accuracy (fit on training)")
    plt.title("K-Means cluster quality via logistic regression")
    plt.xticks(k_values)
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
