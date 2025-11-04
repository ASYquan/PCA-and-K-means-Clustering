import numpy as np
import matplotlib.pyplot as plt

from pca_core import center_data, pca, encode_decode_pca, encode_decode_pca_with_pov

def demo_synthetic_2d():
    try:
        import data_assignment3
    except ImportError:
        print("data_assignment3 not found. Skipping synthetic demo.")
        return

    X = data_assignment3.get_synthetic_data()

    # Centered data
    Xc = center_data(X)

    # PCA (2D -> 2D for axes)
    comps, P = pca(X, 2)
    first = comps[:, 0]

    # Plot centered data and first eigenvector direction
    plt.figure(figsize=(8, 6))
    plt.scatter(Xc[:, 0], Xc[:, 1], s=25, alpha=0.7)
    x = np.linspace(Xc[:, 0].min(), Xc[:, 0].max(), 200)
    # Line through origin with slope from first eigenvector (avoid div by zero)
    if abs(first[0]) > 1e-12:
        y = (first[1] / first[0]) * x
        plt.plot(x, y, 'r--', label='First eigenvector dir')
    else:
        plt.axvline(0, color='r', linestyle='--', label='First eigenvector dir')
    plt.title("Centered data with first eigenvector direction")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 1D projection visualization
    comps1, P1 = pca(X, 1)
    plt.figure(figsize=(8, 2.5))
    plt.scatter(P1[:, 0], np.zeros_like(P1[:, 0]), s=15, alpha=0.8)
    plt.yticks([])
    plt.title("Projection onto PC1 (1D)")
    plt.grid(True, axis='x')
    plt.tight_layout()
    plt.show()

def demo_iris_pca():
    try:
        import data_assignment3
    except ImportError:
        print("data_assignment3 not found. Skipping Iris demo.")
        return

    X, y = data_assignment3.get_iris_data()

    # Random 2D feature view
    sel = np.random.choice(X.shape[1], 2, replace=False)
    plt.figure(figsize=(11, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(X[:, sel[0]], X[:, sel[1]], c=y, cmap='viridis', s=25)
    plt.title("Iris: two random features")
    plt.grid(True)

    # PCA 2D
    comps, P = pca(X, 2)
    plt.subplot(1, 2, 2)
    plt.scatter(P[:, 0], P[:, 1], c=y, cmap='viridis', s=25)
    plt.title("Iris: PCA (2D)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def demo_lfw_compression(image_index: int = 4, dims=(20, 100, 200, 500, 1000), pov: float = 0.95):
    try:
        import data_assignment3
    except ImportError:
        print("data_assignment3 not found. Skipping LFW demo.")
        return

    X, y, h, w = data_assignment3.get_lfw_data()

    # Fixed-dim reconstructions
    reconstructions = [(m, encode_decode_pca(X, m)) for m in dims]
    # POV-based reconstruction
    Xhat_pov, m_sel = encode_decode_pca_with_pov(X, pov)

    cols = len(dims) + 2
    plt.figure(figsize=(3.0 * cols, 4))

    # Original
    plt.subplot(1, cols, 1)
    plt.title("Original")
    plt.imshow(X[image_index, :].reshape((h, w)), cmap=plt.cm.gray)
    plt.axis("off")

    # Fixed m
    for i, (m, Xhat) in enumerate(reconstructions, start=2):
        plt.subplot(1, cols, i)
        plt.title(f"m = {m}")
        plt.imshow(Xhat[image_index, :].reshape((h, w)), cmap=plt.cm.gray)
        plt.axis("off")

    # POV-based
    plt.subplot(1, cols, cols)
    plt.title(f"POV={pov:.2f}\n(m={m_sel})")
    plt.imshow(Xhat_pov[image_index, :].reshape((h, w)), cmap=plt.cm.gray)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    demo_synthetic_2d()
    demo_iris_pca()
    demo_lfw_compression()
