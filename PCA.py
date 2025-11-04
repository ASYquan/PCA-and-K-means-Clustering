import numpy as np
from typing import Tuple

def center_data(A: np.ndarray) -> np.ndarray:
    """
    Center each feature (column-wise mean subtraction).
    A: (N, M)
    Returns: X_centered (N, M)
    """
    return A - A.mean(axis=0)

def compute_covariance_matrix(A: np.ndarray) -> np.ndarray:
    """
    Compute unbiased covariance matrix from data A (N, M).
    Returns C: (M, M) = (Xc^T @ Xc) / (N - 1)
    """
    Xc = center_data(A)
    N = Xc.shape[0]
    if N < 2:
        raise ValueError("Need at least two samples to compute covariance.")
    return (Xc.T @ Xc) / (N - 1)

def compute_eigenvalue_eigenvectors(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Eigenvalues and eigenvectors of square matrix A.
    Returns eigval: (D,), eigvec: (D, D) with A @ eigvec[:, i] = eigval[i] * eigvec[:, i]
    """
    eigval, eigvec = np.linalg.eig(A)
    # Remove tiny imaginary parts due to numerical error
    return eigval.real, eigvec.real

def sort_eigenvalue_eigenvectors(eigval: np.ndarray, eigvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort eigenvalues and eigenvectors in descending order of eigenvalues.
    """
    idx = np.argsort(eigval)[::-1]
    return eigval[idx], eigvec[:, idx]

def pca(A: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Principal Component Analysis (from scratch).
    A: (N, M)
    m: number of components (m <= M)
    Returns:
      pca_eigvec: (M, m) principal axes (columns)
      P: (N, m) projection of centered data onto principal axes
    """
    if m <= 0 or m > A.shape[1]:
        raise ValueError("m must be in [1, M].")
    Xc = center_data(A)
    C = compute_covariance_matrix(A)
    eigval, eigvec = compute_eigenvalue_eigenvectors(C)
    _, eigvec_sorted = sort_eigenvalue_eigenvectors(eigval, eigvec)
    comps = eigvec_sorted[:, :m]
    P = Xc @ comps
    return comps, P

def encode_decode_pca(A: np.ndarray, m: int) -> np.ndarray:
    """
    Compress to m dims and reconstruct.
    Returns reconstructed matrix A_hat with original mean added back.
    """
    mu = A.mean(axis=0)
    Xc = A - mu
    comps, P = pca(A, m)  # pca() recomputes centering internally; safe to pass A
    # Reconstruct centered
    Xc_hat = P @ comps.T
    return Xc_hat + mu

def encode_decode_pca_with_pov(A: np.ndarray, p: float) -> Tuple[np.ndarray, int]:
    """
    Compress using minimal number of components m such that POV >= p.
    POV = sum_{i=1..m} lambda_i / sum_{j=1..M} lambda_j, using sorted eigenvalues.
    Returns reconstructed A_hat and selected m.
    """
    if not (0.0 < p <= 1.0):
        raise ValueError("p must be in (0, 1].")
    mu = A.mean(axis=0)
    C = compute_covariance_matrix(A)
    eigval, eigvec = compute_eigenvalue_eigenvectors(C)
    eigval_sorted, eigvec_sorted = sort_eigenvalue_eigenvectors(eigval, eigvec)
    total = np.sum(eigval_sorted)
    cumsum = np.cumsum(eigval_sorted)
    m = int(np.searchsorted(cumsum / total, p) + 1)
    comps = eigvec_sorted[:, :m]
    Xc = A - mu
    P = Xc @ comps
    Xc_hat = P @ comps.T
    return Xc_hat + mu, m
