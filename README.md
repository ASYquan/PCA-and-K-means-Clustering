# PCA from scratch + K-Means exploration

I built this out of curiosity after learning the concepts: a compact playground to implement PCA from scratch, visualize how it behaves on real data, and explore K-Means clustering (qualitative and quantitative) in a simple, reproducible way.

## Why this is interesting

- PCA is a clean lens on high-dimensional data. It reveals structure, compresses efficiently, and enables visualization. Building it from scratch cements how centering, covariance, eigenvalues, and projections fit together.
- K-Means is a workhorse of unsupervised learning. Pairing it with PCA helps us see clusters and also measure when clustering aligns with actual classes using a downstream classifier.

## What’s inside

- PCA (from scratch)
  - Centering, covariance, eigendecomposition, sorting of eigenpairs.
  - Projection and reconstruction.
  - POV-based compression: choose the smallest $m$ such that the proportion of variance meets a target (e.g., 95%).
- PCA demos
  - Synthetic 2D: centered scatter, first eigenvector direction, 1D projection.
  - Iris: random 2-feature view vs PCA(2) view.
  - LFW: compress/reconstruct faces with fixed $m$ and with POV selection.
- K-Means on Iris
  - Run K-Means with $k \in \\{2,3,4,5\\}$ on PCA(2) for visualization.
  - Qualitative plots of cluster assignments.
  - Quantitative check: train logistic regression to map clusters to true labels (with/without one-hot encoding) and report accuracy.

## Skills and concepts

- Implementing PCA from first principles (no ML toolkit).
- Understanding eigenvectors as directions of maximal variance and projecting/reconstructing data.
- Visualizing and judging when PCA is sensible for separation/compression.
- Practical clustering, one-hot encoding, and downstream evaluation via logistic regression.

## Quick start

- Install
  ```bash
  pip install -r requirements.txt
