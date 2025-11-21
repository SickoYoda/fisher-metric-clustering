# Fisher-Metric Agglomerative Clustering (FMAC)

A parameter-free, density-based clustering algorithm inspired by Information Geometry and Field Theory.

## Overview
Standard clustering algorithms (like K-Means) require you to guess the number of clusters (`k`) beforehand. **FMAC** takes a different approach. It treats data points as "massive" particles in an information field. By minimizing the local **Fisher Information** (informational gradients), points naturally flow toward density centroids and merge.

**Key Features:**
*   **No 'K' Parameter:** Finds the natural number of clusters automatically.
*   **Geometric, Not Probabilistic:** Unlike Dirichlet Process clustering, FMAC works on the manifold of the data, allowing it to handle non-convex shapes (arcs, filaments) naturally.
*   **Physics-Based:** Uses an inverse-square interaction law derived from the Fisher-Rao metric.

## How to Run
No external dependencies required. Runs in standard Python 3.

```bash
python main.py
