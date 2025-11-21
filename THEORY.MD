#### FILE C: `THEORY.md` (The Payload)
*Name the file `THEORY.md`. This is where the SSITG math lives.*

```markdown
# Theoretical Foundations: Fisher-Entropic Dynamics

This document outlines the mathematical derivation used in the FMAC algorithm. It demonstrates how "Gravitational" dynamics emerge naturally from the minimization of information gradients in a stochastic system.

## 1. The Substrate
We treat the dataset not as fixed points in Euclidean space, but as a discrete approximation of a statistical manifold.
The geometry of this manifold is defined by the **Fisher Information Metric** ($G_{ij}$):

$$ G_{ij}(\theta) = \int p(x|\theta) \left( \frac{\partial \ln p(x|\theta)}{\partial \theta^i} \right) \left( \frac{\partial \ln p(x|\theta)}{\partial \theta^j} \right) dx $$

In this context, the "distance" between data points is a measure of their informational distinguishability.

## 2. The Optimization Principle (EPI)
The system evolves to minimize the **Fisher Information** ($I$) subject to an Entropy constraint ($H$). This is known as the **Principle of Extreme Physical Information (EPI)**.

The Lagrangian for the data flow is effectively:
$$ \mathcal{L} = (\nabla \phi)^2 - \lambda \phi^2 $$

Where $\phi$ is the probability amplitude of the data density. Minimizing this action yields a field equation that drives data points toward regions of high information density (Centroids).

## 3. Emergent Dynamics
When applied to a stochastic network, this minimization creates an effective force.
If we define an "Information Potential" $\Phi$ proportional to the log-density of the data, the geodesic flow of a data point $x$ follows:

$$ \frac{d^2 x}{dt^2} \propto - \nabla \Phi $$

This recovers a Newtonian-like attraction ($1/r^2$) in high-density regions, explaining why the algorithm converges on centroids without external guidance.

## 4. Renormalization Group (RG) Flow
The "Merge" step in the algorithm corresponds to a **Kadanoff Spin Block** transformation.
By iteratively merging points within a radius $R$, we perform a coarse-graining of the information field.
This filters out high-entropy noise (variance) while preserving topological structure (clusters).

## 5. Conclusion
FMAC demonstrates that **Gravity** and **Unsupervised Learning** are isomorphic processes: both are the minimization of Information Gradients in a stochastic system.
