# Fisher-Metric Clustering: density and particle-flow prototype

This repair branch makes the experiment testable. It returns one deterministic
label per original 2D point, including duplicate rows; `-1` means noise. It
does not require a chosen cluster count. It **does** use density parameters.
The project name is historical: this version does not compute Fisher–Rao
distances or infer gravity from information geometry.

## Run

Python 3.10 or newer; no external runtime or test dependencies.

```bash
python main.py                         # repeatable two-crescents demo, JSON
python main.py points.csv              # x,y columns; optional x,y header
python main.py points.csv --relax-steps 8
python -m unittest -v
```

```python
from main import fit

out = fit([(0, 0), (1, 0), (20, 0), (21, 0)])
assert out.labels == (0, 0, 1, 1)
```

The clustering pass builds a DBSCAN-style density graph. It normalizes by
the largest coordinate span, uses a radius of three times the median nearest
distinct-point distance unless you pass `--radius`, then forms connected core
components. `--radius-factor` sets the multiplier, and `--min-samples` (default
2) includes the point itself and duplicate samples. Border ties are resolved
deterministically. Explicit radius is in normalized units. Global rescaling
does not intentionally change the partition; anisotropic units, mixed density,
floating-point ties and the choice of parameters can change it.

The optional softened, synchronous particle relaxation is **separate**. It moves
normalized points within the already labeled clusters, bounds each step, and
preserves weighted centroids up to numerical roundoff. It does not discover
clusters, alter labels, or run until “converged.” The original gravity-first
demo and theory are preserved in Git history. [Current theory boundary](THEORY.MD)

This is a small (O(n²)) reference, with explicit input and optional
relaxation work limits. The default settings are a heuristic, not a universal
clustering rule. The current branch has not been benchmarked on real data.

## Small control, not a performance claim

Optional, if scikit-learn is already available: `python compare_baseline.py`.
On six 100-point noisy two-moons controls (seeds 42, 7, 11, 17, 23, 91)
this default recovered the two true groups exactly in four, and split the
other two into three and five groups. The explicit DBSCAN baseline
(`eps=.2`, `min_samples=4`) recovered both groups in all six. Defaults were
not retuned on the five follow-up seeds. This makes the current weakness
visible rather than claiming the method beats DBSCAN.
