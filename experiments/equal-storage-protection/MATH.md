# What the local-density ideas buy here

The hypothesis is about information retention, not lossless compression:
treat a compact region as its own record when a coarse representation would
hide a local density contrast. We use core and surrounding-ring counts,
with area expressed in fine cells. The detector compares the logarithm of
local average counts plus 0.25. The implementation uses the equivalent
ratio and a fixed cutoff of 5. The two protected summaries share this
detector; any difference between them is attributable to their background
representations for a given table, not to one having better exceptional
regions selected by the detector.

A tighter future calibration is available without assuming a physical
force. If counts are independent Poisson with equal intensity in a
locally homogeneous core and ring of areas A and B, then conditional on
their total T, the core count C follows a binomial distribution with
parameters T and A/(A+B). This gives a finite-sample local contrast score
without declaring that every ratio of 5 has the same evidential weight.
Overlapping windows and nonuniform backgrounds violate a naive
multiple-test interpretation. Calibrate the search and keep a separate
null control before using this to rank protected pockets. This benchmark
did not change the detector after opening the fresh tables.

## What the grid calculation guarantees

Each serialized fine exception cell owns all exact source mass inside it.
Coarse cells own only the remaining source rows. For a range Q, each
residual coarse cell contributes its mass multiplied by the fraction of its
**unprotected** area inside Q. Each exception contributes its exact mass
times its own area fraction inside Q. Replace mass with the exact
payload total for sum queries. The parts form a disjoint cover, so the
whole-range count and payload sum are conserved, up to float rounding
for payload. If Q includes or excludes each partition piece in full,
its counts and sums are exact; intersecting a piece creates
distribution-dependent approximation error.

For a boundary piece with nonnegative mass M and estimated inclusion
fraction f, the unknown true mass in the query lies in [0,M]. Its absolute
error is at most M * max(f,1-f); summing over boundary pieces gives a
deterministic, generally conservative query-error bound without assuming
uniform density is true. Direct centroid aggregation retains no bounding
geometry for its original rows, so that same certificate does not apply
to the gravity background. No density or Fisher statistic is inferred
from a single stored centroid.

The hypotheses here are about a local density boundary and the best place
to spend a byte. None implies that gravity or an information field has
been recovered from the data.
