# What this prototype tests

**Implemented reference.** The clustering stage uses Euclidean distances in
an isotropically normalized 2D chart. Neighborhood mass is a count of input
samples including duplicates, and connectivity between core points defines a
cluster. This is a density graph, not a Fisher metric. The radius heuristic
does not prove that the inferred cluster count is correct.

**Independent experimental component.** Between two already associated
particles, the optional relaxation uses a softened inverse-square acceleration
proportional to the other particle's weight times displacement divided by
`(distance² + softening²)^(3/2)`. These finite paired terms cancel in the
weighted sum. A shared per-cluster step cap preserves that cancellation, and
synchronous updates remove list-order dependence. This verification is about
numerical behavior, not physical gravity. The known labels are held fixed so
the experiment cannot announce that it discovered them.

**Unverified hypothesis.** The earlier project proposed that an information
geometry might give a useful dynamical rule for separating data. To test that,
specify a statistical family for the data, compute its Fisher metric, derive a
discrete update, and compare clustering on held-out datasets with and without
the proposed term. A demonstration must measure labels or another prespecified
partition score, not just particles moving closer. No derivation here equates
unsupervised learning with gravity.

The [original proposal](https://github.com/SickoYoda/fisher-metric-clustering/blob/8c05cfc3fb42f6c57ea8c30a888c2e18a5205032/THEORY.MD)
remains available at its frozen commit.
