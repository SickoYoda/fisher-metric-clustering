# Equal-byte rare-pocket protection

**Result:** the protected grid passed the prespecified criterion at both
budgets. The protected gravity summary improved some queries but did not
pass at either budget. This is a synthetic result for rectangular count and
payload-sum queries in two dimensions, not lossless database compaction.

Thirty fresh 160,000-row tables, six seed cases per family. The isolated
hot and ordinary-value cases deliberately share coordinates within each
seed and vary payload only. That paired design tests whether detection
relies on high payload; they are not twelve independent spatial draws.
The detector observes positions, never the generated rare labels, the
payload, or hidden query windows.

## Main outcome

At **8,216 bytes**, the protected grid reduced average hidden-window
count absolute error from **311.1 to 120.5 rows** and relative payload-sum
error from **30.7% to 7.0%**, over all eighteen pocket tables. The protected
gravity summary reduced count error **302.4 → 216.6** and sum error
**22.2% → 12.6%**, missing the predeclared 30% count-reduction requirement.

| Bytes | Method | Mean ordinary-query loss | Pocket count MAE | Pocket sum loss |
|---:|---|---:|---:|---:|
| 8,216 | Grid | 4.06% | 311.1 | 30.7% |
| 8,216 | Protected grid | 3.53% | 120.5 | 7.0% |
| 8,216 | Gravity | 24.54% | 302.4 | 22.2% |
| 8,216 | Protected gravity | 23.70% | 216.6 | 12.6% |
| 8,216 | Mini-batch k-means | 17.12% | 223.6 | 12.7% |
| 32,792 | Grid | 1.31% | 45.4 | 4.5% |
| 32,792 | Protected grid | 1.28% | 25.5 | 2.0% |
| 32,792 | Gravity | 9.49% | 60.4 | 4.5% |
| 32,792 | Protected gravity | 9.59% | 51.1 | 3.6% |
| 32,792 | Mini-batch k-means | 7.30% | 65.7 | 3.9% |

Protection metrics use absolute count errors and relative sum errors
computed against the full source; ordinary-query losses use the previous
equal-storage normalization and query mix.

## Where it works and where it fails

On isolated pockets the detector protected **98.5%** of rare rows on
average, for about **167 bytes per affected table**. At 8,216 bytes, the
protected grid’s count miss fell from **304.2 to 18.3 rows** on isolated
pockets. Neither method protected any of the embedded rare groups; their
errors stayed unchanged. The label-aware diagnostic, run after the test,
found contrast ratios of **1.68–1.83** at the known embedded centers versus
**19.65–187.66** at isolated centers. The threshold was 5. Nothing was
selected on the dispersed or ordinary-blob negative controls. These tests
do not say a larger scan has zero false alarms.

The useful implementation idea is reserved storage for detected local
structure. The evidence does not favor the gravity score for these queries.
See [MATH.md](MATH.md) for the count/sum conservation calculation, boundary
error bound and a better-calibrated future test for a core/ring contrast
in a locally homogeneous null model.

## Reproduce

Python 3.12 with NumPy 2.3.5, SciPy and scikit-learn 1.8.0. From this directory:

```sh
python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_hybrids.py
python analyze.py
python check_contrast.py
```

The byte accounting, aggregate conservation, query-additivity and
aligned-cell tests pass. This is a separate research experiment; the default
project, original data, and VISION are not changed.
