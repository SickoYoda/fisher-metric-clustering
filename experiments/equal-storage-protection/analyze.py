"""Summarize isolated gains, hard cases, and false protection on controls."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
p=Path("hybrid_results")
with (p/"runs.csv").open() as f: rows=list(csv.DictReader(f))
by=defaultdict(dict)
for r in rows: by[(int(r["bytes"]),r["family"],int(r["seed"]))][r["mode"]]=r
assert len(by)==60 and all(len(r)==5 for r in by.values())
out={}
for b in (8216,32792):
    out[b]={}
    for family in sorted({r["family"] for r in rows}):
        results={}
        pairs=[v for k,v in by.items() if k[:2]==(b,family)]
        for mode in ("grid","gravity"):
            a=[v[mode] for v in pairs]; h=[v[mode+"_protected"] for v in pairs]
            avg=lambda rs,field:float(np.mean([float(t[field]) for t in rs if t[field]!=""]))
            results[mode]={"baseline_average_error":avg(a,"overall"),"protected_average_error":avg(h,"overall"),
                           "tables_with_protection":sum(int(t["exception_cells"])>0 for t in h),
                           "avg_exception_bytes":avg(h,"exception_bytes")}
            if h[0]["rare_count_mae"]!="":
                results[mode].update(baseline_pocket_count_mae=avg(a,"rare_count_mae"),protected_pocket_count_mae=avg(h,"rare_count_mae"),
                                     baseline_pocket_sum_loss=avg(a,"rare_sum_error"),protected_pocket_sum_loss=avg(h,"rare_sum_error"),
                                     protected_rows_fraction=avg(h,"fraction_rare_protected"))
        out[b][family]=results
(p/"breakdown.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
