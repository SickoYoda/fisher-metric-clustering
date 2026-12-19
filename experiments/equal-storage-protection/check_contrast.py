"""Label-aware diagnostic, never called by the compressor or experiment."""
import json
from pathlib import Path
import numpy as np
from compare_hybrids import FINE, N, SEEDS, fresh, cell_ids


def run():
    readings={}
    for family in ("isolated_hot", "isolated_quiet", "embedded"):
        r=[]
        for seed in SEEDS:
            x,_,_,box=fresh(family,N,seed)
            center=(box[:2]+box[2:])/2
            i,j=np.minimum((center*FINE).astype(int),FINE-1)
            table=np.bincount(cell_ids(x,FINE),minlength=FINE**2).reshape(FINE,FINE)
            core=int(table[i-1:i+2,j-1:j+2].sum())
            annulus=int(table[i-3:i+4,j-3:j+4].sum())-core
            r.append(dict(seed=seed,core=core,annulus=annulus,ratio=(core/9+.25)/(annulus/40+.25)))
        readings[family]=r
    p=Path("hybrid_results");p.mkdir(exist_ok=True)
    (p/"contrast_diagnostic.json").write_text(json.dumps(readings,indent=2))
    return readings


if __name__=="__main__": run()
