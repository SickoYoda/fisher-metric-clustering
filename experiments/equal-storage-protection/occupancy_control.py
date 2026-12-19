"""Secondary workload-specific control, at the exact same on-disk byte budget."""
import csv,json,math
from pathlib import Path
from time import perf_counter
import numpy as np
from equal_storage import HEADER,FAMILIES,SIZES,dataset,workload,query

MAGIC=b"GRIDQ1\0\0"


def encode_grid(x,y,m):
    side=math.isqrt(2*m)
    cell=np.minimum((x*side).astype(int),side-1)
    flat=cell[:,0]*side+cell[:,1]
    counts=np.bincount(flat,minlength=side**2)
    sums=np.bincount(flat,weights=y,minlength=side**2)
    payload=np.asarray(np.c_[counts,sums],dtype="<f8").tobytes()
    blob=HEADER.pack(MAGIC,len(x),side)+payload+bytes(32*m-len(payload))
    assert len(blob)==24+32*m
    return blob


def decoded_grid_queries(blob,q):
    magic,n,side=HEADER.unpack_from(blob)
    assert magic==MAGIC
    grid=np.frombuffer(blob,dtype="<f8",offset=HEADER.size,count=side*side*2).reshape(side,side,2)
    lower=np.arange(side)/side
    upper=lower+1/side
    rows=[]
    for x0,y0,x1,y1 in q:
        xx=side*np.maximum(0,np.minimum(x1,upper)-np.maximum(x0,lower))
        yy=side*np.maximum(0,np.minimum(y1,upper)-np.maximum(y0,lower))
        rows.append(np.einsum("i,j,ijk->k",xx,yy,grid))
    return np.asarray(rows)


def run():
    rows=[]
    for f in FAMILIES:
        for seed in (51,52,53,54):
            n=200000
            x,y=dataset(f,n,seed)
            q=workload(x,seed)
            if f=="rare_pocket":
                q=np.vstack([q,[.90,.045,.94,.085]])
            truth=query(x,np.ones(n),y,q)
            for m in SIZES:
                start=perf_counter();blob=encode_grid(x,y,m);build=perf_counter()-start
                r=decoded_grid_queries(blob,q)
                assert np.allclose(decoded_grid_queries(blob,np.array([[0,0,1,1]])),[[n,y.sum()]])
                err=np.abs(r-truth)/np.maximum(np.abs(truth),[n*.001,y.sum()*.001])
                rows.append(dict(family=f,seed=seed,representatives=m,bytes=len(blob),error=float(err[:96].mean()),
                     count_error=float(err[:96,0].mean()),sum_error=float(err[:96,1].mean()),
                     rare_count_absolute_error=float(abs(r[-1,0]-truth[-1,0])) if f=="rare_pocket" else None,
                     rare_sum_relative_error=float(err[-1,1]) if f=="rare_pocket" else None, build_seconds=build))
    root=Path("secondary_grid_results");root.mkdir(exist_ok=True)
    with (root/"runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={m:{"error":float(np.mean([r["error"] for r in rows if r["representatives"]==m])),
                "rare_count_error_rows":float(np.mean([r["rare_count_absolute_error"] for r in rows if r["representatives"]==m and r["family"]=="rare_pocket"])),
                "median_build_seconds":float(np.median([r["build_seconds"] for r in rows if r["representatives"]==m]))} for m in SIZES}
    (root/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    run()
