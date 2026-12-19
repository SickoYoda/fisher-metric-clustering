"""Equal-byte grid and gravity exception experiment; synthetic data only."""
from pathlib import Path
from struct import Struct
import csv,json,math
from time import perf_counter
import numpy as np
from scipy.ndimage import convolve
from equal_storage import (dataset,workload,query,kd_bins,agglomerate,mbkm,
                           encode,decode)
from occupancy_control import encode_grid,decoded_grid_queries

FAMILIES=("isolated_hot","isolated_quiet","embedded","dispersed","blobs")
MODES=("grid","grid_protected","gravity","gravity_protected","kmeans")
BUDGETS=(8216,32792)
SEEDS=range(211,217)
N=160000
FINE=64
HEAD=Struct("<8sQII")
EX=Struct("<Idd") # fine-cell ID, count, payload sum
GRID=b"FMACGP1\0"
GRAV=b"FMACAP1\0"


def fresh(f,n,seed):
    rng=np.random.default_rng(seed)
    if f=="blobs":
        x,y=dataset("blobs",n,seed)
        return x,y,None,None
    x=np.c_[rng.beta(1.7,4.6,n),rng.beta(2,2.8,n)]
    rare=np.zeros(n,dtype=bool)
    rare[rng.choice(n,round(.005*n),replace=False)]=True
    payload=lambda z:1+3*z[:,0]+1.5*z[:,1]
    jitter=rng.random(n)*.5
    if f=="dispersed":
        return x,payload(x)+jitter+18*rare,None,None
    if f=="embedded":
        center=np.array([rng.uniform(.24,.38),rng.uniform(.39,.59)])
    else:
        # Change location and shape across seeds without informing detector.
        center=np.array([rng.uniform(.74,.94),rng.uniform(.065,.19)])
    sigma=rng.uniform(.004,.012)
    phi=rng.uniform(0,2*np.pi)
    axes=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    x[rare]=center+(rng.normal(size=(rare.sum(),2))*np.array([sigma,.64*sigma]))@axes
    x=np.clip(x,0,1)
    y=payload(x)+jitter+(18*rare if f=="isolated_hot" else 0)
    # Fixed evaluation window, private to oracle/evaluation; no center passed to encoder.
    box=np.r_[center-.025,center+.025]
    return x,y,rare,box


def cell_ids(x,side):
    ij=np.minimum((x*side).astype(int),side-1)
    return ij[:,0]*side+ij[:,1]


def exceptions(x,y):
    ids=cell_ids(x,FINE)
    counts=np.bincount(ids,minlength=FINE**2).reshape(FINE,FINE)
    sums=np.bincount(ids,weights=y,minlength=FINE**2)
    ones=np.ones_like(counts,dtype=float)
    mass3=convolve(counts.astype(float),np.ones((3,3)),mode="constant")
    mass7=convolve(counts.astype(float),np.ones((7,7)),mode="constant")
    area3=convolve(ones,np.ones((3,3)),mode="constant")
    area7=convolve(ones,np.ones((7,7)),mode="constant")
    # Concentration in the inner patch relative to the surrounding ring.
    contrast=(mass3/area3+.25)/((mass7-mass3)/(area7-area3)+.25)
    active=(mass3>=len(x)*.0012)&(mass3<=len(x)*.022)&(contrast>=5)
    a,b=np.where(active)
    ordered=np.lexsort((b,a,-mass3[a,b],-contrast[a,b]))
    reserved=set()
    selected_windows=0
    for p in ordered:
        i,j=int(a[p]),int(b[p])
        box={u*FINE+v for u in range(max(0,i-1),min(FINE,i+2))
                            for v in range(max(0,j-1),min(FINE,j+2))}
        if reserved & box:
            continue
        reserved|=box
        selected_windows+=1
        if selected_windows==3:
            break
    order=sorted(z for z in reserved if counts.flat[z]>0)
    mask=np.isin(ids,order)
    return mask,[(z,int(counts.flat[z]),float(sums[z])) for z in order]


def coarse_body(x,y,side):
    ids=cell_ids(x,side)
    c=np.bincount(ids,minlength=side*side)
    s=np.bincount(ids,weights=y,minlength=side*side)
    return np.asarray(np.c_[c,s],dtype="<f8").tobytes()


def gravity_body(x,y,m):
    # The shared binary quantile partitioner returns exact powers of two.
    fine=1<<math.ceil(math.log2(8*m))
    return agglomerate(kd_bins(x,y,fine),m,"gravity_merge").astype("<f8").tobytes()


def hybrid_blob(x,y,b,method,mask,ex):
    stored=b"".join(EX.pack(*row) for row in ex)
    free=b-HEAD.size-len(stored)
    bgx,bgy=x[~mask],y[~mask]
    if method=="grid_protected":
        width=math.isqrt(free//16)
        raw=coarse_body(bgx,bgy,width)
        magic=GRID
    else:
        width=free//32
        raw=gravity_body(bgx,bgy,width)
        magic=GRAV
    # Count every header/exception/index/data byte and the actual reserved footprint.
    blob=HEAD.pack(magic,len(x),width,len(ex))+stored+raw
    return blob+bytes(b-len(blob))


def hybrid_queries(blob,q):
    magic,n,side,pn=HEAD.unpack_from(blob)
    ex=np.asarray([EX.unpack_from(blob,HEAD.size+i*EX.size) for i in range(pn)]).reshape(pn,3)
    offset=HEAD.size+pn*EX.size
    index=ex[:,0].astype(int)
    low=np.c_[index//FINE,index%FINE]/FINE
    high=low+1/FINE
    ex_results=[]
    for x0,y0,x1,y1 in q:
        w=np.maximum(0.,np.minimum(high,(x1,y1))-np.maximum(low,(x0,y0))).prod(axis=1)*FINE**2
        ex_results.append(w@ex[:,1:])
    if magic==GRAV:
        rows=np.frombuffer(blob,dtype="<f8",count=4*side,offset=offset).reshape(side,4)
        result=query(rows[:,:2],rows[:,2],rows[:,2]*rows[:,3],q)
    elif magic==GRID:
        body=np.frombuffer(blob,dtype="<f8",count=2*side*side,offset=offset).reshape(side,side,2)
        gl=np.arange(side)/side
        gu=gl+1/side
        lo=np.maximum(low[:,:,None],gl[None,None,:])
        hi=np.minimum(high[:,:,None],gu[None,None,:])
        covered=np.maximum(0,hi-lo)
        area=np.maximum(0,1/side**2-covered[:,0].T@covered[:,1])
        if np.any((area<1e-13)&(body[:,:,0]>0)):
            raise ValueError("Positive mass in wholly protected grid interior")
        area=np.where(area<1e-13,1.,area)
        result=[]
        for x0,y0,x1,y1 in q:
            x=np.maximum(0,np.minimum(gu,x1)-np.maximum(gl,x0))
            y=np.maximum(0,np.minimum(gu,y1)-np.maximum(gl,y0))
            overlap=np.maximum(0,np.minimum(hi,np.array([x1,y1])[None,:,None])-
                                   np.maximum(lo,np.array([x0,y0])[None,:,None]))
            z=np.maximum(0,x[:,None]*y[None,:]-overlap[:,0].T@overlap[:,1])/area
            result.append(np.einsum("ij,ijk->k",z,body))
    else:
        raise ValueError("Invalid format")
    return np.asarray(result)+np.asarray(ex_results)


def experiment():
    report=[]
    for f in FAMILIES:
        for seed in SEEDS:
            x,y,truth_rare,box=fresh(f,N,seed)
            qs=np.vstack([workload(x,seed+200000),[0,0,1,1]])
            if box is not None:
                qs=np.vstack([qs,box])
            truth=query(x,np.ones(len(x)),y,qs)
            t0=perf_counter()
            mask,ex=exceptions(x,y)
            detection=perf_counter()-t0
            protected_hits=None if truth_rare is None else float(np.mean(mask[truth_rare]))
            for B in BUDGETS:
                m=(B-HEADER_SIZE)//32
                for mode in MODES:
                    t=perf_counter()
                    if mode=="grid":
                        packed=encode_grid(x,y,m);res=decoded_grid_queries(packed,qs)
                    elif mode in {"grid_protected","gravity_protected"}:
                        packed=hybrid_blob(x,y,B,mode,mask,ex);res=hybrid_queries(packed,qs)
                    else:
                        if mode=="gravity":
                            raw=gravity_body(x,y,m)
                            r=np.frombuffer(raw,dtype="<f8").reshape(m,4)
                        else:
                            r=mbkm(x,y,m,seed)
                        packed=encode(r,len(x))
                        _,r=decode(packed)
                        res=query(r[:,:2],r[:,2],r[:,2]*r[:,3],qs)
                    elapsed=perf_counter()-t+(detection if mode.endswith("_protected") else 0)
                    assert len(packed)==B
                    assert np.allclose(res[96],truth[96]),(f,seed,mode,res[96],truth[96])
                    err=abs(res-truth)
                    score=err/np.maximum(truth,[len(x)*.001,y.sum()*.001])
                    protected=mode.endswith("_protected")
                    report.append(dict(family=f,seed=seed,mode=mode,bytes=B,overall=float(score[:96].mean()),
                        rare_count_mae=float(err[-1,0]) if box is not None else None,
                        rare_count_exact=float(truth[-1,0]) if box is not None else None,
                        rare_sum_error=float(score[-1,1]) if box is not None else None,
                        exception_cells=len(ex) if protected else 0,
                        exception_bytes=len(ex)*EX.size if protected else 0,
                        fraction_rare_protected=protected_hits if protected else None,elapsed=elapsed))
    return report


HEADER_SIZE=24


def summarize(rows):
    report={}
    for B in BUDGETS:
        report[B]={"methods":{},"by_family":{},"decision":{}}
        for f in (*FAMILIES,"pooled"):
            dst={}
            for m in MODES:
                z=[r for r in rows if r["bytes"]==B and r["mode"]==m and (f=="pooled" or r["family"]==f)]
                rare=[r for r in z if r["rare_count_mae"] is not None]
                dst[m]=dict(overall=float(np.mean([r["overall"] for r in z])),
                    median_elapsed=float(np.median([r["elapsed"] for r in z])),
                    avg_exception_bytes=float(np.mean([r["exception_bytes"] for r in z])),
                    rare_count_mae=float(np.mean([r["rare_count_mae"] for r in rare])) if rare else None,
                    rare_sum_error=float(np.mean([r["rare_sum_error"] for r in rare])) if rare else None,
                    fraction_rare_protected=float(np.mean([r["fraction_rare_protected"] for r in rare])) if rare and m.endswith("_protected") else None)
            if f=="pooled": report[B]["methods"]=dst
            else: report[B]["by_family"][f]=dst
        for m in ("grid","gravity"):
            base=report[B]["methods"][m]; new=report[B]["methods"][m+"_protected"]
            c=1-new["rare_count_mae"]/base["rare_count_mae"]
            s=1-new["rare_sum_error"]/base["rare_sum_error"]
            o=new["overall"]-base["overall"]
            report[B]["decision"][m]=dict(rare_count_reduction=c,rare_sum_reduction=s,absolute_overall_change=o,
                                        passes=bool(c>=.30 and s>=.30 and o<=.01))
    return report


if __name__=="__main__":
    rows=experiment()
    out=Path("hybrid_results");out.mkdir(exist_ok=True)
    with (out/"runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=summarize(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
