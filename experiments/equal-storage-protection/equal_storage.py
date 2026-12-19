"""Reproducible comparison of fixed-size summaries for approximate range queries."""
from pathlib import Path
from struct import Struct
from time import perf_counter
import argparse,csv,json,math
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

HEADER=Struct("<8sQQ")
MAGIC=b"FMACQ1\0\0"
RECORD=np.dtype("<f8")
MODES=("sample","kd_bins","minibatch_kmeans","nearest_merge","ward_merge","gravity_merge")
FAMILIES=("blobs","filaments","rare_pocket")
SIZES=(64,256,1024)


def dataset(family,n,seed):
    rng=np.random.default_rng(seed)
    if family=="blobs":
        centers=np.array([[.20,.22],[.30,.75],[.80,.34],[.78,.80],[.53,.54]])
        idx=rng.choice(len(centers),size=n,p=[.34,.26,.20,.14,.06])
        spread=np.array([.035,.095,.045,.075,.025])
        xy=centers[idx]+rng.normal(size=(n,2))*spread[idx,None]
        value=1+idx*.6+.25*rng.random(n)+xy[:,0]
    elif family=="filaments":
        t=rng.uniform(.04,.96,n)
        line=rng.choice(2,n,p=[.56,.44])
        y=.31+.12*np.sin(2*np.pi*t)+.13*line
        xy=np.c_[t,y]+rng.normal(0,.013,(n,2))
        value=1+2*line+3*t+.35*np.cos(6*np.pi*t)+rng.random(n)*.2
    elif family=="rare_pocket":
        rare=np.zeros(n,dtype=bool);rare[:round(n*.005)]=True;rng.shuffle(rare)
        xy=np.c_[rng.beta(1.6,4,n),rng.beta(2,2.5,n)]
        xy[rare]=rng.normal((.92,.065),(.006,.007),(rare.sum(),2))
        value=1+3*xy[:,0]+2*xy[:,1]+rng.random(n)*.4
        value[rare]+=19
    else:
        raise ValueError(family)
    return np.clip(xy,0,1),value


def summarize_cells(x,y,groups):
    return np.asarray([[*x[idx].mean(axis=0),len(idx),y[idx].mean()] for idx in groups],dtype=RECORD)


def kd_bins(x,y,m):
    groups=[np.arange(len(x))]
    while len(groups)<m:
        nxt=[]
        for idx in groups:
            xx=x[idx]
            axis=int(np.argmax(np.ptp(xx,axis=0)))
            cut=len(idx)//2
            half=idx[np.argpartition(xx[:,axis],cut)]
            nxt.extend([half[:cut],half[cut:]])
        groups=nxt
    return summarize_cells(x,y,groups)


def mbkm(x,y,m,seed):
    km=MiniBatchKMeans(n_clusters=m,random_state=seed,n_init=1,batch_size=2048,
                       max_iter=30,max_no_improvement=6,reassignment_ratio=.01)
    km.fit(x)
    ids=km.predict(x)
    counts=np.bincount(ids,minlength=m)
    means=np.column_stack([np.bincount(ids,weights=x[:,i],minlength=m) for i in (0,1)])
    values=np.bincount(ids,weights=y,minlength=m)
    # Empty clusters are zero-mass records for exact budget equality.
    divisor=np.maximum(1,counts)
    return np.c_[means/divisor[:,None],counts,values/divisor]


def sample_rows(x,y,m,seed):
    idx=np.random.default_rng(seed).choice(len(x),m,replace=False)
    return np.c_[x[idx],np.full(m,len(x)/m),y[idx]]


def agglomerate(seeds,m,method):
    r=seeds.copy()
    while len(r)>m:
        k=min(9,len(r))
        d,nn=cKDTree(r[:,:2]).query(r[:,:2],k=k)
        us=np.repeat(np.arange(len(r)),k)
        vs=nn.reshape(-1)
        ss=np.column_stack([np.minimum(us,vs),np.maximum(us,vs)])
        ss=np.unique(ss[ss[:,0]!=ss[:,1]],axis=0)
        a,b=ss.T
        r2=((r[a,:2]-r[b,:2])**2).sum(axis=1)
        ma,mb=r[a,2],r[b,2]
        if method=="gravity_merge": score=-(ma*mb)/(r2+.006**2)
        elif method=="ward_merge": score=(ma*mb/(ma+mb))*r2
        elif method=="nearest_merge": score=r2
        else: raise ValueError(method)
        seen=np.zeros(len(r),bool); new=[]
        max_merges=len(r)-m
        for z in np.lexsort((b,a,score)):
            i,j=a[z],b[z]
            if seen[i] or seen[j]:
                continue
            w=r[i,2]+r[j,2]
            out=(r[i]*r[i,2]+r[j]*r[j,2])/w
            out[2]=w
            new.append(out);seen[i]=seen[j]=True
            if len(new)==max_merges:
                break
        if not new: raise RuntimeError("No eligible merge.")
        r=np.vstack([r[~seen],new])
    return r


def encode(r,n):
    assert r.ndim==2 and r.shape[1]==4 and np.isfinite(r).all()
    assert (r[:,2]>=0).all() and np.isclose(r[:,2].sum(),n)
    result=HEADER.pack(MAGIC,n,len(r))+np.asarray(r,dtype=RECORD).tobytes()
    assert len(result)==24+32*len(r)
    return result


def decode(blob):
    magic,n,k=HEADER.unpack_from(blob)
    assert magic==MAGIC and len(blob)==24+32*k
    return n,np.frombuffer(blob,dtype=RECORD,offset=24).reshape(k,4)


def workload(x,seed):
    rng=np.random.default_rng(seed+100000)
    centers=np.vstack([rng.uniform(0,1,(64,2)),x[rng.choice(len(x),32,replace=False)]])
    half=np.exp(rng.uniform(math.log(.015),math.log(.34),(len(centers),2)))
    return np.c_[np.clip(centers-half,0,1),np.clip(centers+half,0,1)]


def query(x,w,payload,q):
    output=[]
    for x0,y0,x1,y1 in q:
        take=(x[:,0]>=x0)&(x[:,0]<=x1)&(x[:,1]>=y0)&(x[:,1]<=y1)
        output.append([w[take].sum(),payload[take].sum()])
    return np.asarray(output)


def benchmark(n,seeds,sizes,families):
    for f in families:
        for seed in seeds:
            xy,y=dataset(f,n,seed)
            q=workload(xy,seed)
            if f=="rare_pocket": q=np.vstack([q,[.90,.045,.94,.085]])
            truth=query(xy,np.ones(n),y,q)
            floors=np.maximum(1,[n*.001,y.sum()*.001])
            for m in sizes:
                fine_start=perf_counter()
                fine=kd_bins(xy,y,8*m)
                extra=perf_counter()-fine_start
                for mode in MODES:
                    start=perf_counter()
                    if mode=="sample": r=sample_rows(xy,y,m,seed)
                    elif mode=="kd_bins": r=kd_bins(xy,y,m)
                    elif mode=="minibatch_kmeans": r=mbkm(xy,y,m,seed)
                    else: r=agglomerate(fine,m,mode)
                    blob=encode(r,n)
                    build=perf_counter()-start+(extra if mode.endswith("_merge") else 0)
                    _,packed=decode(blob)
                    assert len(packed)==m
                    if mode!="sample":
                        assert np.isclose((packed[:,2]*packed[:,3]).sum(),y.sum())
                    start=perf_counter()
                    result=query(packed[:,:2],packed[:,2],packed[:,2]*packed[:,3],q)
                    took=perf_counter()-start
                    losses=np.abs(result-truth)/np.maximum(np.abs(truth),floors)
                    main=losses[:96]
                    yield {"family":f,"seed":seed,"records":n,"mode":mode,"representatives":m,"bytes":len(blob),
                       "count_error":float(main[:,0].mean()),"sum_error":float(main[:,1].mean()),"error":float(main.mean()),
                       "rare_count_absolute_error":float(abs(result[-1,0]-truth[-1,0])) if f=="rare_pocket" else None,
                       "rare_count_real":float(truth[-1,0]) if f=="rare_pocket" else None,
                       "rare_sum_relative_error":float(losses[-1,1]) if f=="rare_pocket" else None,
                       "build_seconds":build,"query_seconds":took}


def summarize(rows,sizes):
    summary={}
    for m in sizes:
        d={}
        for mode in MODES:
            one=[r for r in rows if r["representatives"]==m and r["mode"]==mode]
            assert len(set(r["bytes"] for r in one))==1
            d[mode]={field:float(np.mean([r[field] for r in one])) for field in ("error","count_error","sum_error")}
            d[mode]["median_build_seconds"]=float(np.median([r["build_seconds"] for r in one]))
            d[mode]["rare_count_error_rows"]=float(np.mean([r["rare_count_absolute_error"] for r in one if r["rare_count_real"] is not None]))
            d[mode]["rare_sum_error"]=float(np.mean([r["rare_sum_relative_error"] for r in one if r["rare_count_real"] is not None]))
        one=[r for r in rows if r["representatives"]==m and r["mode"]=="gravity_merge"]
        comparator={(r["family"],r["seed"]):r["error"] for r in rows if r["representatives"]==m and r["mode"]=="ward_merge"}
        delta=np.asarray([r["error"]-comparator[r["family"],r["seed"]] for r in one])
        summary[m]={"bytes":24+32*m,"methods":d,"best_mean":min(d,key=lambda k:d[k]["error"]),
                    "gravity_wins_over_ward":int(np.sum(delta<0)),"gravity_minus_ward":float(delta.mean()),
                    "datasets":len(delta),"by_family":{
                         f:{v:float(np.mean([r["error"] for r in rows if r["representatives"]==m and r["family"]==f and r["mode"]==v]))
                            for v in MODES} for f in FAMILIES if any(r["family"]==f for r in rows)}}
    return summary


def checks():
    r=np.array([[.3,.4,2,5],[.6,.7,3,9]],dtype=RECORD)
    data=encode(r,5); n,a=decode(data)
    assert n==5 and len(data)==88 and np.array_equal(a,r)
    answers=query(a[:,:2],a[:,2],a[:,2]*a[:,3],np.array([[0,0,1,1],[0,0,.5,.5]]))
    assert answers.tolist()==[[5.,37.],[2.,10.]]
    for mode in MODES[-3:]:
        final=agglomerate(r,1,mode)
        assert final[0,2]==5 and np.isclose(final[0,2]*final[0,3],37)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,default=200000)
    p.add_argument("--scale-smoke",action="store_true")
    args=p.parse_args();checks()
    seeds=(51,52,53,54) if not args.scale_smoke else (901,)
    sizes=SIZES if not args.scale_smoke else (256,)
    families=FAMILIES if not args.scale_smoke else ("rare_pocket",)
    directory=Path("scale_results" if args.scale_smoke else "equal_storage_results")
    directory.mkdir(exist_ok=True)
    rows=[]
    with (directory/"runs.csv").open("w",newline="") as fp:
        writer=None
        for r in benchmark(args.rows,seeds,sizes,families):
            if writer is None:
                writer=csv.DictWriter(fp,fieldnames=list(r));writer.writeheader()
            writer.writerow(r);fp.flush();rows.append(r)
    report=summarize(rows,sizes)
    (directory/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
