"""Deterministic 2-D density clustering with optional, separate particle relaxation."""
from argparse import ArgumentParser
from collections import Counter, deque
import csv
from dataclasses import asdict, dataclass
from math import cos, fsum, hypot, isfinite, pi, sin
from pathlib import Path
import json
from random import Random
from statistics import median

NOISE = -1
MAX_POINTS = 2000
MAX_RELAX_WORK = 12_000_000


@dataclass(frozen=True)
class Fit:
    labels: tuple
    sizes: tuple
    centroids: tuple
    radius: float
    min_samples: int
    relaxed_normalized: tuple | None
    termination: str = "density_graph_complete"


def _points(rows):
    result = []
    for row in rows:
        if len(result) == MAX_POINTS:
            raise ValueError(f"Use at most {MAX_POINTS} points.")
        try:
            x, y = row
            if isinstance(x, (bool, str)) or isinstance(y, (bool, str)):
                raise ValueError
            xy = (float(x), float(y))
            if not all(isfinite(v) for v in xy):
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Row {len(result)+1} must contain two finite numbers.") from None
        result.append(xy)
    return result


def _normalized(points):
    if not points:
        return []
    # Scaling before subtraction avoids overflow for opposite-signed extremes.
    unit = max(abs(x) for row in points for x in row) or 1.0
    scaled = [(x/unit, y/unit) for x, y in points]
    x0 = min(x for x, _ in scaled)
    y0 = min(y for _, y in scaled)
    extent = max(max(x for x, _ in scaled)-x0, max(y for _, y in scaled)-y0) or 1.0
    return [((x-x0)/extent, (y-y0)/extent) for x, y in scaled]


def _radius(points, factor):
    nearest = []
    for i, p in enumerate(points):
        distance = min((hypot(p[0]-q[0], p[1]-q[1]) for j, q in enumerate(points) if i!=j and p!=q),
                       default=0.0)
        if distance>0:
            nearest.append(distance)
    return factor*median(nearest) if nearest else 0.0


def _neighbors(points, radius):
    neighbors = [[(i, 0.0)] for i in range(len(points))]
    # Roundoff near a closed ball boundary should not change under a unit conversion.
    edge = radius + radius*1e-12
    for i, (x,y) in enumerate(points):
        for j in range(i):
            u,v = points[j]
            d = hypot(x-u,y-v)
            if d <= edge:
                neighbors[i].append((j,d))
                neighbors[j].append((i,d))
    return neighbors


def _partition(neighbors, weights, min_samples):
    core = [sum(weights[j] for j,_ in row) >= min_samples for row in neighbors]
    labels = [NOISE]*len(core)
    count = 0
    # Sorted unique original coordinates define stable component IDs.
    for i, is_core in enumerate(core):
        if not is_core or labels[i]!=NOISE:
            continue
        todo = deque([i])
        labels[i]=count
        while todo:
            at=todo.popleft()
            for j,_ in neighbors[at]:
                if core[j] and labels[j]==NOISE:
                    labels[j]=count
                    todo.append(j)
        count+=1
    for i, is_core in enumerate(core):
        if not is_core:
            choices=((round(d,14),labels[j]) for j,d in neighbors[i] if core[j])
            choice=min(choices,default=None)
            if choice is not None:
                labels[i]=choice[1]
    return labels,count


def _relax(normalized, weights, groups, steps, radius):
    work = steps*sum(len(g)**2 for g in groups)
    if work>MAX_RELAX_WORK:
        raise ValueError("Relaxation exceeds the work limit; use fewer points or steps.")
    at=list(normalized)
    soft=max(radius/8,0.002)
    cap=max(min(radius/8,0.03),0.001)
    for _ in range(steps):
        new=list(at)
        for group in groups:
            if len(group)<2:
                continue
            grad=[[0.0,0.0] for _ in group]
            # Softened symmetric pair interactions. The common step cap preserves
            # the weighted centroid; it is not a per-point clipping operation.
            for a,i in enumerate(group):
                for b in range(a):
                    j=group[b]
                    dx,dy=at[j][0]-at[i][0],at[j][1]-at[i][1]
                    denom=(dx*dx+dy*dy+soft*soft)**1.5
                    for axis,component in enumerate((dx,dy)):
                        g=component/denom
                        grad[a][axis]+=g*weights[j]
                        grad[b][axis]-=g*weights[i]
            peak=max(hypot(*row) for row in grad)
            if peak:
                scale=min(0.001,cap/peak)
                for i,(gx,gy) in zip(group,grad):
                    new[i]=(at[i][0]+scale*gx, at[i][1]+scale*gy)
        at=new
    return at


def fit(rows, *, radius=None, radius_factor=3.0, min_samples=2, relax_steps=0):
    """Return original-row labels; -1 is noise. Radius is in normalized units."""
    if type(min_samples) is not int or not 1 <= min_samples <= MAX_POINTS:
        raise ValueError(f"min_samples must be an integer from 1 to {MAX_POINTS}.")
    if type(relax_steps) is not int or not 0 <= relax_steps <= 100:
        raise ValueError("relax_steps must be an integer from 0 to 100.")
    if type(radius_factor) not in (int,float) or not 0 < radius_factor <= 100:
        raise ValueError("radius_factor must be in (0, 100].")
    if radius is not None and (type(radius) not in (int,float) or not 0 <= radius <= 100):
        raise ValueError("radius must be in [0, 100] normalized units.")
    rows=_points(rows)
    counts=Counter(rows)
    unique=sorted(counts)
    order={p:i for i,p in enumerate(unique)}
    weights=[counts[p] for p in unique]
    normalized=_normalized(unique)
    chosen=float(radius) if radius is not None else _radius(normalized,radius_factor)
    labels,n=_partition(_neighbors(normalized,chosen),weights,min_samples)
    groups=[[] for _ in range(n)]
    for i,label in enumerate(labels):
        if label!=NOISE:
            groups[label].append(i)
    sizes=tuple(sum(weights[i] for i in group) for group in groups)
    # Multiply by bounded weight fractions before summation to avoid overflow.
    def coordinate(g, axis, count):
        vector=[unique[i][axis] for i in g]
        unit=max(map(abs,vector))
        return (min(1.,max(-1.,fsum((v/unit)*(weights[i]/count) for i,v in zip(g,vector))))*unit
                if unit else 0.0)
    centroids=tuple(tuple(coordinate(g,axis,m) for axis in (0,1)) for g,m in zip(groups,sizes))
    relaxed=_relax(normalized,weights,groups,relax_steps,chosen) if relax_steps else None
    return Fit(tuple(labels[order[x]] for x in rows),sizes,centroids,chosen,min_samples,
               tuple(relaxed[order[x]] for x in rows) if relaxed is not None else None)


def demo(seed):
    r=Random(seed)
    upper=[(cos(i*pi/49),sin(i*pi/49)) for i in range(50)]
    lower=[(1-cos(i*pi/49),0.5-sin(i*pi/49)) for i in range(50)]
    return [(x+r.uniform(-0.025,0.025),y+r.uniform(-0.025,0.025)) for x,y in upper+lower]


def from_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for i,row in enumerate(csv.reader(stream),1):
            if i==1 and [col.strip().lower() for col in row]==["x","y"]:
                continue
            if not row:
                continue
            try:
                yield tuple(float(x) for x in row)
            except ValueError:
                raise ValueError(f"CSV line {i} contains an invalid number.") from None


def main(argv=None):
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("csv",nargs="?",type=Path,help="two-column x,y CSV; default: reproducible crescents demo")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--radius",type=float)
    parser.add_argument("--radius-factor",type=float,default=3.0)
    parser.add_argument("--min-samples",type=int,default=2)
    parser.add_argument("--relax-steps",type=int,default=0)
    args=parser.parse_args(argv)
    try:
        out=fit(from_csv(args.csv) if args.csv else demo(args.seed),radius=args.radius,
            radius_factor=args.radius_factor,min_samples=args.min_samples,relax_steps=args.relax_steps)
    except (ValueError,OSError,UnicodeError,csv.Error) as error:
        parser.exit(2,f"Clustering failed: {error}\n")
    print(json.dumps(asdict(out)|{"cluster_count":len(out.sizes),"noise_count":out.labels.count(NOISE)},allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
