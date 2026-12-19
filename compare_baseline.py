"""Optional audit harness (scikit-learn only; not a runtime dependency)."""
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from main import fit


def main():
    print("seed,method,groups,noise,adjusted_rand")
    for seed in (42,7,11,17,23,91):
        x,y=make_moons(n_samples=100,noise=.025,random_state=seed)
        r=fit(x)
        db=DBSCAN(eps=.2,min_samples=4).fit_predict(x)
        for name,labels in (("repair",r.labels),("DBSCAN",db)):
            print(f"{seed},{name},{len(set(labels)-{-1})},{sum(label==-1 for label in labels)},{adjusted_rand_score(y,labels):.4f}")


if __name__=="__main__":
    main()
