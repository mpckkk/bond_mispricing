"""Exploratory weekly rank-correlation test. Usage: python rank_test.py out"""
import sys, pandas as pd
a = pd.read_csv(f"{sys.argv[1]}/predictions.csv")
a = a[a.learner == "gbm"]
ic = a.groupby(["week","arm"])[["y","yhat"]].apply(lambda g: g.y.corr(g.yhat, method="spearman")).unstack()
for name, x in {"A":ic.A, "B":ic.B, "P":ic.P, "B-A":ic.B-ic.A, "B-P":ic.B-ic.P}.items():
    x = x.dropna()
    print(f"{name:4s} mean={x.mean():.4f} t={x.mean()/(x.std()/len(x)**0.5):.2f} weeks={len(x)}")
