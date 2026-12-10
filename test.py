import pandas as pd
df = pd.read_csv("results_trials.csv")
res = []
for s in df.seed.unique():
    tr, te = df[df.seed != s], df[df.seed == s]
    for sg in sorted(df.sigma.unique()):
        t = tr[(tr.sigma == sg) & (tr["shift"] > 0)].groupby("shift").success.mean()
        best = t.idxmax()
        fixed = te[(te.sigma == sg) & (te["shift"] == 0.07)].success.mean()
        tuned = te[(te.sigma == sg) & (te["shift"] == best)].success.mean()
        res.append(dict(sigma=sg, seed=s, best=best, fixed=fixed, tuned=tuned))
r = pd.DataFrame(res).dropna()
print(r.groupby("sigma")[["fixed", "tuned"]].mean().round(3))
print(r.groupby("sigma").best.apply(list))
