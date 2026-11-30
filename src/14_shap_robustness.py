"""Reviewer revision: is the SHAP domestic share robust to correlated features and to explainer settings?
1. Feature correlations (cross-group). 2. Interventional TreeExplainer (train background) vs default path-dependent.
3. Group permutation importance on the test set (whole group permuted jointly, 200 repeats).
Models are refit from rq2_best_params.json on the training period, so no saved model files are needed."""
import json
from pathlib import Path
import numpy as np, pandas as pd, shap, yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "config.yaml").read_text()); G, seed = cfg["groups"], cfg["seed"]
TAB = ROOT / "outputs" / "tables"
df = pd.read_csv(ROOT / "data_processed" / "dataset_final.csv", index_col=0, parse_dates=True)
cut = pd.Timestamp(cfg["dates"]["train_end"]); train, test = df[df.index <= cut], df[df.index > cut]
dom = [f"{n}_lag1" for n in G["domestic"]]; glo = [f"{n}_lag1" for n in G["global"]]; cols = dom + glo
is_dom = np.array([c in dom for c in cols])
ytr, yte = train["return_ihsg"], test["return_ihsg"]; Xtr, Xte = train[cols], test[cols]

# 1. correlations
C = df[cols].corr(); cross = C.loc[dom, glo].abs().stack().sort_values(ascending=False)
within_g = C.loc[glo, glo].where(~np.eye(len(glo), dtype=bool)).abs().stack().sort_values(ascending=False)
pd.DataFrame({"pair": [f"{a} ~ {b}" for a, b in cross.index], "abs_corr": cross.values}).head(10).round(3).to_csv(TAB / "rq3_cross_group_corr.csv", index=False)
print("max cross-group |corr|:", cross.head(3).round(3).to_dict()); print("max within-global |corr|:", within_g.head(2).round(3).to_dict())

# refit full-scheme models
P = json.load(open(TAB / "rq2_best_params.json"))
rf = RandomForestRegressor(random_state=seed, n_jobs=-1, **P["rf_full"]).fit(Xtr, ytr)
xgb = XGBRegressor(random_state=seed, enable_categorical=False, **P["xgb_full"]).fit(Xtr, ytr)
mu, sd = Xtr.mean(), Xtr.std(); lr = LinearRegression().fit((Xtr - mu) / sd, ytr)

def share(v):
    imp = np.abs(v).mean(axis=0); return imp[is_dom].sum() / imp.sum()

# 2. explainer settings
bg = shap.sample(Xtr, 200, random_state=seed)
rows = []
for name, m in (("rf", rf), ("xgb", xgb)):
    pdp = shap.TreeExplainer(m).shap_values(Xte)
    itv = shap.TreeExplainer(m, data=bg, feature_perturbation="interventional").shap_values(Xte)
    rows.append({"model": name, "path_dependent": share(pdp), "interventional": share(itv)})
Xz = (Xte - mu) / sd
rows.append({"model": "lr", "path_dependent": np.nan, "interventional": share(shap.LinearExplainer(lr, shap.maskers.Independent((Xtr - mu) / sd, max_samples=len(Xtr))).shap_values(Xz))})
pd.DataFrame(rows).round(4).to_csv(TAB / "rq3_shap_explainer_check.csv", index=False)

# 3. group permutation importance (increase in test RMSE when a group is permuted jointly)
rng = np.random.default_rng(seed)
def rmse(m, X): p = m.predict(X); return float(np.sqrt(np.mean((yte.values - p) ** 2)))
pred = {"rf": (rf, Xte), "xgb": (xgb, Xte), "lr": (lr, Xz)}
out = []
for name, (m, X) in pred.items():
    base = rmse(m, X); res = {"model": name, "base_rmse": base}
    for gname, gc in (("domestic", dom), ("global", glo)):
        inc = []
        for _ in range(200):
            Xp = X.copy(); Xp[gc] = X[gc].values[rng.permutation(len(X))]  # rows permuted together keep within-group correlation
            inc.append(rmse(m, Xp) - base)
        res[f"{gname}_rmse_increase"] = np.mean(inc)
    out.append(res)
perm = pd.DataFrame(out); perm["domestic_share_of_increase"] = perm.domestic_rmse_increase / (perm.domestic_rmse_increase + perm.global_rmse_increase)
perm.round(6).to_csv(TAB / "rq3_group_permutation.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(perm.round(5).to_string(index=False))
