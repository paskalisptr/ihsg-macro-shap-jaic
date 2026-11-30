"""Reviewer revision: is the domestic/global relationship stable over 2021-2026?
1. Wald tests (HAC) by calendar year. 2. Rolling 252-day Wald p-values. 3. Sample-split (Chow-type) test at train_end
   using interaction terms with HAC errors. Outputs: rq1_stability_year.csv, rq1_stability_chow.csv, rq1_rolling_wald.csv, figure."""
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "config.yaml").read_text()); G = cfg["groups"]
TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
df = pd.read_csv(ROOT / "data_processed" / "dataset_final.csv", index_col=0, parse_dates=True)
dom = [f"{n}_lag1" for n in G["domestic"]]; glo = [f"{n}_lag1" for n in G["global"]]
y = df["return_ihsg"]; X = df[dom + glo]

def fit(yy, XX):
    Z = sm.add_constant((XX - XX.mean()) / XX.std())  # same HAC rule as 03_ols_wald.py
    return sm.OLS(yy, Z).fit(cov_type="HAC", cov_kwds={"maxlags": int(4 * (len(yy) / 100) ** (2 / 9))}), Z

def wald(res, cols):
    r = res.wald_test([f"{c} = 0" for c in cols], use_f=True, scalar=True)
    return float(r.statistic), float(r.pvalue), int(r.df_num), int(r.df_denom)

rows = []
for yr, g in df.groupby(df.index.year):
    res, _ = fit(y[g.index], X.loc[g.index])
    (fd, pd_, k1, d1), (fg, pg, k2, d2) = wald(res, dom), wald(res, glo)
    rows.append({"year": yr, "n": len(g), "F_domestic": fd, "p_domestic": pd_, "F_global": fg, "p_global": pg,
                 "r2": res.rsquared})
pd.DataFrame(rows).round(4).to_csv(TAB / "rq1_stability_year.csv", index=False)

# Chow-type: interaction of every standardized regressor with a post-train_end dummy
post = (df.index > pd.Timestamp(cfg["dates"]["train_end"])).astype(float)
Zs = (X - X.mean()) / X.std()
D = pd.concat([Zs, Zs.mul(post, axis=0).add_suffix("_post")], axis=1); D.insert(0, "post", post); D = sm.add_constant(D)
res = sm.OLS(y, D).fit(cov_type="HAC", cov_kwds={"maxlags": int(4 * (len(y) / 100) ** (2 / 9))})
def block(cols, label):
    f, p, k, d = wald(res, cols); return {"test": label, "F": f, "p": p, "df": f"{k},{d}"}
chow = [block(["post"] + [c + "_post" for c in dom + glo], "all coefficients equal across periods"),
        block([c + "_post" for c in glo], "global slopes equal across periods"),
        block([c + "_post" for c in dom], "domestic slopes equal across periods")]
pd.DataFrame(chow).round(4).to_csv(TAB / "rq1_stability_chow.csv", index=False)

W, STEP, out = 252, 21, []
for s in range(0, len(df) - W + 1, STEP):
    g = df.index[s:s + W]
    if (X.loc[g].std() == 0).any(): continue  # a regressor is constant in this window (e.g. no policy-rate change), Wald undefined
    r, _ = fit(y[g], X.loc[g])
    out.append({"end": g[-1], "p_domestic": wald(r, dom)[1], "p_global": wald(r, glo)[1]})
roll = pd.DataFrame(out); roll.round(4).to_csv(TAB / "rq1_rolling_wald.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(roll["end"], roll["p_global"], color="#d62728", label="Global group"); ax.plot(roll["end"], roll["p_domestic"], color="#1f77b4", label="Domestic group")
ax.axhline(0.05, ls="--", color="grey", lw=1, label="p = 0.05"); ax.set_yscale("log"); ax.set_ylabel("Wald test p-value (log scale)")
ax.set_xlabel("End of 252-day window"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "rq1_rolling_wald.png", dpi=300)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(chow).round(4).to_string(index=False))
print("windows used:", len(roll), "of", len(range(0, len(df) - W + 1, STEP)), "global p<0.05:", (roll.p_global < .05).mean().round(3), "domestic p<0.05:", (roll.p_domestic < .05).mean().round(3))
