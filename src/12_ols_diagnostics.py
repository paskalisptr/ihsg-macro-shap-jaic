"""Reviewer revision: OLS coefficient table (HAC SE, 95% CI), residual diagnostics, extended forecast metrics.
Writes outputs/tables/rq1_coef_ci.csv, rq1_diagnostics.csv, rq2_metrics_extended.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox, het_arch, het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
df = pd.read_csv(ROOT / "data_processed" / "dataset_final.csv", index_col=0, parse_dates=True)
y, X = df["return_ihsg"], df.drop(columns="return_ihsg")
Z = sm.add_constant((X - X.mean()) / X.std())
lags = int(4 * (len(df) / 100) ** (2 / 9))  # same Newey-West rule as 03_ols_wald.py
res = sm.OLS(y, Z).fit(cov_type="HAC", cov_kwds={"maxlags": lags})  # same spec as 03_ols_wald.py

ci = res.conf_int()  # normal-based, matches the HAC z statistics
coef = pd.DataFrame({"beta": res.params, "hac_se": res.bse, "ci_low": ci[0], "ci_high": ci[1], "p": res.pvalues})
coef.round(6).to_csv(TAB / "rq1_coef_ci.csv")

plain = sm.OLS(y, Z).fit()
rows = {
    "Breusch-Pagan": het_breuschpagan(plain.resid, Z)[:2],
    "White": het_white(plain.resid, Z)[:2],
    "Breusch-Godfrey (5 lags)": acorr_breusch_godfrey(plain, nlags=5)[:2],
    "Ljung-Box residuals (10 lags)": tuple(acorr_ljungbox(plain.resid, [10]).values[0]),
    "ARCH-LM (5 lags)": het_arch(plain.resid, nlags=5)[:2],
    "Jarque-Bera": tuple(stats.jarque_bera(plain.resid)),
}
diag = pd.DataFrame(rows, index=["statistic", "p"]).T
diag.loc["Durbin-Watson"] = [durbin_watson(plain.resid), np.nan]
diag.loc["Excess kurtosis"] = [stats.kurtosis(plain.resid), np.nan]
diag.loc["Max VIF"] = [max(variance_inflation_factor(Z.values, i) for i in range(1, Z.shape[1])), np.nan]
diag.round(4).to_csv(TAB / "rq1_diagnostics.csv")

# Extended forecast metrics on the test set; naive = predict zero, as in 04_models.py
p = pd.concat([pd.read_csv(TAB / "rq2_predictions.csv"),
               pd.read_csv(TAB / "rq2_arimax_predictions.csv").assign(scheme="arimax")])
out = []
for (s, m), g in p.groupby(["scheme", "model"]):
    e, a = g["actual"] - g["pred"], g["actual"]
    out.append({"scheme": s, "model": m, "rmse": np.sqrt((e**2).mean()), "mae": e.abs().mean(),
                "rmse_ratio_naive": np.sqrt((e**2).mean() / (a**2).mean()),
                "r2_oos": 1 - (e**2).sum() / (a**2).sum()})
pd.DataFrame(out).round(6).to_csv(TAB / "rq2_metrics_extended.csv", index=False)
print(coef.round(5)); print(diag.round(4)); print(pd.DataFrame(out).round(4))
