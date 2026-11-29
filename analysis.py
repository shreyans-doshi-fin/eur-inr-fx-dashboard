import numpy as np, pandas as pd
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eur_inr_dataset.csv")
def load(path=DATA):
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")

# ---- Tab A: relative PPP -------------------------------------------------
def ppp(df, base_year=2010, tol=5.0):
    d = df.dropna(subset=["spot_inr_per_eur", "cpi_india", "cpi_ea"]).copy()
    b = d[d.index.year == base_year]
    S0, Pin0, Pea0 = b.spot_inr_per_eur.mean(), b.cpi_india.mean(), b.cpi_ea.mean()
    d["ppp_spot"] = S0 * (d.cpi_india / Pin0) / (d.cpi_ea / Pea0)       # S*_t = S0 (P_IN,t/P_IN,0)/(P_EA,t/P_EA,0)
    d["misalign_pct"] = (d.spot_inr_per_eur / d.ppp_spot - 1) * 100       # >0: more INR per EUR than PPP implies
    last = d.misalign_pct.iloc[-1]
    if last > tol: badge = "INR UNDERVALUED"
    elif last < -tol: badge = "INR OVERVALUED"
    else: badge = "INR FAIRLY VALUED (within band)"
    return d, badge, last, (S0, Pin0, Pea0)

# ---- Tab B: interest parity & carry trade ---------------------------------
def carry(df, rate="short"):
    iin, ius = f"{rate}_rate_india", f"{rate}_rate_ea"
    d = df.dropna(subset=["spot_inr_per_eur", iin, ius]).copy()
    d["yield_diff"] = d[iin] - d[ius]
    d["spot_dep_yoy"] = (d.spot_inr_per_eur / d.spot_inr_per_eur.shift(12) - 1) * 100   # +ve = INR depreciation
    # UIP deviation: realised INR depreciation minus the depreciation UIP predicts (the rate differential)
    d["uip_gap"] = d.spot_dep_yoy - d.yield_diff
    # Monthly carry: borrow EUR at i_EA, convert, lend INR at i_IN, convert back at next month's spot
    r = (1 + d[iin] / 1200) * d.spot_inr_per_eur / d.spot_inr_per_eur.shift(-1) - (1 + d[ius] / 1200)
    d["carry_ret_m"] = r.shift(1)    # return earned over the month ending at date t
    d["carry_index"] = 100 * (1 + d.carry_ret_m.fillna(0)).cumprod()
    d["carry_pi_12m"] = d.yield_diff - d.spot_dep_yoy    # 12m carry profitability: excess return in % (carry - depreciation)
    return d

def carry_stats(d):
    m = d.carry_ret_m.dropna()
    ann = m.mean() * 12 * 100
    vol = m.std() * np.sqrt(12) * 100
    return dict(ann_return=ann, ann_vol=vol, sharpe=ann / vol if vol else np.nan,
                hit_rate=(d.carry_pi_12m.dropna() > 0).mean() * 100,
                latest_pi=d.carry_pi_12m.dropna().iloc[-1], latest_date=d.carry_pi_12m.dropna().index[-1])

# ---- Tab C: international Fisher effect -----------------------------------
def fisher(df, rate="long"):
    d = df.dropna(subset=["infl_diff", f"{rate}_diff"]).copy()
    d["rate_diff"] = d[f"{rate}_diff"]
    x, y = d.infl_diff.values, d.rate_diff.values
    X = np.column_stack([np.ones_like(x), x]); n = len(y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ beta
    # Newey-West HAC standard errors (12 lags): monthly data with 12m overlapping inflation
    L = 12; XtXi = np.linalg.inv(X.T @ X); u = X * e[:, None]; S = u.T @ u
    for l in range(1, L + 1):
        w = 1 - l / (L + 1); G = u[l:].T @ u[:-l]; S += w * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    t1 = (beta[1] - 1) / se[1]
    holds = abs(t1) < 1.96
    return d, dict(alpha=beta[0], beta=beta[1], se_beta=se[1], r2=r2, n=n, t_vs_one=t1,
                   holds=holds, corr=np.corrcoef(x, y)[0, 1], start=d.index[0], end=d.index[-1])
