import streamlit as st, plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from analysis import *

st.set_page_config(page_title="EUR/INR (INR per EUR): PPP, IRP & Fisher dashboard", layout="wide")
df = load()
st.title("EUR/INR: international finance dashboard (INR per 1 EUR)")
st.caption("All data downloaded from FRED (St. Louis Fed). Spot = INR per 1 EUR, monthly average, derived as INR per USD (EXINUS) x USD per EUR (EXUSEU). Foreign economy = euro area.")

with st.sidebar:
    st.header("Controls")
    start = st.slider("Show from year", 1999, 2020, 1999)
    base_year = st.slider("PPP base year (S0 = equilibrium)", 1999, 2020, 2010)
    tol = st.slider("Misvaluation band (+/- %)", 1, 20, 5)
    rate = st.radio("Interest rate used for tabs B and C", ["short", "long"], index=0,
                    format_func=lambda x: {"short": "Short-term (India call money vs ECB deposit rate), 1999-2026", "long": "10Y govt bond yields, 2011-Jan 2026 (euro series ends Jan 2026)"}[x])
    st.markdown("**Data end dates:** spot, euro CPI, rates to Oct 2026. India CPI (OECD via FRED) ends Mar 2025, so PPP and Fisher tabs end there.")

t1, t2, t3 = st.tabs(["A. PPP & currency misalignment", "B. Interest parity & carry trade", "C. International Fisher effect"])

with t1:
    d, badge, last, (S0, Pin0, Pea0) = ppp(df, base_year, tol)
    d = d[d.index.year >= max(start, base_year)] if start > base_year else d[d.index.year >= start]
    c1, c2, c3 = st.columns(3)
    c1.metric("Actual spot (latest PPP-valid month)", f"{d.spot_inr_per_eur.iloc[-1]:.2f}", help=str(d.index[-1].date()))
    c2.metric("PPP-implied spot", f"{d.ppp_spot.iloc[-1]:.2f}")
    c3.metric("Misalignment", f"{d.misalign_pct.iloc[-1]:+.1f}%")
    (st.error if "UNDER" in badge else st.success if "OVER" in badge else st.info)(f"Status badge: **{badge}**  (as of {d.index[-1]:%b %Y}; S/S* - 1 = {d.misalign_pct.iloc[-1]:+.1f}%, band +/-{tol}%)")
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d.spot_inr_per_eur, name="Actual spot (INR/EUR)")
    fig.add_scatter(x=d.index, y=d.ppp_spot, name="PPP-implied spot", line=dict(dash="dash"))
    fig.update_layout(title=f"Actual vs relative-PPP implied spot (base year {base_year}: S0={S0:.2f})", yaxis_title="INR per EUR", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    f2 = px.area(d, y="misalign_pct", title="Misalignment: (Spot / PPP spot - 1) in %")
    f2.add_hline(y=tol, line_dash="dot"); f2.add_hline(y=-tol, line_dash="dot")
    st.plotly_chart(f2, width="stretch")
    st.caption("Positive = more rupees per euro than relative PPP implies, i.e. INR undervalued (EUR overvalued). Relative PPP depends on the chosen base year.")

with t2:
    c = carry(df, rate); c = c[c.index.year >= start]
    c = c.assign(carry_index=100 * (1 + c.carry_ret_m.fillna(0)).cumprod())
    s = carry_stats(c)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Latest yield differential (IN - EA)", f"{c.yield_diff.iloc[-1]:.2f} pp")
    k2.metric("Latest 12m INR depreciation", f"{c.spot_dep_yoy.dropna().iloc[-1]:+.2f}%")
    k3.metric("Carry profitability index (12m, %)", f"{s['latest_pi']:+.2f}", help="yield differential minus 12m INR depreciation, as of " + str(s['latest_date'].date()))
    k4.metric("Carry trade Sharpe (full window)", f"{s['sharpe']:.2f}")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=c.index, y=c.spot_dep_yoy, name="Annual spot change (+ = INR depreciates), %", opacity=.5, secondary_y=False)
    fig.add_scatter(x=c.index, y=c.yield_diff, name="Yield differential IN - EA (pp)", line=dict(color="crimson"), secondary_y=False)
    fig.update_layout(title="Yield differential vs annual spot appreciation/depreciation", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    f2 = px.line(c, y="carry_index", title="Uncovered carry trade index (borrow EUR, lend INR, rebalanced monthly; start = 100)")
    st.plotly_chart(f2, width="stretch")
    f3 = px.area(c.dropna(subset=["carry_pi_12m"]), y="carry_pi_12m", title="Carry profitability index, rolling 12m (yield differential - INR depreciation, %)")
    st.plotly_chart(f3, width="stretch")
    verdict = "UIP broadly holds (carry ~ zero on average)" if abs(s['ann_return']) < s['ann_vol'] / 2 else ("Carry earned a premium (UIP rejected)" if s['ann_return'] > 0 else "Carry lost money (INR depreciated more than UIP predicts)")
    st.info(f"Annualised carry return {s['ann_return']:.2f}% | vol {s['ann_vol']:.2f}% | share of months with profitable 12m carry {s['hit_rate']:.0f}%.  Reading: **{verdict}**.")
    st.caption("Covered interest parity cannot be tested here: FRED has no INR forward rates. Uncovered parity (UIP) is tested ex post using realised spot changes.")

with t3:
    f, r = fisher(df[df.index.year >= max(start, 1969)], rate)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Slope (beta) of rate diff on inflation diff", f"{r['beta']:.2f}", help="Fisher effect predicts 1.0")
    k2.metric("HAC std. error", f"{r['se_beta']:.2f}")
    k3.metric("R-squared", f"{r['r2']:.2f}")
    k4.metric("Observations", f"{r['n']}")
    (st.success if r['holds'] else st.warning)(f"Diagnostic: **{'Fisher effect NOT rejected' if r['holds'] else 'Fisher effect REJECTED'}** (H0: beta = 1, t = {r['t_vs_one']:.1f}, 5% critical value 1.96). Sample {r['start']:%b %Y} to {r['end']:%b %Y}.")
    fig = px.scatter(f, x="infl_diff", y="rate_diff", color=f.index.year,
                     labels={"infl_diff": "Inflation differential IN - EA (pp)", "rate_diff": "Nominal rate differential IN - EA (pp)", "color": "Year"},
                     title="International Fisher effect: nominal rate differential vs inflation differential")
    xs = [f.infl_diff.min(), f.infl_diff.max()]
    fig.add_scatter(x=xs, y=[r["alpha"] + r["beta"] * v for v in xs], mode="lines", name=f"OLS fit (beta={r['beta']:.2f})", line=dict(color="crimson"))
    fig.add_scatter(x=xs, y=xs, mode="lines", name="Fisher line (45 degrees, beta=1)", line=dict(dash="dash", color="black"))
    st.plotly_chart(fig, width="stretch")
    f2 = make_subplots(specs=[[{"secondary_y": True}]])
    f2.add_scatter(x=f.index, y=f.rate_diff, name="Rate differential (pp)", secondary_y=False)
    f2.add_scatter(x=f.index, y=f.infl_diff, name="Inflation differential (pp)", secondary_y=True)
    f2.update_layout(title="Dual-axis view over time", hovermode="x unified")
    st.plotly_chart(f2, width="stretch")
    st.caption("Uses realised YoY CPI inflation as proxy for expected inflation. A persistent positive intercept means a real-rate premium on INR assets.")

with st.expander("Data table and download"):
    st.dataframe(df.tail(60))
    st.download_button("Download full dataset (CSV)", df.to_csv().encode(), "eur_inr_dataset.csv")
