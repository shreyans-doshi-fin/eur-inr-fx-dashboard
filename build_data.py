"""Download raw series from FRED (public CSV endpoint) and compile the monthly INR/USD dataset."""
import pandas as pd, io, subprocess, os
SERIES = {
 "EXINUS":"usd_spot_inr_per_usd",       # monthly avg INR per USD
 "EXUSEU":"usd_per_eur",                # monthly avg USD per EUR
 "INDCPIALLMINMEI":"cpi_india",         # India CPI all items (OECD via FRED), 2015=100
 "CP0000EZ19M086NEST":"cpi_ea",         # Euro area (19) HICP all items, 2015=100 (Eurostat)
 "IRSTCI01INM156N":"short_rate_india",  # India immediate (call money) rate, % p.a.
 "ECBDFR":"short_rate_ea",              # ECB deposit facility rate, % p.a. (daily, averaged to monthly)
 "INDIRLTLT01STM":"long_rate_india",    # India 10y govt bond yield, % p.a.
 "IRLTLT01EZM156N":"long_rate_ea",      # Euro area 10y govt bond yield, % p.a. (OECD via FRED)
}
os.makedirs("data/raw",exist_ok=True)
frames=[]
for sid,name in SERIES.items():
    url=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    txt=subprocess.run(["curl","-s","-m","60",url],capture_output=True,text=True).stdout
    open(f"data/raw/{sid}.csv","w").write(txt)
    d=pd.read_csv(io.StringIO(txt),parse_dates=["observation_date"]).set_index("observation_date")
    d.columns=[name]; d[name]=pd.to_numeric(d[name],errors="coerce"); 
    if sid=="ECBDFR": d=d.resample("MS").mean()
    frames.append(d)
df=pd.concat(frames,axis=1).sort_index()
df=df[df.index>="1999-01-01"]
df["spot_inr_per_eur"]=df.usd_spot_inr_per_usd*df.usd_per_eur   # derived: INR per EUR = INR/USD x USD/EUR
df["infl_india_yoy"]=(df.cpi_india/df.cpi_india.shift(12)-1)*100
df["infl_ea_yoy"]=(df.cpi_ea/df.cpi_ea.shift(12)-1)*100
df["infl_diff"]=df.infl_india_yoy-df.infl_ea_yoy
df["short_diff"]=df.short_rate_india-df.short_rate_ea
df["long_diff"]=df.long_rate_india-df.long_rate_ea
df["spot_yoy_pct"]=(df.spot_inr_per_eur/df.spot_inr_per_eur.shift(12)-1)*100
df.index.name="date"
df.to_csv("data/eur_inr_dataset.csv",float_format="%.6f")
print(df.tail(3).T); print(df.apply(lambda s:s.last_valid_index()))
