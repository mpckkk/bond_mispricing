"""Step 1b: build firm_inputs.csv from WRDS (FISD, CRSP, Compustat) and Treasury yields.
Usage: pip install wrds ; python build_firm_inputs.py out
Reads out/daily.csv, writes out/firm_inputs.csv and out/match_log.csv.
Risk-free: out/rates.csv (date,1,2,3,5,7,10,20,30 in percent) if present, e.g. swap rates;
otherwise FRED Treasury constant-maturity yields (a departure from Feldhutter-Schaefer)."""
import os, sys, numpy as np, pandas as pd, wrds
INCLUDE_MAKE_WHOLE = True      # False = strictly non-redeemable bonds only
EXCLUDE_FINANCIALS = True      # SIC 6000-6999: leverage is not comparable
out, log = sys.argv[1], []
def note(step, n): log.append((step, n)); print(f"{step}: {n:,}")
def dt(df, *cols):
    for c in cols: df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df
def inlist(x): return ",".join("'%s'" % str(v).replace("'", "") for v in x)

day = pd.read_csv(f"{out}/daily.csv", usecols=["bond_sym_id","cusip_id","d"], dtype={"bond_sym_id":str,"cusip_id":str})
dt(day, "d")
day["week"] = day.d + pd.to_timedelta((4-day.d.dt.weekday) % 7, unit="D")
panel = day[["bond_sym_id","cusip_id","week"]].dropna().drop_duplicates(["bond_sym_id","week"])
note("bonds with CUSIP", panel.bond_sym_id.nunique())
db = wrds.Connection()

# ---- bond terms
iss = db.raw_sql(f"""SELECT issue_id, complete_cusip AS cusip_id, coupon, maturity, coupon_type, interest_frequency,
    principal_amt, security_level, convertible, asset_backed, redeemable
    FROM fisd.fisd_mergedissue WHERE complete_cusip IN ({inlist(panel.cusip_id.unique())})""")
freq = pd.to_numeric(iss.interest_frequency, errors="coerce")
iss = iss[(iss.coupon_type=="F") & (freq==2) & (pd.to_numeric(iss.principal_amt)==1000) & (iss.security_level=="SEN")
          & (iss.convertible!="Y") & (iss.asset_backed!="Y")]
note("fixed semiannual $1,000 senior, non-convertible", len(iss))
ok = iss.redeemable=="N"
if INCLUDE_MAKE_WHOLE:
    red = db.raw_sql(f"SELECT * FROM fisd.fisd_mergedredemption WHERE issue_id IN ({inlist(iss.issue_id.astype(int))})")
    if "make_whole" not in red: sys.exit(f"No make_whole column; columns are {list(red)}")
    ok |= iss.issue_id.isin(red.issue_id[red.make_whole=="Y"])
iss = dt(iss[ok], "maturity")
note("after call-feature screen", len(iss))
p = panel.merge(iss[["issue_id","cusip_id","coupon","maturity"]], on="cusip_id")

# ---- ratings as of Thursday: lower of S&P and Moody's (the larger number)
SP = "AAA AA+ AA AA- A+ A A- BBB+ BBB BBB- BB+ BB BB- B+ B B- CCC+ CCC CCC- CC C D".split()
MD = "Aaa Aa1 Aa2 Aa3 A1 A2 A3 Baa1 Baa2 Baa3 Ba1 Ba2 Ba3 B1 B2 B3 Caa1 Caa2 Caa3 Ca C".split()
num = {r:i+1 for L in (SP,MD) for i,r in enumerate(L)}
rt = db.raw_sql(f"""SELECT issue_id, rating_type, rating_date, rating FROM fisd.fisd_ratings
    WHERE rating_type IN ('SPR','MR') AND issue_id IN ({inlist(iss.issue_id.astype(int))})""")
dt(rt, "rating_date"); rt["n"] = rt.rating.map(num)        # NR and withdrawn become missing
p["known"] = p.week - pd.Timedelta(days=1)
p = p.sort_values("known")
for a, g in rt.dropna(subset=["rating_date"]).groupby("rating_type"):
    g = g.sort_values("rating_date")[["issue_id","rating_date","n"]].rename(columns={"n":a,"rating_date":a+"_d"})
    p = pd.merge_asof(p, g, left_on="known", right_on=a+"_d", by="issue_id")
p["rating_num"] = p.reindex(columns=["SPR","MR"]).max(axis=1)
p = p.dropna(subset=["rating_num"]); note("rated bond-weeks", len(p))

# ---- bond -> stock link
ln = db.raw_sql(f"SELECT cusip AS cusip_id, permno, link_startdt, link_enddt FROM wrdsapps.bondcrsp_link WHERE cusip IN ({inlist(p.cusip_id.unique())})")
dt(ln, "link_startdt", "link_enddt")
p = p.merge(ln.dropna(subset=["permno"]), on="cusip_id")
p = p[(p.known>=p.link_startdt) & (p.known<=p.link_enddt.fillna(pd.Timestamp("2099-12-31")))]
p["permno"] = p.permno.astype(int)
p = p.drop_duplicates(["bond_sym_id","week"]); note("bond-weeks linked to a stock", len(p))
permnos = inlist(p.permno.unique())

# ---- stock: 3-year volatility to Thursday, Monday-Thursday return, market cap
s = db.raw_sql(f"""SELECT permno, date, ret, abs(prc)*shrout/1000 AS mktcap FROM crsp.dsf
    WHERE permno IN ({permnos}) AND date BETWEEN '2021-01-01' AND '2024-09-30'""")
dt(s, "date"); s["permno"] = s.permno.astype(int); s = s.sort_values(["permno","date"])
s["equity_vol"] = s.groupby("permno").ret.transform(lambda x: x.rolling(756, min_periods=252).std())*np.sqrt(252)
s["week"] = s.date + pd.to_timedelta((4-s.date.dt.weekday) % 7, unit="D")
er = s[s.date < s.week].groupby(["permno","week"]).ret.apply(lambda x: (1+x).prod()-1).rename("equity_ret")
p = p.merge(er.reset_index(), on=["permno","week"])
p = pd.merge_asof(p.sort_values("known"), s.dropna(subset=["equity_vol","mktcap"]).sort_values("date")[["permno","date","equity_vol","mktcap"]],
                  left_on="known", right_on="date", by="permno", tolerance=pd.Timedelta(days=10))
p = p.dropna(subset=["equity_vol"]); note("with equity data", len(p))

# ---- accounting data, usable only from the report date
cc = db.raw_sql(f"""SELECT gvkey, lpermno AS permno, linkdt, linkenddt FROM crsp.ccmxpf_lnkhist
    WHERE lpermno IN ({permnos}) AND linktype IN ('LU','LC') AND linkprim IN ('P','C')""")
dt(cc, "linkdt", "linkenddt"); cc["permno"] = cc.permno.astype(int)
q = db.raw_sql(f"""SELECT gvkey, datadate, rdq, fyearq, fqtr, dlttq, dlcq, xintq, dvy, prstkcy, sstky
    FROM comp.fundq WHERE gvkey IN ({inlist(cc.gvkey.unique())}) AND datadate >= '2021-06-01'
    AND indfmt='INDL' AND datafmt='STD' AND popsrc='D' AND consol='C'""")
dt(q, "datadate", "rdq"); q = q.sort_values(["gvkey","datadate"]).drop_duplicates(["gvkey","fyearq","fqtr"], keep="last")
for c in ["dvy","prstkcy","sstky"]:                      # year-to-date -> quarterly
    d = q.groupby(["gvkey","fyearq"])[c].diff()
    q[c] = np.where(q.fqtr==1, q[c], d)
q["flow"] = q[["xintq","dvy","prstkcy"]].fillna(0).sum(axis=1) - q.sstky.fillna(0)
q["payout_usd"] = q.groupby("gvkey").flow.transform(lambda x: x.rolling(4).sum())
q["debt"] = q[["dlttq","dlcq"]].sum(axis=1, min_count=1)
q["avail"] = q.rdq.fillna(q.datadate + pd.Timedelta(days=90))
sic = db.raw_sql(f"SELECT gvkey, sic FROM comp.company WHERE gvkey IN ({inlist(cc.gvkey.unique())})")
if EXCLUDE_FINANCIALS:
    cc = cc[cc.gvkey.isin(sic.gvkey[~pd.to_numeric(sic.sic, errors="coerce").between(6000,6999)])]
p = p.merge(cc, on="permno")
p = p[(p.known>=p.linkdt) & (p.known<=p.linkenddt.fillna(pd.Timestamp("2099-12-31")))].drop_duplicates(["bond_sym_id","week"])
p = pd.merge_asof(p.sort_values("known"), q.dropna(subset=["debt","payout_usd"]).sort_values("avail")[["gvkey","avail","debt","payout_usd"]],
                  left_on="known", right_on="avail", by="gvkey", tolerance=pd.Timedelta(days=200))
p = p.dropna(subset=["debt"])
p["leverage"] = p.debt/(p.debt+p.mktcap)                 # both in $ millions
p["payout"] = (p.payout_usd/(p.debt+p.mktcap)).clip(0, .15)
note("with accounting data", len(p))

# ---- maturity-matched risk-free rate
ten = [1,2,3,5,7,10,20,30]
if os.path.exists(f"{out}/rates.csv"):
    r = pd.read_csv(f"{out}/rates.csv")
else:
    r = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(f"DGS{t}" for t in ten), na_values=".")
    r.columns = ["date"] + [str(t) for t in ten]
dt(r, "date"); r = r.dropna().sort_values("date")
p = pd.merge_asof(p.drop(columns="date").sort_values("known"), r, left_on="known", right_on="date")
T = (p.maturity - p.week).dt.days/365.25
p["swap_rate"] = [np.interp(t, ten, row)/100 for t,row in zip(T, p[[str(t) for t in ten]].values)]
p = p[T>=1]
cols = "bond_sym_id,week,leverage,equity_vol,payout,swap_rate,coupon,maturity,rating_num,equity_ret".split(",")
p = p.dropna(subset=cols)
p[cols].to_csv(f"{out}/firm_inputs.csv", index=False)
note("final bond-weeks", len(p)); note("final bonds", p.bond_sym_id.nunique()); note("final firms", p.permno.nunique())
pd.DataFrame(log, columns=["step","count"]).to_csv(f"{out}/match_log.csv", index=False)
