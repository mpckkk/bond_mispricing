"""RQ5 with TRACE data only: do mispricing and illiquidity measures improve return forecasts?
Run clean_trace.py first. Keep rq5_experiment.py in the same folder.
Usage: python rq5_trace_only.py out [--agent 400]"""
import sys, numpy as np, pandas as pd
import rq5_experiment as E

out = sys.argv[1]
day = pd.read_csv(f"{out}/daily.csv", parse_dates=["d"], dtype={"bond_sym_id":str,"cusip_id":str,"ticker":str})
day = day[day.price.between(20,200) & day.yld.between(0,30)].sort_values(["bond_sym_id","d"])
day["week"] = day.d + pd.to_timedelta((4-day.d.dt.weekday) % 7, unit="D")
day["rt_cost"] = (day.cust_buy-day.cust_sell)/((day.cust_buy+day.cust_sell)/2)
day["amihud"] = day.groupby("bond_sym_id").price.pct_change().abs()/(day.volume/1e6)
# Inputs: Monday-Thursday only. Target: Friday to next Friday.
p = day[day.d < day.week].groupby(["bond_sym_id","week"]).agg(ticker=("ticker","first"), price=("price","last"),
      yld=("yld","last"), price_sd=("price","std"), rt_cost=("rt_cost","median"), amihud=("amihud","median"),
      days=("d","nunique"), n_trades=("n_trades","sum"), volume=("volume","sum")).reset_index()
fri = day[day.d == day.week][["bond_sym_id","week","price"]].rename(columns={"price":"price_fri"})
p = p[p.days >= 2].merge(fri, on=["bond_sym_id","week"], how="left").sort_values(["bond_sym_id","week"])
p["ticker"] = p.ticker.fillna(p.bond_sym_id)

def lag(col, weeks):
    """Value exactly `weeks` calendar weeks earlier (missing if the bond was not observed)."""
    old = p[["bond_sym_id","week",col]].assign(week=p.week + pd.Timedelta(weeks=weeks))
    return p[["bond_sym_id","week"]].merge(old, how="left", on=["bond_sym_id","week"])[col].values
p["ret_1w"] = p.price/lag("price",1) - 1
p["ret_4w"] = p.price/lag("price",4) - 1
nxt = lag("price_fri",-1)
p["ret_next"] = nxt/p.price_fri - 1
p["ret_next"] -= p.groupby("week").ret_next.transform("mean")     # removes market-wide moves

# Mispricing: (1) yield minus the issuer's other bonds, (2) price against its own past four weeks
g = p.groupby(["ticker","week"]).yld
n = g.transform("count")
p["issuer_gap"] = p.yld - (g.transform("sum")-p.yld)/(n-1).where(n > 1)
past = np.column_stack([lag("price",k) for k in range(1,5)])
p["price_dev"] = p.price/pd.DataFrame(past).median(axis=1).values - 1

rng = np.random.default_rng(0)
p["hy"] = (p.groupby("week").yld.rank(pct=True) > 2/3).astype(int)    # high yield = risk proxy, not a rating
for src,dst in (("issuer_gap","placebo"),("price_dev","placebo_gap")):
    p[dst] = p.groupby(["week","hy"])[src].transform(lambda s: rng.permutation(s.values))
p["illiq"] = (p.groupby("week").rt_cost.rank(pct=True) > .5).astype(int)
p.loc[p.rt_cost.isna(),"illiq"] = 1
p["obs_spread"] = p.yld
p.to_csv(f"{out}/weekly_panel_trace.csv", index=False)
print(f"bond-weeks {len(p):,} | with target {p.ret_next.notna().sum():,} | bonds {p.bond_sym_id.nunique():,}")

BASE = ["price","yld","price_sd","rt_cost","amihud","days","n_trades","volume","ret_1w","ret_4w"]
E.TASKS = {"return": ("ret_next", {"A":BASE, "B":BASE+["issuer_gap","price_dev"], "P":BASE+["placebo","placebo_gap"]})}
E.NAMES = {"placebo":"issuer_gap","placebo_gap":"price_dev"}
E.RET_GOAL = "the bond's price return over the next week minus the average bond's (decimal)"
preds = E.run_gbm(p)
if "--agent" in sys.argv:
    preds += E.run_agent(p, int(sys.argv[sys.argv.index("--agent")+1]))
a = pd.concat(preds); a.to_csv(f"{out}/predictions.csv", index=False)
E.evaluate(a, out)
