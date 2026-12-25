"""Step 2: weekly panel, Black-Cox spreads, ML and LLM-agent arms, evaluation.
Usage: python rq5_experiment.py out_dir firm_inputs.csv [--agent N]
firm_inputs.csv (point-in-time, one row per bond per week, Friday date):
 bond_sym_id,week,leverage,equity_vol,payout,swap_rate,coupon,maturity,rating_num,equity_ret
 rates/vols/payout as decimals; coupon in % of par; rating_num 1=AAA ... 11+=high yield.
 Include non-callable, fixed-coupon, semiannual, $1,000-par senior unsecured bonds only."""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as GBM
D, R, BURN = 0.8944, 0.378, 13   # Feldhutter-Schaefer (2018) d and recovery; burn-in weeks

def asset_vol(L, se):
    m = np.select([L<=.25, L<=.35, L<=.45, L<=.55, L<=.75],[1,1.05,1.10,1.20,1.40], 1.80)
    return (1-L)*se*m

def bc_spread(L, sig, delta, r, T):
    a, m, s = np.log(D*L), r-delta-sig**2/2, sig*np.sqrt(T)
    pd_q = norm.cdf(-(-a+m*T)/s) + np.exp(2*a*m/sig**2)*norm.cdf((a+m*T)/s)
    pd_q = np.where(D*L >= 1, 1.0, np.clip(pd_q, 0, 1))
    return -np.log(1-(1-R)*pd_q)/T

def accrued(week, maturity, coupon):
    """30/360, semiannual: days since last coupon date."""
    days = (360*(maturity.dt.year-week.dt.year) + 30*(maturity.dt.month-week.dt.month)
            + (np.minimum(maturity.dt.day,30)-np.minimum(week.dt.day,30)))
    return coupon/360*((180 - days % 180) % 180)

def build(out, firm_file):
    day = pd.read_csv(f"{out}/daily.csv", parse_dates=["d"])
    day["week"] = day.d + pd.to_timedelta((4-day.d.dt.weekday) % 7, unit="D")
    day["rt_cost"] = (day.cust_buy-day.cust_sell)/((day.cust_buy+day.cust_sell)/2)
    day = day.sort_values(["bond_sym_id","d"])
    day["amihud"] = day.groupby("bond_sym_id").price.pct_change().abs()/(day.volume/1e6)
    wk = day[day.d < day.week].groupby(["bond_sym_id","week"])   # Monday-Thursday only
    liq = wk.agg(ticker=("ticker","first"), rt_cost=("rt_cost","median"), amihud=("amihud","median"),
                 days=("d","nunique"), n_trades=("n_trades","sum"), volume=("volume","sum")).reset_index()
    # Signals use Monday-Thursday; returns run Friday to Friday (one-day skip).
    sig = day[day.d < day.week].groupby(["bond_sym_id","week"])[["price","yld"]].last().add_suffix("_sig")
    fri = day[day.d == day.week].groupby(["bond_sym_id","week"])["price"].last().rename("price_fri")
    p = liq.merge(sig.reset_index()).merge(fri.reset_index(), how="left")
    f = pd.read_csv(firm_file, parse_dates=["week","maturity"])
    p = p.merge(f, on=["bond_sym_id","week"])
    p["T"] = (p.maturity-p.week).dt.days/365.25
    p = p[p["T"] >= 1].copy()
    p["asset_vol"] = asset_vol(p.leverage, p.equity_vol)
    p["model_spread"] = bc_spread(p.leverage, p.asset_vol, p.payout, p.swap_rate, p["T"])
    p["obs_spread"] = p.yld_sig/100 - p.swap_rate
    p["gap"] = p.obs_spread - p.model_spread
    p = p.sort_values(["bond_sym_id","week"])
    p["dirty"] = p.price_fri + accrued(p.week, p.maturity, p.coupon)
    g = p.groupby("bond_sym_id")
    nxt_week, nxt = g.week.shift(-1), g.dirty.shift(-1)
    ai0, ai1 = accrued(p.week,p.maturity,p.coupon), accrued(nxt_week.fillna(p.week),p.maturity,p.coupon)
    cpn = np.where(ai1 < ai0, p.coupon/2, 0)
    p["ret_next"] = np.where((nxt_week-p.week).dt.days == 7, (nxt+cpn)/p.dirty-1, np.nan)
    rng = np.random.default_rng(0)          # placebo: shuffle within week x IG/HY
    p["hy"] = (p.rating_num >= 11).astype(int)
    p["placebo"] = p.groupby(["week","hy"]).model_spread.transform(lambda s: rng.permutation(s.values))
    p["placebo_gap"] = p.obs_spread - p.placebo
    p["illiq"] = (p.groupby("week").rt_cost.rank(pct=True) > .5).astype(int)
    p.loc[p.rt_cost.isna(), "illiq"] = 1
    p.to_csv(f"{out}/weekly_panel.csv", index=False)
    return p

BASE = ["leverage","equity_vol","asset_vol","payout","swap_rate","coupon","T","rating_num",
        "equity_ret","rt_cost","amihud","days","n_trades","volume"]
TASKS = {"price": ("obs_spread", {"A":BASE, "B":BASE+["model_spread"], "P":BASE+["placebo"]}),
         "return": ("ret_next", {"A":BASE+["obs_spread"], "B":BASE+["obs_spread","model_spread","gap"],
                                 "P":BASE+["obs_spread","placebo","placebo_gap"]})}

def run_gbm(p):
    weeks, preds = sorted(p.week.unique()), []
    for task,(y,arms) in TASKS.items():
        for i,w in enumerate(weeks[BURN:], BURN):
            tr = p[p.week <= weeks[i-2]].dropna(subset=[y])   # embargo: target must be realised
            te = p[p.week == w].dropna(subset=[y])
            if len(tr) < 200 or te.empty: continue
            for arm,cols in arms.items():
                m = GBM(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=50, random_state=0)
                out = te[["bond_sym_id","ticker","week","hy","illiq","rt_cost"]].copy()
                out["y"], out["yhat"] = te[y], m.fit(tr[cols],tr[y]).predict(te[cols])
                out["bench"] = tr[y].mean()
                preds.append(out.assign(task=task, arm=arm, learner="gbm"))
    return preds

NAMES = {"placebo":"model_spread","placebo_gap":"gap"}   # agent must not know which arm it is
RET_GOAL = "the bond's total return over the next week (decimal)"

def run_agent(p, n):
    """Masked prompts: no issuer, ticker or calendar date. Set AGENT_MODEL to a model
    whose training data ends before 2024 (or swap this call for an open-weight model)."""
    import anthropic
    client, model = anthropic.Anthropic(), os.environ["AGENT_MODEL"]
    weeks, preds = sorted(p.week.unique()), []
    pool = p[p.week >= weeks[BURN]].dropna(subset=["ret_next","obs_spread"])
    cells = pool.groupby(["hy","illiq"])
    s = pd.concat([g.sample(min(len(g), n//4), random_state=0) for _,g in cells])
    for task,(y,arms) in TASKS.items():
        for arm,cols in arms.items():
            for _,row in s.iterrows():
                x = {NAMES.get(c,c): round(float(row[c]),6) for c in cols if pd.notna(row[c])}
                goal = ("the bond's credit spread over swaps (decimal)" if task=="price"
                        else RET_GOAL)
                msg = (f"You price US corporate bonds. Using only these inputs, forecast {goal}. "
                       f'Reply with JSON only: {{"forecast": number}}\n{json.dumps(x)}')
                r = client.messages.create(model=model, max_tokens=100, messages=[{"role":"user","content":msg}])
                text = "".join(b.text for b in r.content if b.type=="text")
                try: yhat = float(json.loads(text[text.find("{"):text.rfind("}")+1])["forecast"])
                except Exception: yhat = np.nan
                preds.append(pd.DataFrame([dict(bond_sym_id=row.bond_sym_id, ticker=row.ticker, week=row.week,
                    hy=row.hy, illiq=row.illiq, rt_cost=row.rt_cost, y=row[y], yhat=yhat,
                    bench=p[p.week <= weeks[weeks.index(row.week)-2]][y].mean(),
                    task=task, arm=arm, learner="agent")]))
    return preds

def twoway_t(x, g1, g2):
    """t-stat of a mean with two-way (firm, week) clustered errors."""
    e = x - x.mean()
    def V(g): return (e.groupby(g).sum()**2).sum()/len(x)**2
    v = V(g1)+V(g2)-V([g1,g2])
    return x.mean()/np.sqrt(v) if v > 0 else np.nan

def evaluate(a, out):
    rows = []
    for (learner,task),z in a.groupby(["learner","task"]):
        z = z.dropna(subset=["yhat"])
        w = z.pivot_table(index=["bond_sym_id","ticker","week","hy","illiq"], columns="arm", values=["yhat","y","bench"]).dropna()
        idx = w.index.to_frame(index=False)
        for cell in ["all",(0,0),(0,1),(1,0),(1,1)]:
            m = np.ones(len(w),bool) if cell=="all" else ((idx.hy==cell[0])&(idx.illiq==cell[1])).values
            if m.sum() < 30: continue
            v, ix = w[m], idx[m].reset_index(drop=True)
            y, bench = v["y"]["A"].values, v["bench"]["A"].values
            for arm in "ABP":
                yh = v["yhat"][arm].values
                r = dict(learner=learner, task=task, cell=str(cell), arm=arm, n=int(m.sum()),
                         mae=np.abs(y-yh).mean(), r2_oos=1-((y-yh)**2).sum()/((y-bench)**2).sum(),
                         rank_ic=np.nanmean([spearmanr(y[ix.week==t], yh[ix.week==t])[0]
                                  for t in ix.week.unique() if (ix.week==t).sum() > 4] or [np.nan]))
                if arm != "A":     # positive = lower squared error than arm A
                    gain = pd.Series((y-v["yhat"]["A"].values)**2 - (y-yh)**2)
                    r["gain_vs_A_t"] = twoway_t(gain, ix.ticker, ix.week)
                rows.append(r)
    res = pd.DataFrame(rows); res.to_csv(f"{out}/results_accuracy.csv", index=False)
    ls = []                        # weekly tercile long-short, full round-trip cost per leg
    for (learner,arm),z in a[a.task=="return"].dropna(subset=["yhat"]).groupby(["learner","arm"]):
        for t,g in z.groupby("week"):
            if len(g) < 30: continue
            q = g.yhat.rank(pct=True, method="first"); hi, lo = g[q>2/3], g[q<=1/3]
            gross = hi.y.mean()-lo.y.mean()
            cost = sum(s.rt_cost.fillna(z.rt_cost.quantile(.9)).clip(lower=0).mean() for s in (hi,lo))
            ls.append(dict(learner=learner, arm=arm, week=t, gross=gross, net=gross-cost))
    if ls:
        pd.DataFrame(ls).groupby(["learner","arm"])[["gross","net"]].agg(["mean","std","count"]).to_csv(f"{out}/results_portfolio.csv")
    print(res.round(5).to_string(index=False))

if __name__ == "__main__":
    out, firm = sys.argv[1], sys.argv[2]
    panel = build(out, firm)
    preds = run_gbm(panel)
    if "--agent" in sys.argv:
        preds += run_agent(panel, int(sys.argv[sys.argv.index("--agent")+1]))
    a = pd.concat(preds); a.to_csv(f"{out}/predictions.csv", index=False)
    evaluate(a, out)
