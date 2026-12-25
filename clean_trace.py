"""Step 1: clean Enhanced TRACE (post-2012 layout) into a daily bond panel.
Usage: python clean_trace.py trace.csv out_dir"""
import os, sys, duckdb
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
con = duckdb.connect()
con.execute(f"""CREATE TABLE raw AS SELECT * FROM read_csv('{src}', header=true, all_varchar=true)""")
def n(t): return con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
log = [("raw records", n("raw"))]
KEY = ["bond_sym_id","trd_exctn_dt","trd_exctn_tm","rptd_pr","entrd_vol_qt","rpt_side_cd","cntra_mp_id"]
on = " AND ".join(f"t.{k} IS NOT DISTINCT FROM c.{k}" for k in KEY)
# Cancels (X) and cancelled corrections (C) share the original's reference number.
# Reversals (Y) point to it through orig_msg_seq_nb.
con.execute(f"""CREATE TABLE live AS SELECT t.* FROM raw t WHERE t.trc_st IN ('T','R')
 AND NOT EXISTS (SELECT 1 FROM raw c WHERE c.trc_st IN ('X','C') AND c.msg_seq_nb=t.msg_seq_nb AND {on})
 AND NOT EXISTS (SELECT 1 FROM raw c WHERE c.trc_st='Y' AND c.orig_msg_seq_nb=t.msg_seq_nb AND {on})""")
log.append(("after cancel/correction/reversal", n("live")))
con.execute("""CREATE TABLE trades AS SELECT bond_sym_id, cusip_id, company_symbol,
   strptime(trd_exctn_dt,'%m/%d/%Y')::DATE AS d, trd_exctn_tm AS tm,
   TRY_CAST(rptd_pr AS DOUBLE) AS price, TRY_CAST(entrd_vol_qt AS DOUBLE) AS vol,
   TRY_CAST(yld_pt AS DOUBLE)*CASE WHEN yld_sign_cd='-' THEN -1 ELSE 1 END AS yld,
   rpt_side_cd AS side, cntra_mp_id AS contra
 FROM live WHERE NOT (cntra_mp_id='D' AND rpt_side_cd='B')
   AND sub_prdct='CORP' AND coalesce(wis_fl,'N')<>'Y' AND coalesce(spcl_trd_fl,'')<>'Y'
   AND coalesce(trdg_mkt_cd,'S1')='S1' """)
log.append(("after inter-dealer and trade-type filters", n("trades")))
con.execute("DELETE FROM trades WHERE price IS NULL OR vol IS NULL OR price<1 OR price>500 OR vol<10000")
log.append(("after price range and size >= $10,000", n("trades")))
# Price-reversal outlier screen: >20% away from the bond's surrounding-trade median.
con.execute("""CREATE TABLE ok AS SELECT * EXCLUDE med FROM (SELECT *, median(price) OVER (
   PARTITION BY bond_sym_id ORDER BY d, tm ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING) med FROM trades)
 WHERE abs(price/med-1)<=0.20""")
log.append(("after outlier screen", n("ok")))
con.execute(f"""COPY (SELECT bond_sym_id, any_value(cusip_id) cusip_id, any_value(company_symbol) ticker, d,
   sum(price*vol)/sum(vol) AS price, sum(yld*vol)/sum(vol) FILTER (WHERE yld IS NOT NULL) AS yld,
   count(*) AS n_trades, sum(vol) AS volume,
   sum(price*vol) FILTER (WHERE contra<>'D' AND side='S')/sum(vol) FILTER (WHERE contra<>'D' AND side='S') AS cust_buy,
   sum(price*vol) FILTER (WHERE contra<>'D' AND side='B')/sum(vol) FILTER (WHERE contra<>'D' AND side='B') AS cust_sell
 FROM ok GROUP BY bond_sym_id, d ORDER BY bond_sym_id, d) TO '{out}/daily.csv' (HEADER)""")
# side is the reporting dealer's side: dealer sell = customer buy.
with open(f"{out}/filter_log.csv","w") as f:
    f.write("step,records\n" + "".join(f"{a},{b}\n" for a,b in log))
for a,b in log: print(f"{a}: {b:,}")
print(con.execute("SELECT min(d), max(d), count(DISTINCT bond_sym_id) FROM ok").fetchone())
