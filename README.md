# Mispricing measures and corporate bond return forecasts (TRACE only)

## Run
    pip install -r requirements.txt
    python clean_trace.py yourfile.csv out     # Table 1: out/filter_log.csv, out/daily.csv
    python rq5_trace_only.py out               # Tables 2-3: out/results_accuracy.csv, results_portfolio.csv
    python rank_test.py out                    # weekly rank-correlation test

Input: Enhanced TRACE CSV (post-2012 layout). The data are not included.

## Reference output (2024-01-01 to 2024-09-30)
- 33,703,841 raw records; 16,384,753 after cleaning; 52,555 bond symbols
- 344,328 bond-weeks; 209,998 with next-week return; 15,750 bonds
- Rank correlation: A -0.005, B 0.035, P -0.018; B-A t=0.82, B-P t=1.38
- Net weekly long-short: A -0.446%, B -0.422%, P -0.460%

## Files
- clean_trace.py: cancel/correction/reversal matching, filters, daily panel
- rq5_trace_only.py: weekly variables, arms A/B/P, gradient boosting, evaluation
- rq5_experiment.py: shared model and evaluation functions (imported; keep beside the above)
- rank_test.py: exploratory test added after seeing results
- optional/build_firm_inputs.py: **WRDS merge for a Black-Cox extension. Never run on real data, you need WRDS account to extract data.**
  To use it, run from the top folder: python optional/build_firm_inputs.py out
  then: python rq5_experiment.py out out/firm_inputs.csv

## Not run
AI-agent arms (`--agent N`, needs ANTHROPIC_API_KEY and AGENT_MODEL with training data
ending before 2024). Tested only with a stand-in model.
