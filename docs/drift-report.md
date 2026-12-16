Project 1 — Drift Report
Status: COMPLETE, Dec 15, 2026. All numbers come from verified local runs: model metrics Nov 8 / Nov 12, 2026; PSI Dec 15, 2026 (notebooks/psi.ipynb); serving latency Dec 15, 2026 (scripts/load_test.py). The raw CSV is local-only (.gitignore data/*), so the PSI and load-test runs were executed in this repo, not off-machine.
1. Headline finding
The frozen temporal split (first 80% train / last 20% test, v1: 32,950 train / 8,238 test) contains strong temporal drift, not a modeling bug:
Base rate: train positive rate 6.4% vs test 30.8% — the test period converts at nearly 5× the training rate.
Calibration: model mean predicted probability on test 25.7% vs actual 30.8% — ranking survives drift, the level does not; the model under-predicts by ~5 points.
This is exactly the failure mode Week 4 monitoring and the retraining trigger (§5) are designed to catch in production.
2. Model performance under drift (frozen v1 test, verified Nov 8 / Nov 12)
Model
AUC
Log-loss
Brier
Mean predicted
Logistic regression Pipeline (model_v1)
0.748
0.570
0.191
25.7%
Dumb bar at test rate (30.8%)
—
0.618
0.213
30.8%
Gradient boosting (HistGB, lr 0.1)
0.634
0.826
0.253
10.4%
Gradient boosting, no macro features
0.659
0.756
0.241
13.1%
Reading: model_v1 beats both test-rate dumb bars despite the drift. Gradient boosting failed the pre-registered Week 2 bar (AUC ≥ 0.768 AND log-loss < 0.570) — diagnosed as drift, not a bug: trees cannot extrapolate outside training support (see §4), and removing macro features only partially recovered performance, leaving a residual regime / base-rate shift.
3. PSI table (Dec 15, 2026, notebooks/psi.ipynb)
PSI = Σ (actual% − expected%) × ln(actual% / expected%), train = expected, test = actual, 10 quantile bins from train for numeric features; category shares for categorical. Thresholds: <0.10 stable, 0.10–0.25 moderate shift, ≥0.25 major shift (retraining trigger, decided Nov 8). Split rebuilt by row order (first 32,950 rows = train, last 8,238 = test), matching frozen v1. Result: 9 of 19 features ≥ 0.25 — the retraining trigger fires on this split.
Feature
PSI
Band
euribor3m
7.900
major
emp.var.rate
6.966
major
nr.employed
5.533
major
cons.conf.idx
5.134
major
cons.price.idx
3.696
major
poutcome
0.902
major
month
0.721
major
contact
0.517
major
default
0.250
major (0.250031 — just over the trigger line)
job
0.228
moderate
age
0.223
moderate
marital
0.082
stable
education
0.035
stable
campaign
0.027
stable
housing
0.008
stable
day_of_week
0.004
stable
loan
0.000
stable
previous
0.000
see note
pdays
0.000
see note
Method note on previous / pdays: both columns are dominated by one value (previous = 0 for most rows; pdays = 999 for most rows), so their train quantile breaks collapse to a single bin after de-duplication and PSI is 0 by construction. For these two features PSI is uninformative — 0 here is a binning artifact, not evidence of stability. All five macro features (euribor3m, emp.var.rate, nr.employed, cons.conf.idx, cons.price.idx) land in the major band, as §4's range evidence predicted.
4. Feature-range drift (verified Nov 12, 2026)
euribor3m: test 0.634–1.299 vs train 1.299–5.045 — entire test range below train.
nr.employed: test 4963.6–5099.1 vs train 5099.1–5228.1 — entire test range below train.
emp.var.rate: mostly below train range. cons.conf.idx: above train range.
Interpretation: the test window is a different macro regime; any model that memorized train-range macro levels (trees) breaks, while the linear model degrades gracefully in ranking but not calibration.
5. Retraining trigger (decided Nov 8, unchanged)
Retrain discussion is triggered by EITHER:
PSI ≥ 0.25 on any monitored feature, OR
>5-point sustained shift in mean predicted probability.
Plus a monthly scheduled retrain as a production backstop. On this frozen split, both triggers would already have fired (base-rate shift ~24 points; predicted-probability gap ~5 points) — the report's worked example.
6. Subgroup caveat — AUC by age band (frozen v1 test, Nov 12)
Age band   AUC     Note
<30       0.755

30–3      0.754

40–49     0.780

50–59     0.720

60+       0.609     n=846, positive rate 45.9% — ranking materially weaker; production caveat, not a gate
No fairness exclusions for model_v1 (anonymized data, decided Nov 8); age/marital/job carry a production caveat in a real deployment.
7. Week 4 closeout status (all done)
PSI table (§3): Dec 15, 2026, notebooks/psi.ipynb — 9 of 19 features ≥ 0.25.
Model artifact models/model_v1.joblib: saved and verified Dec 13, 2026.
Serving: FastAPI + Docker verified Dec 13, 2026 (local and container return the same probability, 0.060968902504556936, for the first frozen-test row); CI green on GitHub Dec 14, 2026.
Load test: Dec 15, 2026, scripts/load_test.py — 5 warm-up + 100 timed POSTs against the local Docker container: p50 6.8 ms / p95 9.5 ms (targets p50 < 50 ms, p95 < 200 ms).