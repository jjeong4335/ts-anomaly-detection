# Time-Series Anomaly Detection with Forecast Residuals

Detects abnormal behavior in a sensor time series by learning **normal** patterns with
tree-based forecasters (RandomForest, XGBoost) and flagging points whose forecast
error exceeds multi-level sigma thresholds (caution / warning / danger).

> Background: inspired by anomaly-detection work I observed during my 2026 internship
> at a power-infrastructure monitoring company. This is an independent rebuild on
> **public data**. It contains no company code or data.

![alarms](results/test_alarms.png)

## Data
[Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) –
`realKnownCause/machine_temperature_system_failure.csv` (internal temperature of an
industrial machine, 5-min readings, resampled to hourly) with labeled anomaly windows.

```bash
bash data/download.sh
```

## Pipeline
| Step | What | Where |
|---|---|---|
| Features | hour sin/cos, weekend flag, lags 24/48/168, 24h rolling mean/std | `src/features.py` |
| Split | time-ordered: train (Dec 18 – Jan 19) → calibration (Jan 20–26) → test (Jan 27 – Feb 19). Train and calibration contain no labeled anomalies | `src/train.py` |
| Models | seasonal-naive baseline (value 24h ago), RandomForest, XGBoost. `StandardScaler` fit on train only | `src/train.py` |
| Detection | σ = std of calibration residuals; 4σ/5σ/6σ → caution/warning/danger; RF ∩ XGB ensemble | `src/detect.py` |
| Evaluation | point-level precision/recall/F1 + window-level detection and false-alarm hours | `src/evaluate.py` |
| Monitoring | residual drift check, guarded recalibration, versioned model registry | `src/{drift,monitor,registry}.py` |
| Serving | FastAPI `/predict`, `/versions` (serves latest registry version) + Dockerfile | `app/main.py` |

**Why no lags 1–3?** The ACF shows the series is extremely autocorrelated at short lags
(`notebooks/01_eda.ipynb`). A model given the last hour mostly copies it, so the
anomaly "disappears" into a small residual. Starting at lag 24 forces the model to
predict from normal daily/weekly patterns.

## Results
Forecast error on calibration data (normal period):

| Model | MAE | RMSE |
|---|---|---|
| Baseline (t-24h) | 6.99 | 9.22 |
| RandomForest | 5.49 | 7.76 |
| XGBoost | 5.48 | 7.77 |

Detection on the test period (2 labeled windows):

| Detector | Precision | Recall | F1 | Windows | False-alarm hrs |
|---|---|---|---|---|---|
| Baseline @4σ | 0.35 | 0.21 | 0.26 | 1/2 | 38 |
| RF @4σ | 0.58 | 0.70 | 0.64 | 2/2 | 47 |
| XGB @4σ | 0.63 | 0.71 | 0.66 | 2/2 | 40 |
| XGB @6σ | 0.84 | 0.45 | 0.59 | 2/2 | 8 |
| **RF ∩ XGB @4σ** | 0.63 | 0.68 | 0.65 | 2/2 | 39 |

Full table (3σ–6σ for every model): `results/metrics.json`.

**Takeaways**
- Both ML forecasters clearly beat the naive baseline, which misses one of the two windows.
- Raising the threshold trades recall for precision: 6σ cuts false-alarm hours from 40 to 8 but
  catches fewer anomalous points. That is the reason for using three alarm levels
  instead of one cutoff.
- The RF ∩ XGB ensemble did **not** beat XGB alone here. The two models make very similar errors,
  so requiring agreement adds little.
- Many "false alarms" are the sharp drops right after the first labeled window. NAB's windows are
  narrow, so some of these may be real abnormal behavior outside the label.

## Drift monitoring & recalibration
A fixed σ assumes the residuals on *normal* data stay the same. When they don't (sensor
aging, new operating regime), the threshold becomes too tight (alarm storm) or too loose
(missed faults). `src/monitor.py` replays the test period day by day as if in production:

1. Score the new day with the **latest registry version** (`src/registry.py`).
2. Drop points that are already alarms, then compare the last 7 days of residuals with the
   version's reference residuals (`src/drift.py`): KS test **plus** a practical-effect check
   (mean shift > 1σ or std ratio outside 1/1.5–1.5). KS alone fires on almost everything at this sample size.
3. **Guardrails**
   - Drift must persist for 2 daily checks.
   - If more than 3% of the lookback window is alarms, the shift is probably an incident, not drift.
     The monitor logs `hold: needs review` instead of recalibrating.
4. On confirmed drift: recompute σ from recent normal residuals and register a new version
   (`models/registry/v00N/` with `meta.json`: parent, reason, drift stats, σ).
   The API (`GET /versions`, `POST /predict`) always serves the latest version.

```bash
python -m src.monitor                  # writes results/drift_log.csv
python -m src.monitor --no-recalibrate # fixed-sigma comparison
```

**What happened on the test period** (XGB, `results/drift_log.csv`)

| Setup | Precision | Recall | Windows | False-alarm hrs | Versions |
|---|---|---|---|---|---|
| Fixed σ (no recalibration) | 0.63 | 0.71 | 2/2 | 40 | 1 |
| Naive recalibration (no guardrails) | 0.68 | 0.61 | 2/2 | 27 | 5 |
| **Recalibration + guardrails** | 0.63 | 0.71 | 2/2 | 40 | 2 |

- Without guardrails, the monitor recalibrated on residuals right after an incident.
  σ inflated from 6.5 to 11.2 and recall dropped from 0.71 to 0.61. **Recalibrating on contaminated data
  hides the next fault.** This is the main lesson of this part.
- With guardrails, the monitor held during both incidents and recalibrated once (Feb 16), after the
  alarm rate fell back below 3%.
- The drift after Feb 9 is mostly a **bias** (the forecast sits below the actual level), not more
  noise. Widening σ only treats spread, so the right fix for bias drift is **retraining** on recent
  normal data. That is the next step, not implemented here.

## Limitations
- Only one series with 2 test windows, so the numbers are not statistically strong.
- Residual-based detection works on a single scalar signal. For high-dimensional pattern data
  (e.g., phase-resolved partial-discharge maps), compressing to one value hides the pattern,
  and a feature-based classifier is a better fit.
- Recalibration only updates σ. Bias drift needs retraining (see above).
- Drift thresholds (1σ, 1.5×, 3%, 2 days) were chosen by hand on one series.

## Run
```bash
pip install -r requirements.txt
bash data/download.sh
python -m src.train      # trains, writes results/metrics.json
python -m src.plot       # writes results/test_alarms.png
python -m src.monitor    # drift monitoring + recalibration
pytest -q
uvicorn app.main:app     # API at http://localhost:8000/docs
# or: docker build -t ts-anomaly . && docker run -p 8000:8000 ts-anomaly
```

## Structure
```
data/download.sh   src/{data,features,train,detect,evaluate,plot,drift,monitor,registry}.py
app/main.py        tests/test_core.py        notebooks/01_eda, 02_modeling
results/           Dockerfile                requirements.txt
```
