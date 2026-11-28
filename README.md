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

## Limitations
- Only one series with 2 test windows, so the numbers are not statistically strong.
- Residual-based detection works on a single scalar signal. For high-dimensional pattern data
  (e.g., phase-resolved partial-discharge maps), compressing to one value hides the pattern,
  and a feature-based classifier is a better fit.
- σ assumes residuals on normal data are roughly stable. Drift would require periodic recalibration.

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
