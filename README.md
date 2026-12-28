# CPU Thermal Forecast — predicting laptop temperature before it happens

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#quick-start-windows)
[![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)](#quick-start-windows)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A laptop's cooling system reacts **8 to 30 seconds late**: the CPU die heats up almost instantly, while heat pipes and fan take time to respond. This project learns, from live system metrics, to **forecast the CPU temperature `Δt` seconds ahead** (default 10 s) so the user can be warned *before* thermal throttling starts.

It covers the full pipeline: sensor collection → feature engineering → model comparison → **continual (online) learning** → a real-time dashboard.

<!-- Replace with your own recording: docs/images/demo.gif -->
![Dashboard demo](docs/images/demo.gif)

## Highlights

- **End-to-end ML system**, not just a notebook: data logger, feature pipeline, three training scripts, live inference engine and a Streamlit cockpit.
- **Two learning strategies compared**: **A** offline (frozen model) and **B** online learning with `partial_fit`, evaluated in a *prequential* (test-then-train) stream where each label only becomes known `Δt` seconds later — exactly like in production.
- **Honest evaluation**: chronological split with a gap of `Δt` seconds (no leakage), a naive "no change" baseline, inference time reported for every model.
- **Proactive alerts**: a 3-level risk classifier (Normal / Moderate / Critical) on the peak temperature expected in the next `Δt` seconds.
- Runs on a regular Windows laptop: `psutil` + [HWiNFO](https://www.hwinfo.com/) shared memory (power, clocks, temperature).

## Architecture

```mermaid
flowchart LR
  S["Sensors<br/>psutil + HWiNFO"] --> C["collector.py<br/>1 Hz CSV logs"]
  C --> F["features.py<br/>rolling windows + shifted target"]
  F --> A["Approach A<br/>train_offline.py · train_risk.py"]
  F --> B["Approach B<br/>train_online.py"]
  A --> M[("models/")]
  B --> M
  M --> E["live_engine.py<br/>same features, live"]
  S --> E
  E --> U["app.py<br/>Streamlit dashboard"]
```

The live engine rebuilds **exactly the same features** as training (`features.build_features`), so there is no train/serve skew.

## Method

| Step | What is done |
|---|---|
| Collection | CPU %, per-core max, RAM %, disk I/O, process count, top-3 processes, battery state, plus HWiNFO power (W), clocks (MHz), fan, and CPU temperature — 1 sample/second |
| Features | Rolling means (5/15/30/60 s), standard deviation, max, first differences of CPU/RAM/temperature, smoothed CPU power, current temperature |
| Target | `T(t+Δt) − T(t)` (the *variation*, which is then added back to get the absolute temperature) and the peak temperature over the next `Δt` seconds for the risk classes |
| Validation | Chronological train/test split with a `Δt`-second gap; metrics: RMSE, MAE, R², and **R² on the variation** (the honest measure of anticipation, since absolute-temperature R² is high even for a model that predicts nothing) |
| Online (B) | `SGDRegressor.partial_fit`; a label `T(t+Δt)` is used only `Δt` seconds after the prediction; compared with a frozen copy, a sliding-window Ridge and the naive baseline |
| Risk classes | Thresholds derived from percentiles 70 / 90 of the training peaks by default (editable with `--thr-moderate` / `--thr-critical`) |

## Results

Initial results on **one ~45-minute session** (≈2,600 samples, 1 Hz) recorded on a Dell Latitude 5400 (Intel Core i5-8350U, Windows), horizon `Δt = 10 s`, last 30 % of the session used as the test set.

**Regression — temperature at t+10 s**

| Model | RMSE (°C) | MAE (°C) | R² on variation | Inference |
|---|---|---|---|---|
| Naive (no change) | 1.98 | 1.33 | 0.00 | – |
| **Ridge** | **1.74** | **1.23** | **0.22** | 2.9 ms |
| Random Forest | 1.78 | 1.23 | 0.19 | 26 ms |
| LightGBM | 1.94 | 1.36 | 0.04 | 2.1 ms |

**Risk classification (3 classes, peak over the next 10 s)**

| Model | Accuracy | Macro F1 | Recall (critical) |
|---|---|---|---|
| Persistence (current class) | 0.754 | 0.556 | 0.38 |
| Logistic Regression | 0.746 | 0.546 | 0.21 |
| **Random Forest** | **0.835** | **0.683** | **0.60** |
| LightGBM | 0.761 | 0.571 | 0.29 |

No truly critical sample was classified as *Normal* by the Random Forest.

**Online learning (prequential stream)**

| Strategy | RMSE (°C) | MAE (°C) | R² on variation |
|---|---|---|---|
| Naive | 2.09 | 1.45 | 0.00 |
| SGD frozen after warm-up | 2.48 | 1.79 | −0.42 |
| **SGD online (`partial_fit`)** | **1.89** | **1.36** | **0.18** |
| Ridge, sliding window | 2.06 | 1.52 | 0.03 |

When the thermal behaviour of the machine changed late in the session, the frozen model degraded while the online model adapted (see `docs/images/online_adaptation.png`). Update cost: ~0.9 ms per 10 s step.

<p align="center">
  <img src="docs/images/pred_vs_real.png" width="48%" alt="Predicted vs real temperature"/>
  <img src="docs/images/online_adaptation.png" width="48%" alt="Online adaptation"/>
</p>

> **Read these numbers carefully.** One device, one session, a laptop that already runs hot: gains over the naive baseline are real but modest, and should be confirmed with more sessions and other machines. Contributions of data are welcome.

## Quick start (Windows)

1. **Python 3.10+**, then `python -m pip install -r requirements.txt`.
2. **HWiNFO** (free): run *HWiNFO64* as administrator, choose **Sensors-only → Run**, then in *Settings* enable **Shared Memory Support** (the free edition limits it to 12 h per run). Keep the sensors window open.
3. Check the temperature is readable: `python hwinfo_reader.py`.
4. **Collect data** (use the laptop normally with varied activity): `python collector.py --minutes 45`. This writes `data/log_*.csv` and `data/hw_*.csv`.
5. **Build the dataset and train**:
   ```bash
   python features.py
   python train_offline.py --horizon 10     # approach A (regression)
   python train_risk.py --horizon 10        # approach A (risk classes)
   python train_online.py --horizon 10      # approach B (online learning)
   ```
6. **Launch the dashboard**: `python -m streamlit run app.py`
   Choose *Direct (sensors)* for live forecasts or *Replay* to replay a recording.

### Try it without the hardware
```bash
# copy the anonymised recording into data/, then train and replay
copy sample_data\*  data\          # (cp sample_data/* data/ on Linux/macOS)
python features.py && python train_offline.py && python train_risk.py && python train_online.py
python -m streamlit run app.py     # source: "Replay"
```
To create your own anonymised sample from your latest session: `python tools/make_sample.py`.

> ⚠️ `stress_generator.py` produces artificial load to enrich the dataset. It has a temperature safety cutoff (`--max-temp`, default 80 °C) but **do not use it on a machine with cooling problems**.

## Repository layout

```
├── collector.py          # 1 Hz logger (psutil + HWiNFO) → data/
├── hwinfo_reader.py      # HWiNFO shared-memory reader
├── features.py           # features + shifted targets
├── train_offline.py      # approach A: regression, model comparison
├── train_risk.py         # approach A: Normal / Moderate / Critical classifier
├── train_online.py       # approach B: online learning, prequential evaluation
├── live_engine.py        # real-time inference + continual learning
├── app.py                # Streamlit dashboard
├── stress_generator.py   # optional synthetic load (with safety cutoff)
├── tools/make_sample.py  # anonymised sample dataset
└── docs/images/          # figures used in this README
```

## Limitations and next steps

- Single machine and short recording; behaviour depends on hardware, dust, thermal paste and power plan.
- Near the CPU's thermal limit the temperature oscillates under firmware-controlled throttling, which is hard to predict; more diverse sessions should help.
- Planned: multi-horizon evaluation (5/10/15 s), per-event metrics around load changes, other platforms (Linux `lm-sensors`), persisting the online model between runs.

## Academic context

Built as the final mini-project of the *Machine Learning* module, Université Djillali Liabès (Sidi Bel Abbès, Algeria). The project brief asks for at least two distinct ML methods, a quantitative comparison, and a deployed real-time interface.

## Author

**Rania Mezouar** — Computer science student (entrepreneurship track).  
LinkedIn: https://www.linkedin.com/in/mezouar-rania-manel-535ab03a7

## License

[MIT](LICENSE)
