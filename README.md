# Factory Machines Fault Classification from Vibration

Multi-class classifier that diagnoses machine faults (healthy, imbalance, misalignment, bearing fault, looseness) from 2,048 Hz accelerometer vibration, using FFT and bearing-envelope features with gradient boosting.

Classify the health of industrial machines from accelerometer vibration (sampled at 2,048 Hz) into five classes:

| Label | Physical cause | Vibration signature |
|---|---|---|
| `healthy` | Nothing wrong | Small 1X, normal machine tones, noise |
| `imbalance` | Rotor weight off-centre | Strong, clean sine at 1X (shaft speed) |
| `misalignment` | Motor and driven machine not lined up | Strong 2X, often 3X, raised 1X |
| `bearing_fault` | Crack or pit in a ball bearing | Knocks (500-900 Hz ringing) repeating at the bearing fault frequency |
| `looseness` | Loose bolts, cracked base, worn fit | Harmonics 2X-10X, half-orders, clipped waveform |

## Approach

Raw waveforms are turned into physically meaningful features, then classified with gradient boosting.

1. **Running speed.** `rpm / 60` gives 1X in Hz, so all frequencies are expressed as multiples ("orders") of shaft speed.
2. **Feature extraction** (about 70 raw features per machine, roughly 137 columns after normalization):
   - **Time-domain shape:** RMS, crest factor, kurtosis, skewness, peak-to-peak, clipped fraction.
   - **Order amplitudes:** FFT peaks at 0.5X, 1X, 1.5X ... 10X, divided by RMS and by the noise floor.
   - **Ratios:** 2X/1X, 3X/1X, harmonic sum/1X, half-orders/1X, THD, harmonic count, 1X energy fraction.
   - **Spectral shape:** entropy, flatness, centroid, 500-900 Hz energy ratio, band energies.
   - **Bearing envelope analysis:** band-pass 500-900 Hz, Hilbert envelope, FFT. Amplitudes at BPFO, BPFI and 2xBSF (and 2nd harmonics), sidebands (BPFI +/- 1X, 2xBSF +/- FTF), envelope kurtosis, strongest envelope peak and its distance from an integer order.
   - **Metadata:** rpm, load, power, age, temperature, sensor mount, machine type.
3. **Per-group normalization.** Vibration features are z-scored within each `machine_type` and `sensor_mount` pair, so each machine type's normal level and tones are not mistaken for faults.
4. **Model.** Gradient boosting (HistGradientBoosting by default; LightGBM and XGBoost also work), with balanced class weights.
5. **Validation.** `GroupKFold(5)` grouped by machine `id`, so the same machine never appears in both training and validation. Metric: macro-F1.

## Data

Not included in this repository. Expected inputs:

| File | Contents |
|---|---|
| `train.csv` | One row per machine: `id`, `machine_type`, `rpm`, `load_pct`, `power_kw`, `bearing_model`, `sensor_mount`, `age_years`, `temperature_c`, `label` |
| `train.npy` | Array of shape `(n_rows, n_samples)`. Row `i` is the vibration signal for row `i` of the CSV |
| `bearings.csv` | Per `bearing_model`: `bpfo_order`, `bpfi_order`, `bsf_order`, `ftf_order` |

Bearing fault frequencies in Hz: BPFO = `bpfo_order * rpm/60`, BPFI = `bpfi_order * rpm/60`, ball fault = `2 * bsf_order * rpm/60`, cage = `ftf_order * rpm/60`.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows (PowerShell)
# source venv/bin/activate     # macOS / Linux
pip install numpy pandas scipy scikit-learn
pip install lightgbm xgboost   # optional
```

## Usage

```bash
python vibration_features.py train.csv train.npy bearings.csv
```

This will:

- print the classification report, confusion matrix and macro-F1,
- save the feature table to `features.csv`,
- write `results/metrics_report.md` and `results/metrics.json`.

## Results

| Model | CV macro-F1 |
|---|---|
| HistGradientBoosting | 0.84 |
| LightGBM | 0.9664 |
| XGBoost | 0.9666 |

Full report, confusion matrix and top features: [`results/metrics_report.md`](results/metrics_report.md).

## Repository layout

```
.
├── train.py   # feature extraction + training + report
├── results/
│   ├── metrics_report.md   # latest run
│   └── metrics.json
├── .gitignore
└── README.md
```

## Notes

- Data files (`*.npy`, `*.csv`) are git-ignored.
- Each run overwrites `results/`. Commit after each run to keep a history of scores.
- If using XGBoost, labels must be integer-encoded (`LabelEncoder`) and converted back before computing the report.

## Possible improvements

- Inspect the confusion matrix, especially misalignment vs looseness and healthy vs mild imbalance.
- Drop features with near-zero importance.
- Tune boosting hyperparameters and try an ensemble.
- Try a 1D CNN on raw signals or spectrograms as a comparison.