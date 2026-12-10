import sys
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis, skew

FS = 2048
ORDERS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10]


def spectrum(x):
    w = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
    return np.fft.rfftfreq(len(x), 1 / FS), mag


def band_peak(freqs, mag, f, tol=0.02, minhw=0.0):
    """Max amplitude within +-tol*f (rpm is only +-0.5% accurate)."""
    hw = max(tol * f, minhw)
    m = (freqs >= f - hw) & (freqs <= f + hw)
    return mag[m].max() if m.any() else 0.0


def row_features(x, r):
    x = np.asarray(x, float).ravel()
    x = x - x.mean()
    df = FS / len(x)
    f1 = r.rpm / 60.0
    rms = x.std() + 1e-12
    freqs, mag = spectrum(x)
    floor = np.median(mag) + 1e-12
    F = {}

    # ---- 1. time-domain shape (looseness, bearing) ----
    F["rms"] = rms
    F["crest"] = np.abs(x).max() / rms
    F["kurt"] = kurtosis(x)
    F["skew"] = skew(x)
    F["p2p"] = np.ptp(x) / rms
    F["clip"] = np.mean(x > 0.98 * x.max()) + np.mean(x < 0.98 * x.min())

    # ---- 2. order amplitudes (imbalance, misalignment, looseness) ----
    a = {}
    for k in ORDERS:
        a[k] = band_peak(freqs, mag, k * f1, 0.02, 1.5 * df)
        F[f"o{k}"] = a[k] / rms
        F[f"o{k}_snr"] = a[k] / floor
    harm = [a[k] for k in range(2, 11) if k in a]
    half = a[0.5] + a[1.5] + a[2.5]
    F["r2_1"] = a[2] / (a[1] + 1e-12)
    F["r3_1"] = a[3] / (a[1] + 1e-12)
    F["harm_1"] = sum(harm) / (a[1] + 1e-12)
    F["half_1"] = half / (a[1] + 1e-12)
    F["thd"] = np.sqrt(sum(h * h for h in harm)) / (a[1] + 1e-12)
    F["n_harm"] = sum(1 for k in range(2, 11) if a[k] / floor > 5)
    F["frac_1x"] = a[1] ** 2 / ((mag ** 2).sum() + 1e-12)

    # ---- 3. spectral shape (healthy vs faulty) ----
    p = mag ** 2
    p = p / (p.sum() + 1e-12)
    F["entropy"] = -(p * np.log(p + 1e-12)).sum()
    F["flatness"] = np.exp(np.mean(np.log(mag + 1e-12))) / (mag.mean() + 1e-12)
    F["centroid"] = (freqs * p).sum()
    F["hf_ratio"] = p[(freqs >= 500) & (freqs <= 900)].sum()
    edges = [0, 20, 50, 100, 200, 400, 500, 900, 1025]
    for lo, hi in zip(edges[:-1], edges[1:]):
        F[f"band_{lo}_{hi}"] = p[(freqs >= lo) & (freqs < hi)].sum()

    # ---- 4. envelope spectrum at known bearing frequencies ----
    sos = butter(4, [500, 900], "bandpass", fs=FS, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x)))
    env = env - env.mean()
    ef, em = spectrum(env)
    m = (ef > 5) & (ef < 400)
    efloor = np.median(em[m]) + 1e-12
    F["env_kurt"] = kurtosis(env)
    F["env_rms_ratio"] = env.std() / rms
    F["env_1x"] = band_peak(ef, em, f1, 0.02, 1.5 * df) / efloor

    bpfo, bpfi = r.bpfo_order * f1, r.bpfi_order * f1
    bsf2, ftf = 2 * r.bsf_order * f1, r.ftf_order * f1
    for name, f in [("bpfo", bpfo), ("bpfi", bpfi), ("bsf", bsf2)]:
        for h in (1, 2):
            F[f"env_{name}_h{h}"] = band_peak(ef, em, h * f, 0.02, 1.5 * df) / efloor
    # sidebands: inner race modulated at 1X, ball fault modulated at cage rate
    F["env_bpfi_sb"] = max(band_peak(ef, em, bpfi - f1, 0.02, 1.5 * df),
                           band_peak(ef, em, bpfi + f1, 0.02, 1.5 * df)) / efloor
    F["env_bsf_sb"] = max(band_peak(ef, em, bsf2 - ftf, 0.02, 1.5 * df),
                          band_peak(ef, em, bsf2 + ftf, 0.02, 1.5 * df)) / efloor
    F["env_fault_max"] = max(F["env_bpfo_h1"], F["env_bpfi_h1"], F["env_bsf_h1"])
    # generic "is the knock rate a non-integer multiple of 1X?"
    pk = ef[m][em[m].argmax()]
    F["env_pk_snr"] = em[m].max() / efloor
    F["env_pk_order"] = pk / f1
    F["env_pk_nonint"] = abs(pk / f1 - round(pk / f1))

    # ---- 5. metadata ----
    F["rpm"] = r.rpm
    F["load_pct"] = r.load_pct
    F["power_kw"] = r.power_kw
    F["age_years"] = r.age_years
    F["temperature_c"] = r.temperature_c
    F["motor_base"] = int(r.sensor_mount == "motor_base")
    return F


def build(csv, npy, bearings):
    df = pd.read_csv(csv).merge(pd.read_csv(bearings), on="bearing_model", how="left")
    X = np.load(npy, mmap_mode="r")
    assert len(X) == len(df), "npy rows must match csv rows"
    feats = pd.DataFrame([row_features(X[i], r) for i, r in enumerate(df.itertuples())])
    feats["machine_type"] = df["machine_type"].values
    feats["sensor_mount"] = df["sensor_mount"].values
    # normalise vibration features within (machine_type, sensor_mount):
    # each type has its own normal level and tones, motor_base is noisier.
    num = [c for c in feats.columns if c not in ("machine_type", "sensor_mount", "motor_base")
           and not c.startswith("env_bpf") and not c.startswith("env_bsf")]
    g = feats.groupby(["machine_type", "sensor_mount"])[num]
    z = (feats[num] - g.transform("mean")) / (g.transform("std") + 1e-9)
    feats = pd.concat([feats.drop(columns=["sensor_mount"]), z.add_suffix("_z")], axis=1)
    feats = pd.get_dummies(feats, columns=["machine_type"], dtype=int)
    return feats, df


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import classification_report, f1_score
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.utils.class_weight import compute_sample_weight

    csv, npy, bearings = sys.argv[1:4]
    X, df = build(csv, npy, bearings)
    X.to_csv("features.csv", index=False)
    y = df["label"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    clf = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=0,
)
    # manual grouped CV (lets us pass class-balancing weights)
    print("Performing manual grouped CV...")
    pred_enc = np.zeros(len(X), dtype=int)
    for tr, va in GroupKFold(5).split(X, y_enc, groups=df["id"]):
        w = compute_sample_weight("balanced", y_enc[tr])
        clf.fit(X.iloc[tr], y_enc[tr], sample_weight=w)
        pred_enc[va] = clf.predict(X.iloc[va])
    # pred = le.inverse_transform(pred_enc)   # back to text labels
    # group by machine id so the same machine never sits in train and validation
    pred = cross_val_predict(clf, X, y_enc, cv=GroupKFold(5), groups=df["id"])
    import json, datetime, os
    from sklearn.metrics import confusion_matrix
    from sklearn.inspection import permutation_importance

    pred = le.inverse_transform(pred_enc)
    print(y.iloc[:3].tolist(), pred[:3])
    report = classification_report(y, pred)
    macro = f1_score(y, pred, average="macro")
    labels = sorted(y.unique())
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels),
                      index=[f"true_{l}" for l in labels],
                      columns=[f"pred_{l}" for l in labels])
    print(report)
    print("macro-F1:", macro)
    print(cm)

    # feature importance (fit on all data, permutation on a sample)
    clf.fit(X, y_enc)
    idx = np.random.default_rng(0).choice(len(X), min(len(X), 1000), replace=False)
    imp = permutation_importance(clf, X.iloc[idx], y_enc[idx], n_repeats=3,
                                 random_state=0, scoring="f1_macro")
    imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)

    os.makedirs("results", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open("results/metrics_report.md", "w") as f:
        f.write(f"# Training metrics ({stamp})\n\n")
        f.write(f"- Rows: {len(X)}, features: {X.shape[1]}\n")
        f.write(f"- Model: {type(clf).__name__}\n")
        f.write("- CV: GroupKFold(5) grouped by machine id\n")
        f.write(f"- **Macro-F1: {macro:.4f}**\n\n")
        f.write("## Classification report\n\n```\n" + report + "```\n\n")
        f.write("## Confusion matrix\n\n```\n" + cm.to_string() + "\n```\n\n")
        f.write("## Top 20 features (permutation importance)\n\n")
        f.write("```\n" + imp.head(20).to_string() + "\n```\n")
    with open("results/metrics.json", "w") as f:
        json.dump({"macro_f1": macro, "n_rows": len(X), "n_features": X.shape[1]}, f, indent=2)
    print("Saved results/metrics_report.md and results/metrics.json")
