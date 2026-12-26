"""
Helpers for the CIE 317 HAR project. MotionSense and your converted recordings are RAW signals:
12 columns at 50 Hz, no ready-made features. Windows and features are yours to design.

    recs = load_recordings("MotionSense", "ms")      # or load_recordings("converted", "local")
    W, y, groups, meta = make_windows(recs)          # W: (n, 128, 12); groups = participant IDs
    X = FEATURE_SETS["baseline_v1"](W)               # simple baseline, 52 features

Run a saved model from a fresh terminal:
    python har.py artifacts/phase1_model.joblib converted results/predictions.csv [--proba]
"""
import hashlib
import inspect
import os
import pickle
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

# Activity labels and display names.
ACTIVITIES = {"wlk": "walking", "jog": "jogging", "ups": "walking upstairs",
              "dws": "walking downstairs", "sit": "sitting", "std": "standing"}
SEATED_START = {"sit"}          # activities that start seated (the converter skips its standing check)

FS, WIN, STEP = 50, 128, 64     # 50 Hz, 2.56 s windows, 50% overlap
COLUMNS = ["attitude.roll", "attitude.pitch", "attitude.yaw", "gravity.x", "gravity.y", "gravity.z",
           "rotationRate.x", "rotationRate.y", "rotationRate.z",
           "userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]


def load_recordings(root, source):
    """Read every <label>_<session>/sub_<participant>.csv under root. source tags the participant IDs ('ms', 'local')."""
    recs = []
    for f in sorted(Path(root).rglob("sub_*.csv")):
        label, _, session = f.parent.name.partition("_")
        if label not in ACTIVITIES or "__MACOSX" in f.parts:
            continue
        df = pd.read_csv(f, index_col=0)
        if not set(COLUMNS) <= set(df.columns):
            raise ValueError(f"{f}: not in MotionSense format. Convert phone recordings with convert_sensorlogger.py")
        person = f.stem[4:]
        recs.append({"activity": label, "participant": f"{source}:{person}",
                     "recording_id": f"{source}:{label}_{person}_{session}",
                     "data": df[COLUMNS].to_numpy(np.float32)})
    if not recs:
        raise FileNotFoundError(f"no <label>_<session>/sub_<participant>.csv files under {root}")
    return recs


def make_windows(recs, win=WIN, step=STEP):
    """Cut each recording into windows (never across two recordings). Returns W, y, groups, meta."""
    Ws, rows = [], []
    for r in recs:
        starts = np.arange(0, len(r["data"]) - win + 1, step)
        if len(starts):
            Ws.append(r["data"][starts[:, None] + np.arange(win)])
            rows += [{"recording_id": r["recording_id"], "participant": r["participant"],
                      "activity": r["activity"], "start_s": s / FS} for s in starts]
    meta = pd.DataFrame(rows)
    return np.concatenate(Ws), meta.activity.to_numpy(), meta.participant.to_numpy(), meta


def extract_features(W):
    """Baseline: mean, std, min and max of 11 signals plus the size of user acceleration and rotation (52 features).
    Yaw is left out: it is the compass heading, not the movement. A starting point only; design better ones."""
    W = np.asarray(W, dtype=np.float32)
    keep = [i for i in range(12) if i != 2]
    C = np.concatenate([W[:, :, keep],
                        np.linalg.norm(W[:, :, 9:12], axis=2, keepdims=True),
                        np.linalg.norm(W[:, :, 6:9], axis=2, keepdims=True)], axis=2)
    return np.concatenate([C.mean(1), C.std(1), C.min(1), C.max(1)], axis=1)


def my_features_v1(W):
    """Baseline (52) + 33 movement features built around gravity, rhythm and frequency = 85 features.
    Everything is inside this one function, so the saved-model fingerprint covers all of it. Do not edit after saving."""
    W = np.asarray(W, dtype=np.float32)
    n, T = W.shape[:2]
    eps = 1e-6
    base = extract_features(W)

    g, rot, acc = W[:, :, 3:6], W[:, :, 6:9], W[:, :, 9:12]
    up = g / (np.linalg.norm(g, axis=2, keepdims=True) + eps)
    vert = (acc * up).sum(2)                                        # acceleration along gravity (real up/down)
    horiz = np.linalg.norm(acc - vert[:, :, None] * up, axis=2)     # what is left: forward/sideways
    turn = np.linalg.norm(rot, axis=2)                              # leg swing speed

    feats = []
    # 1) Shape of each movement signal: spread, percentiles, asymmetry, jerk (9 x 2 + 1 = 19)
    for s in (vert, horiz):
        c = s - s.mean(1, keepdims=True)
        sd = s.std(1)
        p10, p25, p75, p90 = np.percentile(s, [10, 25, 75, 90], axis=1)
        jerk = np.diff(s, axis=1)
        feats += [sd, p10, p25, p75, p90, (c ** 3).mean(1) / (sd ** 3 + 1e-4),
                  (c ** 4).mean(1) / (sd ** 4 + 1e-4), jerk.std(1), np.abs(jerk).max(1)]
    feats.append(vert.std(1) / (horiz.std(1) + 0.01))               # more vertical or more forward?

    # 2) Frequency content of the vertical and leg-swing signals (5 x 2 = 10)
    freqs = np.fft.rfftfreq(T, 1 / FS)
    for s in (vert, turn):
        c = (s - s.mean(1, keepdims=True)) * np.hanning(T)
        P = np.abs(np.fft.rfft(c, axis=1)) ** 2
        tot = P[:, 1:].sum(1) + 1e-3
        feats += [freqs[1 + P[:, 1:].argmax(1)]]                    # strongest rhythm (Hz)
        feats += [P[:, (freqs >= lo) & (freqs < hi)].sum(1) / tot for lo, hi in ((0.3, 1.5), (1.5, 3), (3, 6), (6, 15))]

    # 3) Rhythm: how strongly the vertical signal repeats, and after how long (2)
    c = vert - vert.mean(1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(c, 2 * T, axis=1)) ** 2, axis=1)[:, :T]
    ac = ac / (ac[:, :1] + 1e-3)
    lag = ac[:, 15:65]                                              # 0.3 s to 1.3 s
    feats += [lag.max(1), (15 + lag.argmax(1)) / FS]

    # 4) Thigh angle: total swing range of the tilt in the window (2)
    feats += [np.ptp(up[:, :, 1], axis=1), np.ptp(up[:, :, 2], axis=1)]
    return np.nan_to_num(np.concatenate([base, np.stack(feats, 1).astype(np.float32)], axis=1))


# Feature functions by versioned name. Saved models store this name and a fingerprint of the function's code,
# so a model cannot silently receive different features. Never edit a function after saving a model with it:
# add your new version under a new name (e.g. "my_features_v2"). Keep your functions in this file.
FEATURE_SETS = {"baseline_v1": extract_features, "my_features_v1": my_features_v1}


def feature_fingerprint(name):
    fn = FEATURE_SETS[name]
    try:
        code = inspect.getsource(fn)
    except (OSError, TypeError):
        code = fn.__code__.co_code.hex()
    return hashlib.sha1(code.encode()).hexdigest()[:10]


def save_model(path, pipeline, feature_set, notes=""):
    """Save a fitted pipeline with its feature-set name and fingerprint. An existing file is never overwritten."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists. Saved models are never overwritten: use a new file name.")
    bundle = {"pipeline": pipeline, "feature_set": feature_set, "feature_fingerprint": feature_fingerprint(feature_set),
              "classes": [str(c) for c in pipeline.classes_],
              "notes": notes, "model_id": f"{path.stem}-{hashlib.sha1(pickle.dumps(pipeline)).hexdigest()[:8]}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return bundle


def load_model(path):
    return joblib.load(path)


def predict(model, W, proba=False):
    """Features + prediction for windows W. proba=True gives class probabilities (columns = model['classes'])."""
    name = model["feature_set"]
    if name not in FEATURE_SETS or feature_fingerprint(name) != model["feature_fingerprint"]:
        raise RuntimeError(f"feature set '{name}' is missing or has changed since this model was saved. "
                           "Restore the original function in har.py; put new features under a new name.")
    X = FEATURE_SETS[name](W)
    return model["pipeline"].predict_proba(X) if proba else model["pipeline"].predict(X)


def export_predictions(path, meta, pred, model, proba=None):
    """The prediction file used for scoring: one row per window, plus p_<label> columns if proba is given."""
    out = pd.DataFrame({"sample_id": range(len(meta)), "recording_id": meta.recording_id, "participant": meta.participant,
                        "window_start_s": meta.start_s, "predicted": pred, "true_label": meta.activity,
                        "model_id": model["model_id"]})
    for k, c in enumerate(model["classes"] if proba is not None else []):
        out[f"p_{c}"] = np.round(proba[:, k], 4)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def measure(path, W, repeats=200, warmup=20):
    """Model measurements: saved file size and median time to classify one window (features + prediction, one CPU thread)."""
    model = load_model(path)
    times = []
    with threadpool_limits(limits=1):
        for k in range(warmup + repeats):
            t0 = time.perf_counter()
            predict(model, W[k % len(W)][None])
            times.append(time.perf_counter() - t0)
    return {"model_id": model["model_id"], "size_KB": round(os.path.getsize(path) / 1024, 1),
            "ms_per_window": round(float(np.median(times[warmup:])) * 1000, 3),
            "machine": f"{platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}"}


def movement_v2(W):
    """baseline_v1 (52 features) + 48 features: acceleration along/across gravity, magnitudes,
    percentiles, jerk, dominant frequency and the share of energy in four frequency bands."""
    W = np.asarray(W, dtype=np.float32)
    g, a = W[:, :, 3:6], W[:, :, 9:12]
    vert = (a * g).sum(2)                                              # acceleration along gravity
    horiz = np.sqrt(np.maximum((a ** 2).sum(2) - vert ** 2, 0))        # acceleration across gravity
    sig = np.stack([vert, horiz, np.linalg.norm(a, axis=2), np.linalg.norm(W[:, :, 6:9], axis=2)], axis=2)
    freqs = np.fft.rfftfreq(sig.shape[1], d=1 / 50)
    spec = np.abs(np.fft.rfft(sig - sig.mean(1, keepdims=True), axis=1)) ** 2
    total = spec[:, 1:].sum(1) + 1e-9
    feats = [sig.mean(1), sig.std(1), sig.min(1), sig.max(1),
             np.percentile(sig, 25, axis=1), np.percentile(sig, 75, axis=1),
             np.abs(np.diff(sig, axis=1)).mean(1),
             freqs[spec[:, 1:].argmax(1) + 1]]
    for lo, hi in [(0.4, 1.5), (1.5, 2.5), (2.5, 4), (4, 10)]:
        feats.append(spec[:, (freqs >= lo) & (freqs < hi)].sum(1) / total)
    return np.concatenate([extract_features(W)] + feats, axis=1).astype(np.float32)

FEATURE_SETS["movement_v2"] = movement_v2


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Predict converted recordings with a saved model.")
    ap.add_argument("model"); ap.add_argument("data_dir"); ap.add_argument("out_csv")
    ap.add_argument("--proba", action="store_true", help="add one probability column per class")
    a = ap.parse_args()
    model = load_model(a.model)
    W, y, groups, meta = make_windows(load_recordings(a.data_dir, "local"))
    export_predictions(a.out_csv, meta, predict(model, W), model, predict(model, W, proba=True) if a.proba else None)
    print(f"{len(W)} windows -> {a.out_csv} (model {model['model_id']})")
