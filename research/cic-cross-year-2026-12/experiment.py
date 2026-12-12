"""Reproducible offline binary NIDS benchmark.

Synthetic demo data exercise the implementation; they are not evidence of IDS
effectiveness. Capture files, rather than individual rows, define holdout groups.
"""

import argparse
import hashlib
import json
import pickle
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


# Common semantics shared by the original CICFlowMeter 2017 and 2018 exports.
ALIASES = {
    "duration": ["Flow Duration"],
    "fwd_packets": ["Total Fwd Packets", "Tot Fwd Pkts"],
    "bwd_packets": ["Total Backward Packets", "Tot Bwd Pkts"],
    "fwd_bytes": ["Total Length of Fwd Packets", "TotLen Fwd Pkts"],
    "bwd_bytes": ["Total Length of Bwd Packets", "TotLen Bwd Pkts"],
    "fwd_len_mean": ["Fwd Packet Length Mean", "Fwd Pkt Len Mean"],
    "bwd_len_mean": ["Bwd Packet Length Mean", "Bwd Pkt Len Mean"],
    "flow_iat_mean": ["Flow IAT Mean"],
    "flow_iat_std": ["Flow IAT Std"],
    "fwd_iat_mean": ["Fwd IAT Mean"],
    "bwd_iat_mean": ["Bwd IAT Mean"],
    "packet_len_mean": ["Packet Length Mean", "Pkt Len Mean"],
}
FEATURES = list(ALIASES)
MODEL_NAMES = ("LR", "RF", "HGB")


def norm(value):
    """Normalize whitespace, punctuation and CIC2017 dash-encoding artifacts."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def resolve(cols, require_label=True, features=None):
    """Map canonical or CIC headers; unlabeled inference can request a subset.

    Ambiguous aliases fail instead of silently selecting a potentially different
    measurement. An optional label appears only when the input contains one.
    """
    lookup = {}
    for column in cols:
        lookup.setdefault(norm(column), []).append(column)
    requested = FEATURES if features is None else list(features)
    unknown = set(requested) - set(FEATURES)
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")
    mapping = {}
    missing = []
    for feature in requested:
        names = {norm(feature), *(norm(alias) for alias in ALIASES[feature])}
        matches = [column for name in names for column in lookup.get(name, [])]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous columns for {feature}: {matches}")
        if not matches:
            missing.append(feature)
        else:
            mapping[feature] = matches[0]
    labels = lookup.get("label", [])
    if len(labels) > 1:
        raise ValueError("Ambiguous label columns")
    if labels:
        mapping["label"] = labels[0]
    elif require_label:
        missing.append("label")
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return mapping


# Explicit whitelist: an unknown label is never silently treated as an attack.
ATTACKS = {norm(label) for label in [
    "FTP-Patator", "SSH-Patator", "DoS slowloris", "DoS Slowhttptest",
    "DoS Hulk", "DoS GoldenEye", "Heartbleed", "Web Attack Brute Force",
    "Web Attack XSS", "Web Attack Sql Injection", "Infiltration",
    "Infilteration", "Bot", "PortScan", "DDoS", "FTP-BruteForce",
    "SSH-Bruteforce", "DoS attacks-GoldenEye", "DoS attacks-Slowloris",
    "DoS attacks-SlowHTTPTest", "DoS attacks-Hulk", "Brute Force -Web",
    "Brute Force -XSS", "SQL Injection", "DDOS attack-HOIC",
    "DDOS attack-LOIC-UDP", "DDoS attacks-LOIC-HTTP",
]}


def load(folder, cap, seed):
    """Read bounded uniform samples per file and preserve capture boundaries."""
    if cap < 1:
        raise ValueError("cap must be positive")
    folder = Path(folder)
    frames, audit = [], []
    for index, path in enumerate(sorted(folder.rglob("*.csv"))):
        columns = pd.read_csv(path, nrows=0, encoding="latin1").columns
        mapping = resolve(columns)
        rename = {value: key for key, value in mapping.items()}
        pieces = []
        raw = valid = repeated_headers = all_missing = missing_cells = 0
        label_counts = {}
        rng = np.random.default_rng(seed + index)
        chunks = pd.read_csv(
            path, usecols=list(rename), chunksize=100_000,
            encoding="latin1", low_memory=False,
        )
        with chunks:
            for chunk in chunks:
                raw += len(chunk)
                chunk = chunk.rename(columns=rename)
                labels = chunk.label.map(norm)
                known = labels.isin(ATTACKS | {"benign", "label"})
                if not known.all():
                    raise ValueError(
                        f"{path}: unknown labels: {chunk.loc[~known, 'label'].unique()[:10]}"
                    )
                repeated_headers += int((labels == "label").sum())
                chunk = chunk.loc[labels != "label"].copy()
                for label, count in labels.loc[chunk.index].value_counts().items():
                    label_counts[label] = label_counts.get(label, 0) + int(count)
                chunk["label"] = (labels.loc[chunk.index] != "benign").astype(int)
                chunk[FEATURES] = chunk[FEATURES].apply(
                    pd.to_numeric, errors="coerce"
                ).replace([np.inf, -np.inf], np.nan)
                missing_cells += int(chunk[FEATURES].isna().sum().sum())
                invalid = chunk[FEATURES].isna().all(axis=1)
                all_missing += int(invalid.sum())
                chunk = chunk.loc[~invalid].copy()
                valid += len(chunk)
                chunk["_key"] = rng.random(len(chunk))
                if len(chunk):
                    pieces.append(chunk)
                # Globally smallest random keys give a bounded uniform file sample.
                if sum(map(len, pieces)) > 2 * cap:
                    pieces = [pd.concat(pieces, ignore_index=True).nsmallest(cap, "_key")]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if pieces:
            part = pd.concat(pieces, ignore_index=True).nsmallest(cap, "_key")
            part = part.drop(columns="_key")
            part["group"] = str(path.relative_to(folder))
            frames.append(part)
            sampled = len(part)
        else:
            sampled = 0
        audit.append({
            "file": str(path.relative_to(folder)), "sha256": digest.hexdigest(),
            "raw": raw, "valid": valid, "sampled": sampled,
            "repeated_headers_removed": repeated_headers,
            "all_missing_rows_removed": all_missing,
            "missing_or_nonfinite_cells": missing_cells,
            "label_counts_before_sampling": label_counts,
        })
    if not frames:
        raise ValueError(f"No valid CSV rows in {folder}")
    return pd.concat(frames, ignore_index=True), audit


def clean(df):
    """Remove ambiguous feature vectors and duplicate vectors before splitting."""
    df = df.copy()
    # Hash equal measurements identically even when CSV inference chose int vs float.
    df[FEATURES] = df[FEATURES].astype(float)
    df["hash"] = pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()
    conflicts = df.groupby("hash").label.transform("nunique") > 1
    without_conflicts = df.loc[~conflicts]
    result = without_conflicts.drop_duplicates("hash").reset_index(drop=True)
    result.attrs["cleaning_audit"] = {
        "input_rows": len(df), "conflicting_label_rows_removed": int(conflicts.sum()),
        "duplicate_rows_removed": len(without_conflicts) - len(result),
        "output_rows": len(result),
        "benign_rows": int((result.label == 0).sum()),
        "attack_rows": int((result.label == 1).sum()),
    }
    return result


def demo(seed, shift, rows_per_group=2000):
    """Make two deliberately shifted synthetic domains for implementation checks."""
    if rows_per_group < 1:
        raise ValueError("rows_per_group must be positive")
    rng = np.random.default_rng(seed)
    parts = []
    for group in range(6):
        labels = rng.binomial(1, .25, rows_per_group)
        values = rng.normal(size=(len(labels), len(FEATURES)))
        values[:, :4] += labels[:, None] * (1.8 if shift == 0 else .8)
        values[:, 4:8] += shift * .7
        values[:, 8:] += group * .08
        frame = pd.DataFrame(np.exp(values), columns=FEATURES)
        frame["label"] = labels
        frame["group"] = f"synthetic_{group}"
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def split(data, seed):
    """Hold out entire captures; require both classes in every partition."""
    if data.group.nunique() < 3:
        raise ValueError("Need at least three disjoint capture-file groups.")
    candidates = GroupShuffleSplit(n_splits=100, test_size=.4, random_state=seed)
    for train_index, rest_index in candidates.split(data, groups=data.group):
        train, rest = data.iloc[train_index], data.iloc[rest_index]
        if train.label.nunique() != 2 or rest.group.nunique() < 2:
            continue
        holdouts = GroupShuffleSplit(n_splits=30, test_size=.5, random_state=seed + 1)
        for validation_index, test_index in holdouts.split(rest, groups=rest.group):
            validation, test = rest.iloc[validation_index], rest.iloc[test_index]
            if validation.label.nunique() == test.label.nunique() == 2:
                return train, validation, test
    raise ValueError(
        "Cannot form capture-file holdouts with both classes in train, validation "
        "and test. Supply at least three suitable original capture files."
    )


def threshold(y, probabilities, alpha=.01):
    """Maximize source-validation recall under the requested false-positive rate."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if len(np.unique(y)) != 2:
        raise ValueError("Threshold selection needs both benign and attack labels")
    fpr, tpr, thresholds = roc_curve(y, probabilities, drop_intermediate=False)
    permitted = np.flatnonzero(fpr <= alpha)
    index = permitted[np.argmax(tpr[permitted])]
    # A finite value above one predicts no attacks and remains valid strict JSON.
    return float(thresholds[index]) if tpr[index] > 0 else float(np.nextafter(1., 2.))


def model(name, seed):
    if name == "LR":
        estimator = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    elif name == "RF":
        estimator = RandomForestClassifier(
            n_estimators=80, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", random_state=seed, n_jobs=1,
        )
    elif name == "HGB":
        estimator = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()), ("model", estimator),
    ])


def metrics(y, probabilities, decision_threshold):
    y = np.asarray(y)
    probabilities = np.asarray(probabilities)
    if not len(y) or len(y) != len(probabilities):
        raise ValueError("Labels and probabilities must have equal nonzero lengths")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Metrics require binary labels 0 and 1")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite and between zero and one")
    prediction = probabilities >= decision_threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y)) == 2
    return {
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "fpr": float(fp / (fp + tn)) if fp + tn else float("nan"),
        "ap": average_precision_score(y, probabilities) if np.any(y == 1) else float("nan"),
        "roc_auc": roc_auc_score(y, probabilities) if both_classes else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def latency(fitted_model, values):
    """Measure pipeline inference only, excluding capture, features and I/O."""
    one, batch = values[:1], values[:min(512, len(values))]
    fitted_model.predict_proba(batch)
    singles, batches = [], []
    for _ in range(100):
        start = time.perf_counter_ns()
        fitted_model.predict_proba(one)
        singles.append((time.perf_counter_ns() - start) / 1e6)
    for _ in range(20):
        start = time.perf_counter_ns()
        fitted_model.predict_proba(batch)
        batches.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "single_p50_ms": float(np.median(singles)),
        "single_p95_ms": float(np.percentile(singles, 95)),
        "batch_flows_per_s": float(len(batch) * 1000 / np.median(batches)),
    }


def run(a, b, seed, out, models=MODEL_NAMES, feature_counts=(6, 12),
        skip_latency=False, data_mode="synthetic_demo", prediction_limit=2000,
        predictions_path=None):
    """Train both directions and return metrics and capture-split provenance.

    When predictions_path is supplied, append bounded per-evaluation previews.
    Metrics always use the entire holdout, never the prediction preview sample.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not models or any(name not in MODEL_NAMES for name in models):
        raise ValueError(f"models must be drawn from {MODEL_NAMES}")
    if not feature_counts or any(k not in (6, 12) for k in feature_counts):
        raise ValueError("feature_counts must contain 6 and/or 12")
    if prediction_limit < 0:
        raise ValueError("prediction_limit cannot be negative")
    rows, splits = [], []
    for source, target, source_name, target_name in [(a, b, "2017", "2018"), (b, a, "2018", "2017")]:
        train, validation, internal_test = split(source, seed)
        external_test = target.loc[~target.hash.isin(source.hash)].copy()
        if external_test.label.nunique() != 2:
            raise ValueError("External test needs both classes after overlap removal.")

        def info(frame):
            return {"rows": len(frame), "attacks": int(frame.label.sum()),
                    "groups": sorted(frame.group.unique().tolist())}

        splits.append({
            "source": source_name, "seed": seed, "train": info(train),
            "validation": info(validation), "internal_test": info(internal_test),
            "external_test": info(external_test),
            "cross_overlap_removed": len(target) - len(external_test),
        })
        values, labels = train[FEATURES].to_numpy(), train.label.to_numpy()
        if np.isnan(values).all(axis=0).any():
            raise ValueError("All-missing feature in source training set")
        imputer = SimpleImputer(strategy="median").fit(values)
        scores = mutual_info_classif(imputer.transform(values), labels, random_state=seed)
        rank = np.argsort(-scores, kind="stable")
        for feature_count in feature_counts:
            columns = [FEATURES[index] for index in rank[:feature_count]] if feature_count == 6 else FEATURES.copy()
            for name in models:
                print(f"Training source={source_name} seed={seed} model={name} features={feature_count}", flush=True)
                fitted = model(name, seed)
                start = time.perf_counter()
                fitted.fit(train[columns].to_numpy(), labels)
                fit_seconds = time.perf_counter() - start
                validation_probabilities = fitted.predict_proba(validation[columns].to_numpy())[:, 1]
                tau = threshold(validation.label, validation_probabilities)
                artifact = {
                    "model": fitted, "features": columns, "threshold": tau,
                    "data_mode": data_mode, "source": source_name, "model_name": name,
                    "seed": seed, "k": feature_count, "sklearn_version": sklearn.__version__,
                    "artifact_version": 2,
                }
                blob = pickle.dumps(artifact, protocol=5)
                validation_fpr = metrics(validation.label, validation_probabilities, tau)["fpr"]
                for scenario, frame in [("internal", internal_test), ("external", external_test)]:
                    x = frame[columns].to_numpy()
                    probabilities = fitted.predict_proba(x)[:, 1]
                    timing = ({"single_p50_ms": np.nan, "single_p95_ms": np.nan,
                               "batch_flows_per_s": np.nan} if skip_latency else latency(fitted, x))
                    preview_indices = np.sort(np.random.default_rng(seed).choice(
                        len(frame), min(prediction_limit, len(frame)), replace=False,
                    ))
                    for operating_point, cutoff in [("fixed", .5), ("source_fpr_1pct", tau)]:
                        identity = {
                            "seed": seed, "source": source_name,
                            "target": source_name if scenario == "internal" else target_name,
                            "scenario": scenario, "model": name, "k": feature_count,
                            "operating_point": operating_point,
                        }
                        rows.append({
                            **identity, "features": ";".join(columns), "threshold": cutoff,
                            "validation_fpr": validation_fpr, "n": len(frame),
                            "attack_prevalence": float(frame.label.mean()), "fit_s": fit_seconds,
                            "serialized_kib": len(blob) / 1024,
                            "prediction_preview_rows": len(preview_indices) if predictions_path else 0,
                            **timing, **metrics(frame.label, probabilities, cutoff),
                        })
                        if predictions_path is not None and len(preview_indices):
                            preview = frame.iloc[preview_indices]
                            preview_probabilities = probabilities[preview_indices]
                            prediction_frame = pd.DataFrame({
                                "data_mode": data_mode, **identity,
                                "flow_id": [f"{identity['target']}-{int(value):016x}" for value in preview.hash],
                                "actual": preview.label.to_numpy(),
                                "prediction": (preview_probabilities >= cutoff).astype(int),
                                "probability": preview_probabilities, "threshold": cutoff,
                            })
                            prediction_file = Path(predictions_path)
                            prediction_frame.to_csv(
                                prediction_file, mode="a", header=not prediction_file.exists(),
                                index=False, float_format="%.17g",
                            )
                (out / f"model_{source_name}_{seed}_{name}_{feature_count}.pkl").write_bytes(blob)
    return rows, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use explicitly synthetic data")
    parser.add_argument("--data2017", help="Directory of original CIC-IDS2017 capture CSVs")
    parser.add_argument("--data2018", help="Directory of original CSE-CIC-IDS2018 capture CSVs")
    parser.add_argument("--cap", type=int, default=30000, help="Maximum uniformly sampled rows per capture file")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--feature-counts", type=int, nargs="+", choices=[6, 12], default=[6, 12])
    parser.add_argument("--demo-rows-per-group", type=int, default=2000)
    parser.add_argument("--skip-latency", action="store_true", help="Leave timing metrics blank for quick checks")
    parser.add_argument("--prediction-limit", type=int, default=2000,
                        help="Preview rows per evaluation; 0 disables predictions.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    if not args.demo and not (args.data2017 and args.data2018):
        parser.error("Provide both dataset directories, or --demo.")
    if args.demo and (args.data2017 or args.data2018):
        parser.error("Use either --demo or real dataset paths, not both.")
    if args.cap < 1 or args.demo_rows_per_group < 1 or args.prediction_limit < 0:
        parser.error("--cap and --demo-rows-per-group must be positive; --prediction-limit must be nonnegative")
    if any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
        parser.error("Seeds must be in the range 0 to 2**32 - 1")
    args.models = list(dict.fromkeys(args.models))
    args.feature_counts = list(dict.fromkeys(args.feature_counts))
    args.seeds = list(dict.fromkeys(args.seeds))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_mode = "synthetic_demo" if args.demo else "benchmark_csv"
    (out / "metadata.json").write_text(
        json.dumps({"status": "running", "data_mode": data_mode}, indent=2), encoding="utf-8"
    )
    print(f"Loading data; mode={data_mode}", flush=True)
    if args.demo:
        a, b = demo(101, 0, args.demo_rows_per_group), demo(202, 1, args.demo_rows_per_group)
        audits = {}
    else:
        a, audit_a = load(args.data2017, args.cap, 101)
        b, audit_b = load(args.data2018, args.cap, 202)
        audits = {"2017": audit_a, "2018": audit_b}
    before = [len(a), len(b)]
    a, b = clean(a), clean(b)
    cleaning = {"2017": a.attrs["cleaning_audit"], "2018": b.attrs["cleaning_audit"]}
    rows, splits = [], []
    prediction_path = out / "predictions.csv"
    # The selected output directory represents one run, including its preview.
    prediction_path.unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            result, split_info = run(
                a, b, seed, out, models=args.models, feature_counts=args.feature_counts,
                skip_latency=args.skip_latency, data_mode=data_mode,
                prediction_limit=args.prediction_limit,
                predictions_path=prediction_path if args.prediction_limit else None,
            )
            rows.extend(result)
            splits.extend(split_info)
    frame = pd.DataFrame(rows)
    frame.insert(0, "data_mode", data_mode)
    frame.to_csv(out / "metrics.csv", index=False)
    measures = ["accuracy", "precision", "recall", "f1", "fpr", "ap", "roc_auc",
                "fit_s", "single_p50_ms", "single_p95_ms", "batch_flows_per_s", "serialized_kib"]
    frame.groupby(["data_mode", "source", "target", "scenario", "model", "k", "operating_point"])[measures].agg(
        ["mean", "std"]
    ).to_csv(out / "summary.csv")
    metadata = {
        "schema_version": 2, "status": "complete", "data_mode": data_mode,
        "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "seeds": args.seeds, "models": args.models, "feature_counts": args.feature_counts,
        "cap_per_file": args.cap, "features": FEATURES,
        "before_clean": before, "after_clean": [len(a), len(b)], "cleaning": cleaning,
        "files": audits, "splits": splits, "latency_measured": not args.skip_latency,
        "prediction_preview_limit_per_evaluation": args.prediction_limit,
        "prediction_preview_rows": int(frame.prediction_preview_rows.sum()),
        "prediction_preview_sampling": "uniform without replacement, seeded per evaluation",
        "demo_rows_per_group": args.demo_rows_per_group if args.demo else None,
        "experiment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {len(frame)} evaluation rows to {out}; mode={data_mode}")


if __name__ == "__main__":
    main()
