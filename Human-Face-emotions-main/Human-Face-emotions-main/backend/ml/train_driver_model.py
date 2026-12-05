"""Train the Phase 2 multimodal driver behaviour classifier from recorded Phase 1 sessions.

Usage:
    python -m backend.ml.train_driver_model --sessions-dir sessions --output backend/models/driver_behavior_model.joblib
    python -m backend.ml.train_driver_model --bootstrap-synthetic --output backend/models/driver_behavior_model.joblib
"""
import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.services.window_features import (
    DRIVER_STATES,
    EMOTION_LABELS,
    FEATURE_NAMES,
    extract_window_features,
    vectorize_features,
)

VALID_LABELS = set(DRIVER_STATES)


def load_labeled_windows(
    sessions_dir: Path,
    window_seconds: float = 5.0,
    stride_seconds: float = 1.0,
    min_label_purity: float = 0.8,
) -> Tuple[List[List[float]], List[str], List[str]]:
    """Load sliding-window feature vectors and labels from `sessions/*/multimodal_stream.jsonl`."""
    X: List[List[float]] = []
    y: List[str] = []
    groups: List[str] = []

    if window_seconds <= 0 or stride_seconds <= 0 or not 0 < min_label_purity <= 1:
        raise ValueError('Window/stride must be positive and purity in (0, 1]')
    sessions_dir = Path(sessions_dir)
    for stream_path in sorted(sessions_dir.glob('*/multimodal_stream.jsonl')):
        session_id = stream_path.parent.name
        rows: List[Dict[str, Any]] = []
        with stream_path.open('r') as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            continue

        window_ms = window_seconds * 1000.0
        stride_ms = stride_seconds * 1000.0
        start_idx = 0
        next_emit_ts = rows[0].get('host_timestamp_ms', 0) + window_ms

        for end_idx, row in enumerate(rows):
            end_ts = row.get('host_timestamp_ms', 0)
            while start_idx < end_idx and (end_ts - rows[start_idx].get('host_timestamp_ms', 0)) > window_ms:
                start_idx += 1
            if end_ts < next_emit_ts:
                continue
            next_emit_ts = end_ts + stride_ms

            win = rows[start_idx : end_idx + 1]
            labels = [
                str(r.get('label')).strip().lower()
                for r in win
                if r.get('label') and str(r.get('label')).strip().lower() in VALID_LABELS
            ]
            if not labels:
                continue
            top_label = max(sorted(set(labels)), key=labels.count)
            if (labels.count(top_label) / len(win)) < min_label_purity:
                continue

            extracted = extract_window_features(win)
            X.append(vectorize_features(extracted['features']))
            y.append(top_label)
            groups.append(session_id)

    return X, y, groups


def generate_synthetic_windows(
    samples_per_class: int = 80,
    seed: int = 42,
) -> Tuple[List[List[float]], List[str], List[str]]:
    """Generate realistic synthetic multimodal feature windows for pipeline verification/bootstrapping."""
    rng = random.Random(seed)
    X: List[List[float]] = []
    y: List[str] = []
    groups: List[str] = []

    def make_probs(weights: Dict[str, float]) -> Dict[str, float]:
        noisy = {k: max(0.001, weights.get(k, 0.02) + rng.uniform(0.0, 0.05)) for k in EMOTION_LABELS}
        total = sum(noisy.values())
        return {k: v / total for k, v in noisy.items()}

    for state in DRIVER_STATES:
        for i in range(samples_per_class):
            session_group = f'synth_{state}_{i // 10}'
            win: List[Dict[str, Any]] = []
            base_ts = 1_700_000_000_000 + i * 10_000
            for step in range(25):  # 5 seconds at 5 Hz
                t = step * 0.2
                if state == 'calm':
                    probs = make_probs({'Neutral': 0.72, 'Happy': 0.20})
                    face_detected = rng.random() > 0.03
                    ox, oy = rng.gauss(0.0, 0.03), rng.gauss(0.0, 0.03)
                    hr = 72 + rng.gauss(0, 1.5)
                    rmssd = 42 + rng.gauss(0, 4.0)
                    gyro = abs(rng.gauss(4.0, 2.0))
                    jerk = abs(rng.gauss(1.0, 0.6))
                    pitch = rng.gauss(0.0, 1.5)
                elif state == 'drowsy':
                    probs = make_probs({'Neutral': 0.55, 'Sad': 0.30})
                    face_detected = rng.random() > 0.12
                    ox, oy = rng.gauss(0.0, 0.05), rng.gauss(0.10, 0.04)
                    hr = 61 - 0.3 * t + rng.gauss(0, 1.5)
                    rmssd = 48 + rng.gauss(0, 5.0)
                    gyro = abs(rng.gauss(9.0, 4.0))
                    jerk = abs(rng.gauss(1.8, 0.8))
                    pitch = -14.0 - 1.5 * math.sin(t) + rng.gauss(0, 3.0)
                elif state == 'distracted':
                    probs = make_probs({'Neutral': 0.65, 'Surprise': 0.12})
                    face_detected = rng.random() > 0.55
                    ox, oy = rng.choice([-1, 1]) * (0.28 + rng.uniform(0, 0.1)), rng.gauss(0.04, 0.04)
                    hr = 76 + rng.gauss(0, 2.0)
                    rmssd = 35 + rng.gauss(0, 4.0)
                    gyro = abs(rng.gauss(48.0, 14.0))
                    jerk = abs(rng.gauss(4.5, 1.5))
                    pitch = rng.gauss(3.0, 4.0)
                else:  # stressed
                    probs = make_probs({'Angry': 0.50, 'Fear': 0.20, 'Disgust': 0.12})
                    face_detected = rng.random() > 0.06
                    ox, oy = rng.gauss(0.0, 0.06), rng.gauss(0.0, 0.05)
                    hr = 98 + 0.6 * t + rng.gauss(0, 2.5)
                    rmssd = 15 + rng.gauss(0, 3.0)
                    gyro = abs(rng.gauss(26.0, 8.0))
                    jerk = abs(rng.gauss(14.0, 4.0))
                    pitch = rng.gauss(2.0, 3.0)

                include_hrv = rng.random() > 0.20  # Reflect optional Polar RR availability
                win.append({
                    'host_timestamp_ms': int(base_ts + step * 200),
                    'vision': {
                        'probabilities': probs,
                        'face_detected': face_detected,
                        'face_offset': {'x': ox, 'y': oy},
                    },
                    'imu': {
                        'accel_magnitude': 9.81 + rng.gauss(0, 0.2),
                        'gyro_magnitude': gyro,
                        'jerk': jerk,
                        'pitch': pitch,
                        'roll': rng.gauss(0, 2.0),
                    },
                    'polar': {
                        'connected': True,
                        'hr_bpm': int(round(max(40, hr))),
                        'hrv': {
                            'rmssd_ms': max(5.0, rmssd) if include_hrv else None,
                            'sdnn_ms': max(7.0, rmssd * 1.2) if include_hrv else None,
                        },
                    },
                    'health': {
                        'vision_stale': False,
                        'imu_connected': True,
                        'polar_connected': True,
                    },
                })
            extracted = extract_window_features(win)
            X.append(vectorize_features(extracted['features']))
            y.append(state)
            groups.append(session_group)

    return X, y, groups


def train_and_save(
    X: Sequence[List[float]],
    y: Sequence[str],
    groups: Sequence[str],
    output_path: Path,
    synthetic_bootstrap: bool = False,
) -> Dict[str, Any]:
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if len(X) < 12 or len(set(y)) < 2:
        raise ValueError(
            f'Need at least 12 labeled windows across >=2 states to train (got {len(X)} windows, classes={sorted(set(y))})'
        )

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    groups_arr = np.asarray(groups)

    unique_groups = set(groups)
    if len(unique_groups) < 2:
        raise ValueError('Need at least two independent sessions/groups for a non-leaking holdout')
    if len(unique_groups) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(splitter.split(X_arr, y_arr, groups_arr))
        X_train, X_test = X_arr[train_idx], X_arr[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]
    if len(set(y_train)) < 2:
        raise ValueError('Training split has fewer than two classes; collect more independent labeled sessions')

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight='balanced',
            random_state=42,
        )),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, preds))
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    # Refit on all labeled windows for final deployment artifact
    pipeline.fit(X_arr, y_arr)

    metadata = {
        'window_count': len(X),
        'classes': [str(c) for c in pipeline.classes_],
        'holdout_accuracy': round(accuracy, 4),
        'synthetic_bootstrap': synthetic_bootstrap,
        'feature_count': len(FEATURE_NAMES),
        'feature_contract': 'window_v2_no_baseline',
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            'pipeline': pipeline,
            'classes': [str(c) for c in pipeline.classes_],
            'feature_names': list(FEATURE_NAMES),
            'metadata': metadata,
        },
        str(output_path),
    )

    meta_path = output_path.with_suffix('.metadata.json')
    meta_path.write_text(json.dumps({'metadata': metadata, 'holdout_report': report}, indent=2))
    return {'output_path': str(output_path), 'metadata_path': str(meta_path), **metadata}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Train DrivePulse Phase 2 multimodal classifier')
    parser.add_argument('--sessions-dir', type=Path, default=Path('sessions'))
    parser.add_argument('--output', type=Path, default=Path('backend/models/driver_behavior_model.joblib'))
    parser.add_argument('--window-seconds', type=float, default=5.0)
    parser.add_argument('--stride-seconds', type=float, default=1.0)
    parser.add_argument('--bootstrap-synthetic', action='store_true')
    parser.add_argument('--synthetic-samples-per-class', type=int, default=80)
    args = parser.parse_args(argv)

    X, y, groups = load_labeled_windows(
        args.sessions_dir,
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
    )
    used_synthetic = False
    if args.bootstrap_synthetic:
        sx, sy, sg = generate_synthetic_windows(args.synthetic_samples_per_class)
        X.extend(sx)
        y.extend(sy)
        groups.extend(sg)
        used_synthetic = True

    result = train_and_save(X, y, groups, args.output, synthetic_bootstrap=used_synthetic)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
