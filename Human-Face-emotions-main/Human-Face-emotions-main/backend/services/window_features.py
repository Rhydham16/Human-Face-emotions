"""Shared windowed feature extraction for DrivePulse Phase 2 live scoring and ML training."""
import math
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

EMOTION_LABELS: Tuple[str, ...] = (
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Neutral',
    'Sad',
    'Surprise',
)

DRIVER_STATES: Tuple[str, ...] = (
    'calm',
    'drowsy',
    'distracted',
    'stressed',
)

FEATURE_NAMES: Tuple[str, ...] = (
    'emo_angry_mean',
    'emo_disgust_mean',
    'emo_fear_mean',
    'emo_happy_mean',
    'emo_neutral_mean',
    'emo_sad_mean',
    'emo_surprise_mean',
    'negative_affect_mean',
    'arousal_affect_mean',
    'face_presence_ratio',
    'face_offset_abs_mean',
    'face_offset_x_abs_mean',
    'face_offset_y_abs_mean',
    'vision_valid_ratio',
    'imu_valid_ratio',
    'gyro_mag_mean',
    'gyro_mag_max',
    'gyro_mag_std',
    'accel_mag_std',
    'jerk_mean',
    'jerk_max',
    'pitch_mean',
    'pitch_std',
    'pitch_delta',
    'roll_std',
    'polar_valid_ratio',
    'hr_bpm_mean',
    'hr_bpm_std',
    'hr_bpm_slope',
    'hr_bpm_delta',
    'rmssd_ms',
    'sdnn_ms',
    'hrv_available',
)


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    return statistics.mean(values) if values else None


def _safe_std(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _linear_slope(points: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Compute ordinary least-squares slope (units per second) for (time_s, value)."""
    if len(points) < 2:
        return None
    t0 = points[0][0]
    xs = [t - t0 for t, _ in points]
    ys = [y for _, y in points]
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 1e-9:
        return 0.0
    numer = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return numer / denom


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def filter_recent_window(
    window_buffer: Sequence[Dict[str, Any]],
    window_seconds: float,
) -> List[Dict[str, Any]]:
    """Return snapshots from the trailing `window_seconds` based on `host_timestamp_ms`."""
    if not window_buffer:
        return []
    latest_ts = window_buffer[-1].get('host_timestamp_ms')
    if not _is_finite_number(latest_ts) or window_seconds <= 0:
        return list(window_buffer)
    cutoff = float(latest_ts) - window_seconds * 1000.0
    filtered = [
        snap for snap in window_buffer
        if _is_finite_number(snap.get('host_timestamp_ms')) and float(snap['host_timestamp_ms']) >= cutoff
    ]
    return filtered or [window_buffer[-1]]


def extract_window_features(
    window_buffer: Sequence[Dict[str, Any]],
    baseline_hr_bpm: Optional[float] = None,
    baseline_pitch_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract aligned vision, IMU, and Polar HR/HRV features from a snapshot window.

    Missing or stale modalities stay `None` (HRV is never estimated from BPM).
    """
    n = len(window_buffer)
    if n == 0:
        features = {name: None for name in FEATURE_NAMES}
        features['hrv_available'] = 0.0
        return {
            'features': features,
            'meta': {
                'window_samples': 0,
                'vision_samples': 0,
                'imu_samples': 0,
                'polar_samples': 0,
                'hrv_available': False,
            },
        }

    emo_sums: Dict[str, List[float]] = {label: [] for label in EMOTION_LABELS}
    vision_valid_count = 0
    face_detected_count = 0
    offset_abs_vals: List[float] = []
    offset_x_vals: List[float] = []
    offset_y_vals: List[float] = []

    imu_valid_count = 0
    gyro_mags: List[float] = []
    accel_mags: List[float] = []
    jerks: List[float] = []
    pitches: List[float] = []
    rolls: List[float] = []

    polar_valid_count = 0
    hr_points: List[Tuple[float, float]] = []
    latest_rmssd: Optional[float] = None
    latest_sdnn: Optional[float] = None
    hrv_available = False

    for idx, snap in enumerate(window_buffer):
        health = snap.get('health') or {}
        ts_ms = snap.get('host_timestamp_ms')
        t_sec = float(ts_ms) / 1000.0 if _is_finite_number(ts_ms) else float(idx) * 0.1

        vision = snap.get('vision') or {}
        vision_stale = bool(health.get('vision_stale', False))
        if vision and not vision_stale:
            vision_valid_count += 1
            if vision.get('face_detected'):
                face_detected_count += 1
                probs = vision.get('probabilities') or {}
                for label in EMOTION_LABELS:
                    val = probs.get(label)
                    if _is_finite_number(val):
                        emo_sums[label].append(float(val))
                offset = vision.get('face_offset') or {}
                ox = offset.get('x')
                oy = offset.get('y')
                if _is_finite_number(ox) and _is_finite_number(oy):
                    fx, fy = abs(float(ox)), abs(float(oy))
                    offset_x_vals.append(fx)
                    offset_y_vals.append(fy)
                    offset_abs_vals.append(math.hypot(fx, fy))

        imu = snap.get('imu')
        imu_connected = health.get('imu_connected')
        if imu and imu_connected is not False:
            imu_valid_count += 1
            gm = imu.get('gyro_magnitude')
            if _is_finite_number(gm):
                gyro_mags.append(float(gm))
            am = imu.get('accel_magnitude')
            if _is_finite_number(am):
                accel_mags.append(float(am))
            jk = imu.get('jerk')
            if _is_finite_number(jk):
                jerks.append(float(jk))
            pitch = imu.get('pitch')
            if _is_finite_number(pitch):
                pitches.append(float(pitch))
            roll = imu.get('roll')
            if _is_finite_number(roll):
                rolls.append(float(roll))

        # HRV is a current rolling measurement, not a historical maximum of availability.
        latest_rmssd = latest_sdnn = None
        hrv_available = False
        polar = snap.get('polar')
        polar_connected = health.get('polar_connected')
        if polar and polar.get('connected') and polar_connected is not False and polar.get('contact') is not False:
            polar_valid_count += 1
            bpm = polar.get('hr_bpm')
            if _is_finite_number(bpm) and float(bpm) > 0:
                hr_points.append((t_sec, float(bpm)))
            hrv = polar.get('hrv') or {}
            rmssd = hrv.get('rmssd_ms')
            sdnn = hrv.get('sdnn_ms')
            available = hrv.get('hrv_available', True) and hrv.get('rr_count', 2) >= 2
            if available and _is_finite_number(rmssd) and _is_finite_number(sdnn):
                latest_rmssd = float(rmssd)
                hrv_available = True
                latest_sdnn = float(sdnn)

    emo_means = {label: _safe_mean(emo_sums[label]) for label in EMOTION_LABELS}
    neg_components = [emo_means[k] for k in ('Angry', 'Disgust', 'Fear', 'Sad') if emo_means[k] is not None]
    arousal_components = [emo_means[k] for k in ('Angry', 'Fear', 'Surprise') if emo_means[k] is not None]

    pitch_mean = _safe_mean(pitches)
    pitch_delta = (
        (pitch_mean - baseline_pitch_deg)
        if (pitch_mean is not None and baseline_pitch_deg is not None)
        else (pitches[-1] - pitches[0] if len(pitches) >= 2 else None)
    )

    hr_values = [v for _, v in hr_points]
    hr_mean = _safe_mean(hr_values)
    hr_delta = (
        (hr_mean - baseline_hr_bpm)
        if (hr_mean is not None and baseline_hr_bpm is not None)
        else None
    )

    features: Dict[str, Optional[float]] = {
        'emo_angry_mean': emo_means['Angry'],
        'emo_disgust_mean': emo_means['Disgust'],
        'emo_fear_mean': emo_means['Fear'],
        'emo_happy_mean': emo_means['Happy'],
        'emo_neutral_mean': emo_means['Neutral'],
        'emo_sad_mean': emo_means['Sad'],
        'emo_surprise_mean': emo_means['Surprise'],
        'negative_affect_mean': sum(neg_components) if neg_components else None,
        'arousal_affect_mean': sum(arousal_components) if arousal_components else None,
        'face_presence_ratio': (face_detected_count / vision_valid_count) if vision_valid_count else None,
        'face_offset_abs_mean': _safe_mean(offset_abs_vals),
        'face_offset_x_abs_mean': _safe_mean(offset_x_vals),
        'face_offset_y_abs_mean': _safe_mean(offset_y_vals),
        'vision_valid_ratio': vision_valid_count / n,
        'imu_valid_ratio': imu_valid_count / n,
        'gyro_mag_mean': _safe_mean(gyro_mags),
        'gyro_mag_max': max(gyro_mags) if gyro_mags else None,
        'gyro_mag_std': _safe_std(gyro_mags),
        'accel_mag_std': _safe_std(accel_mags),
        'jerk_mean': _safe_mean(jerks),
        'jerk_max': max(jerks) if jerks else None,
        'pitch_mean': pitch_mean,
        'pitch_std': _safe_std(pitches),
        'pitch_delta': pitch_delta,
        'roll_std': _safe_std(rolls),
        'polar_valid_ratio': polar_valid_count / n,
        'hr_bpm_mean': hr_mean,
        'hr_bpm_std': _safe_std(hr_values),
        'hr_bpm_slope': _linear_slope(hr_points),
        'hr_bpm_delta': hr_delta,
        'rmssd_ms': latest_rmssd,
        'sdnn_ms': latest_sdnn,
        'hrv_available': 1.0 if hrv_available else 0.0,
    }

    return {
        'features': features,
        'meta': {
            'window_samples': n,
            'vision_samples': vision_valid_count,
            'imu_samples': imu_valid_count,
            'polar_samples': polar_valid_count,
            'hrv_available': hrv_available,
        },
    }


def vectorize_features(features: Dict[str, Optional[float]]) -> List[float]:
    """Convert feature dict to fixed-order float list (`math.nan` for missing values)."""
    return [
        float(features[name]) if _is_finite_number(features.get(name)) else math.nan
        for name in FEATURE_NAMES
    ]
