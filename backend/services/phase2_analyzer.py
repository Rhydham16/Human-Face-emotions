"""Phase 2 multimodal driver behaviour scoring, ML inference, and trip scorecard."""
import json
import math
import statistics
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .analyzer_base import MultimodalAnalyzer
from .window_features import (
    DRIVER_STATES,
    EMOTION_LABELS,
    FEATURE_NAMES,
    extract_window_features,
    filter_recent_window,
    vectorize_features,
)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _softmax(logits: Dict[str, float]) -> Dict[str, float]:
    max_v = max(logits.values())
    exps = {k: math.exp(v - max_v) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(exps[k] / total, 4) for k in logits}


def score_to_grade(score: float) -> str:
    if score >= 90:
        return 'A'
    if score >= 80:
        return 'B'
    if score >= 70:
        return 'C'
    if score >= 55:
        return 'D'
    return 'F'


def score_to_risk(score: float) -> str:
    if score >= 80:
        return 'low'
    if score >= 60:
        return 'moderate'
    if score >= 40:
        return 'high'
    return 'critical'


class DrivePulseAnalyzer(MultimodalAnalyzer):
    """Hybrid ML + calibrated multimodal fusion analyzer for driver behaviour scoring."""

    def __init__(
        self,
        window_seconds: float = 5.0,
        model_path: Optional[Path] = None,
        ema_alpha: float = 0.35,
    ):
        self.window_seconds = window_seconds
        self.model_path = Path(model_path) if model_path else None
        self.ema_alpha = ema_alpha
        self._lock = threading.RLock()

        self._smoothed_score: Optional[float] = None
        self._baseline_hr: Optional[float] = None
        self._baseline_rmssd: Optional[float] = None
        self._baseline_pitch: Optional[float] = None
        self._baseline_samples = 0

        self._ml_pipeline = None
        self._ml_classes: List[str] = list(DRIVER_STATES)
        self._ml_metadata: Dict[str, Any] = {}
        self._ml_load_error: Optional[str] = None
        self._load_ml_model()

    def _load_ml_model(self) -> None:
        if not self.model_path or not self.model_path.is_file():
            return
        try:
            import joblib

            bundle = joblib.load(str(self.model_path))
            if not isinstance(bundle, dict) or 'pipeline' not in bundle:
                raise ValueError('Expected a versioned DrivePulse model bundle; retrain this artifact')
            if bundle.get('feature_names') != list(FEATURE_NAMES):
                raise ValueError('Model feature names/order do not match FEATURE_NAMES')
            if bundle.get('metadata', {}).get('feature_contract') != 'window_v2_no_baseline':
                raise ValueError('Model feature contract differs; retrain with the current trainer')
            pipeline = bundle['pipeline']
            classes = [str(c) for c in getattr(pipeline, 'classes_', [])]
            if not classes or len(set(classes)) != len(classes) or not set(classes).issubset(DRIVER_STATES):
                raise ValueError('Model contains unsupported or missing classes')
            if list(bundle.get('classes', [])) != classes:
                raise ValueError('Model class order differs from pipeline.classes_')
            if getattr(pipeline, 'n_features_in_', len(FEATURE_NAMES)) != len(FEATURE_NAMES):
                raise ValueError('Model feature width does not match FEATURE_NAMES')
            self._ml_pipeline = pipeline
            self._ml_classes = classes
            self._ml_metadata = dict(bundle.get('metadata', {}))
            self._ml_load_error = None
        except Exception as exc:
            self._ml_pipeline = None
            self._ml_load_error = str(exc)

    def reload_model(self) -> Dict[str, Any]:
        with self._lock:
            self._ml_pipeline = None
            self._ml_metadata = {}
            self._ml_load_error = None
            self._load_ml_model()
            return self.status()

    def reset_baseline(self) -> None:
        with self._lock:
            self._baseline_hr = None
            self._baseline_rmssd = None
            self._baseline_pitch = None
            self._baseline_samples = 0
            self._smoothed_score = None

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'phase2_ready': True,
                'model_mode': 'ml' if self._ml_pipeline is not None else 'heuristic_fusion',
                'model_path': str(self.model_path) if self.model_path else None,
                'model_loaded': self._ml_pipeline is not None,
                'model_load_error': self._ml_load_error,
                'model_metadata': self._ml_metadata,
                'supported_states': list(DRIVER_STATES),
                'baseline': {
                    'hr_bpm': round(self._baseline_hr, 2) if self._baseline_hr is not None else None,
                    'rmssd_ms': round(self._baseline_rmssd, 2) if self._baseline_rmssd is not None else None,
                    'pitch_deg': round(self._baseline_pitch, 2) if self._baseline_pitch is not None else None,
                    'samples': self._baseline_samples,
                },
            }

    def _update_baseline(self, features: Dict[str, Optional[float]]) -> None:
        """Adaptively track calm baseline HR, RMSSD, and neutral head pitch."""
        neg = features.get('negative_affect_mean')
        gyro = features.get('gyro_mag_mean')
        jerk = features.get('jerk_max')
        face_ratio = features.get('face_presence_ratio')

        is_calm_frame = (
            (neg is None or neg < 0.30)
            and (gyro is None or gyro < 25.0)
            and (jerk is None or jerk < 8.0)
            and (face_ratio is None or face_ratio >= 0.6)
        )
        # Seed baseline immediately if uninitialized, then only refine during calm frames.
        should_update = self._baseline_samples < 5 or is_calm_frame
        if not should_update:
            return

        rate = 0.25 if self._baseline_samples < 10 else 0.03
        hr = features.get('hr_bpm_mean')
        if hr is not None and 35.0 <= hr <= 200.0:
            self._baseline_hr = hr if self._baseline_hr is None else (1 - rate) * self._baseline_hr + rate * hr
        rmssd = features.get('rmssd_ms')
        if rmssd is not None and rmssd > 0:
            self._baseline_rmssd = rmssd if self._baseline_rmssd is None else (1 - rate) * self._baseline_rmssd + rate * rmssd
        pitch = features.get('pitch_mean')
        if pitch is not None:
            self._baseline_pitch = pitch if self._baseline_pitch is None else (1 - rate) * self._baseline_pitch + rate * pitch
        self._baseline_samples += 1

    def _compute_subscores(
        self,
        features: Dict[str, Optional[float]],
        modalities: Dict[str, bool],
    ) -> Dict[str, Optional[float]]:
        # 1. Emotional Composure (0-100)
        emotional: Optional[float] = None
        if modalities['vision'] and features.get('face_presence_ratio', 0.0) > 0:
            angry = features.get('emo_angry_mean') or 0.0
            disgust = features.get('emo_disgust_mean') or 0.0
            fear = features.get('emo_fear_mean') or 0.0
            sad = features.get('emo_sad_mean') or 0.0
            surprise = features.get('emo_surprise_mean') or 0.0
            happy = features.get('emo_happy_mean') or 0.0
            neutral = features.get('emo_neutral_mean') or 0.0

            penalty = 65.0 * angry + 50.0 * disgust + 55.0 * fear + 32.0 * sad + 20.0 * surprise
            bonus = 8.0 * happy + 4.0 * neutral
            emotional = round(_clamp(95.0 - penalty + bonus), 2)
        elif modalities['vision']:
            # Face missing from frame degrades composure confidence slightly
            emotional = 65.0

        # 2. Physiological Readiness (0-100)
        physiological: Optional[float] = None
        if modalities['polar'] and features.get('hr_bpm_mean') is not None:
            hr_mean = features['hr_bpm_mean']
            hr_delta = features.get('hr_bpm_delta') or 0.0
            hr_slope = features.get('hr_bpm_slope') or 0.0
            phys = 95.0
            if hr_delta > 8.0:
                phys -= min(45.0, (hr_delta - 8.0) * 1.8)
            elif hr_delta < -7.0 and hr_slope <= 0:
                # Notable HR drop below resting baseline can reflect drowsiness
                phys -= min(30.0, (abs(hr_delta) - 7.0) * 1.6)
            if hr_mean > 115.0:
                phys -= min(25.0, (hr_mean - 115.0) * 0.8)

            if modalities['hrv'] and features.get('rmssd_ms') is not None:
                rmssd = features['rmssd_ms']
                if self._baseline_rmssd and self._baseline_rmssd > 5.0:
                    ratio = rmssd / self._baseline_rmssd
                    if ratio < 0.70:
                        phys -= min(25.0, (0.70 - ratio) * 50.0)
                elif rmssd < 18.0:
                    phys -= min(20.0, (18.0 - rmssd) * 1.2)
            physiological = round(_clamp(phys), 2)

        # 3. Attention & Motion Stability (0-100)
        attention: Optional[float] = None
        if modalities['vision'] or modalities['imu']:
            att = 96.0
            if modalities['vision']:
                presence = features.get('face_presence_ratio')
                if presence is not None and presence < 0.85:
                    att -= (0.85 - presence) * 65.0
                offset = features.get('face_offset_abs_mean')
                if offset is not None and offset > 0.16:
                    att -= min(35.0, (offset - 0.16) * 110.0)
            if modalities['imu']:
                jerk_max = features.get('jerk_max')
                if jerk_max is not None and jerk_max > 6.0:
                    att -= min(35.0, (jerk_max - 6.0) * 2.2)
                gyro_mean = features.get('gyro_mag_mean')
                if gyro_mean is not None and gyro_mean > 25.0:
                    att -= min(30.0, (gyro_mean - 25.0) * 0.45)
                pitch_std = features.get('pitch_std')
                pitch_delta = features.get('pitch_delta')
                if pitch_std is not None and pitch_std > 7.5:
                    att -= min(20.0, (pitch_std - 7.5) * 1.6)
                if pitch_delta is not None and abs(pitch_delta) > 12.0:
                    att -= min(20.0, (abs(pitch_delta) - 12.0) * 1.1)
            attention = round(_clamp(att), 2)

        return {
            'emotional_composure': emotional,
            'physiological_readiness': physiological,
            'attention_stability': attention,
        }

    def _heuristic_state_probs(
        self,
        features: Dict[str, Optional[float]],
        modalities: Dict[str, bool],
    ) -> Dict[str, float]:
        angry = features.get('emo_angry_mean') or 0.0
        disgust = features.get('emo_disgust_mean') or 0.0
        fear = features.get('emo_fear_mean') or 0.0
        sad = features.get('emo_sad_mean') or 0.0
        surprise = features.get('emo_surprise_mean') or 0.0
        neutral = features.get('emo_neutral_mean') or 0.0
        happy = features.get('emo_happy_mean') or 0.0

        presence = features.get('face_presence_ratio')
        offset = features.get('face_offset_abs_mean') or 0.0
        gyro_mean = features.get('gyro_mag_mean') or 0.0
        jerk_max = features.get('jerk_max') or 0.0
        pitch_std = features.get('pitch_std') or 0.0
        pitch_delta = features.get('pitch_delta') or 0.0
        hr_delta = features.get('hr_bpm_delta') or 0.0
        hr_slope = features.get('hr_bpm_slope') or 0.0

        # Stressed / Aggressive (road rage / panic)
        stress_logit = -0.8 + 4.0 * angry + 3.2 * fear + 2.6 * disgust + 1.5 * surprise
        if modalities['polar'] and hr_delta > 8.0:
            stress_logit += min(2.8, (hr_delta - 8.0) * 0.14)
        if modalities['hrv'] and features.get('rmssd_ms') is not None and self._baseline_rmssd:
            if features['rmssd_ms'] < 0.72 * self._baseline_rmssd:
                stress_logit += 1.2
        if modalities['imu'] and jerk_max > 8.0:
            stress_logit += min(1.8, (jerk_max - 8.0) * 0.12)

        # Distracted / Inattentive
        distract_logit = -0.9
        if modalities['vision'] and presence is not None and presence < 0.75:
            distract_logit += (0.75 - presence) * 5.0
        if offset > 0.16:
            distract_logit += min(2.8, (offset - 0.16) * 10.0)
        if modalities['imu'] and gyro_mean > 30.0:
            distract_logit += min(2.5, (gyro_mean - 30.0) * 0.045)

        # Drowsy / Fatigued
        drowsy_logit = -1.0 + 2.4 * sad + 0.7 * neutral
        if modalities['polar'] and hr_delta < -6.0:
            drowsy_logit += min(2.2, (abs(hr_delta) - 6.0) * 0.15)
        if modalities['polar'] and hr_slope < -0.3:
            drowsy_logit += 0.8
        if modalities['imu'] and (abs(pitch_delta) > 10.0 or pitch_std > 7.0) and jerk_max < 10.0:
            drowsy_logit += 1.6

        # Calm / Attentive baseline
        calm_logit = 1.4 + 1.6 * happy + 1.2 * neutral
        if modalities['vision'] and presence is not None and presence >= 0.85 and offset < 0.14:
            calm_logit += 0.8
        if modalities['imu'] and gyro_mean < 15.0 and jerk_max < 4.0:
            calm_logit += 0.6

        return _softmax({
            'calm': calm_logit,
            'drowsy': drowsy_logit,
            'distracted': distract_logit,
            'stressed': stress_logit,
        })

    def _ml_state_probs(self, features: Dict[str, Optional[float]]) -> Dict[str, float]:
        vec = vectorize_features(features)
        raw_probs = self._ml_pipeline.predict_proba([vec])[0]
        if len(raw_probs) != len(self._ml_classes) or any(not math.isfinite(float(p)) or not 0 <= float(p) <= 1 for p in raw_probs):
            raise ValueError('Invalid model probabilities')
        mapped = {state: 0.0 for state in DRIVER_STATES}
        for cls_name, prob in zip(self._ml_classes, raw_probs):
            key = str(cls_name).lower()
            if key in mapped:
                mapped[key] = round(float(prob), 4)
        total = sum(mapped.values())
        if total <= 0:
            raise ValueError('Model probabilities have zero mass')
        if total > 0:
            mapped = {k: round(v / total, 4) for k, v in mapped.items()}
        return mapped

    def _build_alerts(
        self,
        state: str,
        features: Dict[str, Optional[float]],
        subscores: Dict[str, Optional[float]],
        modalities: Dict[str, bool],
    ) -> List[str]:
        alerts: List[str] = []
        if state == 'stressed':
            alerts.append('Experimental pattern classified as stressed')
        elif state == 'drowsy':
            alerts.append('Experimental pattern classified as drowsy')
        elif state == 'distracted':
            alerts.append('Experimental pattern classified as distracted')

        if modalities['vision']:
            presence = features.get('face_presence_ratio')
            offset = features.get('face_offset_abs_mean')
            if presence is not None and presence < 0.5:
                alerts.append('Face not consistently visible in camera frame')
            elif offset is not None and offset > 0.22:
                alerts.append('Head/face significantly off-center')

        if modalities['polar']:
            hr_delta = features.get('hr_bpm_delta')
            if hr_delta is not None and hr_delta > 15.0:
                alerts.append(f'Heart rate elevated (+{hr_delta:.0f} bpm above baseline)')
            if modalities['hrv'] and features.get('rmssd_ms') is not None and features['rmssd_ms'] < 18.0:
                alerts.append('Low measured HRV (RMSSD < 18 ms); cause is undetermined')

        if modalities['imu']:
            jerk_max = features.get('jerk_max')
            if jerk_max is not None and jerk_max > 12.0:
                alerts.append('Sharp IMU motion spike / harsh movement detected')

        if not modalities['vision']:
            alerts.append('Vision stream stale or unavailable')
        if not modalities['imu'] and not modalities['polar']:
            alerts.append('ESP32-S3 telemetry disconnected')
        elif not modalities['polar']:
            alerts.append('Polar Verity Sense not connected')

        return alerts

    def analyze(self, window_buffer: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        window = filter_recent_window(window_buffer, self.window_seconds)
        with self._lock:
            extracted = extract_window_features(
                window,
                baseline_hr_bpm=self._baseline_hr,
                baseline_pitch_deg=self._baseline_pitch,
            )
            features = extracted['features']
            meta = extracted['meta']

            modalities = {
                'vision': meta['vision_samples'] > 0,
                'imu': meta['imu_samples'] > 0,
                'polar': meta['polar_samples'] > 0,
                'hrv': bool(meta['hrv_available']),
            }

            if not (modalities['vision'] or modalities['imu'] or modalities['polar']):
                return {
                    'phase2_ready': True,
                    'model_mode': 'ml' if self._ml_pipeline is not None else 'heuristic_fusion',
                    'score': None,
                    'raw_score': None,
                    'grade': None,
                    'risk_level': 'unknown',
                    'state': 'insufficient_data',
                    'state_probabilities': {s: 0.0 for s in DRIVER_STATES},
                    'subscores': {
                        'emotional_composure': None,
                        'physiological_readiness': None,
                        'attention_stability': None,
                    },
                    'alerts': ['Waiting for active camera, IMU, or Polar Verity Sense telemetry'],
                    'modalities_used': modalities,
                    'features_summary': {
                        'hr_bpm_mean': None,
                        'hr_bpm_delta': None,
                        'rmssd_ms': None,
                        'sdnn_ms': None,
                        'hrv_available': False,
                        'face_presence_ratio': None,
                        'jerk_max': None,
                    },
                }

            self._update_baseline(features)
            # Recompute deltas against updated baseline if just initialized
            if self._baseline_hr is not None and features.get('hr_bpm_mean') is not None:
                features['hr_bpm_delta'] = features['hr_bpm_mean'] - self._baseline_hr
            if self._baseline_pitch is not None and features.get('pitch_mean') is not None:
                features['pitch_delta'] = features['pitch_mean'] - self._baseline_pitch

            subscores = self._compute_subscores(features, modalities)
            if self._ml_pipeline is not None:
                # ML uses the same baseline-independent features as recorded/synthetic training.
                ml_features = extract_window_features(window)['features']
                state_probs = self._ml_state_probs(ml_features)
                model_mode = 'ml'
            else:
                state_probs = self._heuristic_state_probs(features, modalities)
                model_mode = 'heuristic_fusion'

            state = max(state_probs, key=lambda k: state_probs[k])

            # Weighted blend of available sub-scores, modulated by ML/heuristic calm confidence
            weights = {
                'emotional_composure': 0.35,
                'physiological_readiness': 0.35,
                'attention_stability': 0.30,
            }
            active_weight = sum(w for k, w in weights.items() if subscores[k] is not None)
            if active_weight > 0:
                subscore_blend = sum(
                    subscores[k] * w for k, w in weights.items() if subscores[k] is not None
                ) / active_weight
            else:
                subscore_blend = 75.0

            risk_penalty = (
                35.0 * state_probs.get('stressed', 0.0)
                + 30.0 * state_probs.get('drowsy', 0.0)
                + 28.0 * state_probs.get('distracted', 0.0)
            )
            raw_score = _clamp(0.70 * subscore_blend + 0.30 * (100.0 - risk_penalty))

            if self._smoothed_score is None:
                smoothed = raw_score
            else:
                smoothed = self.ema_alpha * raw_score + (1.0 - self.ema_alpha) * self._smoothed_score
            self._smoothed_score = smoothed

            final_score = round(smoothed, 1)
            alerts = self._build_alerts(state, features, subscores, modalities)

            return {
                'phase2_ready': True,
                'model_mode': model_mode,
                'score': final_score,
                'raw_score': round(raw_score, 1),
                'grade': score_to_grade(final_score),
                'risk_level': score_to_risk(final_score),
                'state': state,
                'state_probabilities': state_probs,
                'subscores': subscores,
                'alerts': alerts,
                'modalities_used': modalities,
                'features_summary': {
                    'hr_bpm_mean': round(features['hr_bpm_mean'], 1) if features.get('hr_bpm_mean') is not None else None,
                    'hr_bpm_delta': round(features['hr_bpm_delta'], 1) if features.get('hr_bpm_delta') is not None else None,
                    'rmssd_ms': round(features['rmssd_ms'], 1) if features.get('rmssd_ms') is not None else None,
                    'sdnn_ms': round(features['sdnn_ms'], 1) if features.get('sdnn_ms') is not None else None,
                    'hrv_available': bool(meta['hrv_available']),
                    'face_presence_ratio': round(features['face_presence_ratio'], 3) if features.get('face_presence_ratio') is not None else None,
                    'jerk_max': round(features['jerk_max'], 2) if features.get('jerk_max') is not None else None,
                },
            }


def summarize_session(
    session_dir: Path,
    model_path: Optional[Path] = None,
    window_seconds: float = 5.0,
) -> Dict[str, Any]:
    """Build an end-of-trip Driver Scorecard from a recorded session directory."""
    session_dir = Path(session_dir)
    jsonl_path = session_dir / 'multimodal_stream.jsonl'
    metadata_path = session_dir / 'metadata.json'
    if not jsonl_path.is_file():
        raise FileNotFoundError(f'Session stream not found: {jsonl_path}')

    metadata: Dict[str, Any] = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())

    rows: List[Dict[str, Any]] = []
    with jsonl_path.open('r') as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        return {
            'session_id': metadata.get('session_id', session_dir.name),
            'driver_id': metadata.get('driver_id'),
            'notes': metadata.get('notes'),
            'sample_count': 0,
            'duration_seconds': metadata.get('duration_seconds'),
            'min_score': None,
            'max_score': None,
            'risk_level': 'unknown',
            'overall_score': None,
            'grade': None,
            'state_distribution': {},
            'emotion_distribution': {},
            'hr_summary': {'min_bpm': None, 'mean_bpm': None, 'max_bpm': None, 'hrv_available': False, 'mean_rmssd_ms': None},
            'risk_events': [],
        }

    analyzer = DrivePulseAnalyzer(window_seconds=window_seconds, model_path=model_path)
    scores: List[float] = []
    state_counts: Dict[str, int] = {}
    emotion_counts: Dict[str, int] = {e: 0 for e in EMOTION_LABELS}
    hr_vals: List[float] = []
    rmssd_vals: List[float] = []

    risk_events: List[Dict[str, Any]] = []
    active_event: Optional[Dict[str, Any]] = None
    window: List[Dict[str, Any]] = []

    for row in rows:
        window.append(row)
        # Keep sliding window bounded for fast summary
        window = filter_recent_window(window, window_seconds)

        recorded_analysis = row.get('analysis') or {}
        if recorded_analysis.get('phase2_ready'):
            analysis = recorded_analysis
        else:
            analysis = analyzer.analyze(window)

        sc = analysis.get('score')
        st = analysis.get('state', 'insufficient_data')
        ts = row.get('host_timestamp_ms')
        state_counts[st] = state_counts.get(st, 0) + 1
        if sc is not None:
            scores.append(float(sc))

        vis = row.get('vision') or {}
        dom = vis.get('dominant_emotion')
        health = row.get('health') or {}
        if dom in emotion_counts and not health.get('vision_stale', False) and vis.get('face_detected'):
            emotion_counts[dom] += 1

        pol = row.get('polar') or {}
        polar_valid = pol.get('connected') and health.get('polar_connected') is not False and pol.get('contact') is not False
        if polar_valid and isinstance(pol.get('hr_bpm'), (int, float)) and math.isfinite(pol['hr_bpm']) and pol['hr_bpm'] > 0:
            hr_vals.append(float(pol['hr_bpm']))
        rmssd = (pol.get('hrv') or {}).get('rmssd_ms')
        if polar_valid and (pol.get('hrv') or {}).get('hrv_available', True) and isinstance(rmssd, (int, float)) and math.isfinite(rmssd):
            rmssd_vals.append(float(rmssd))

        is_risk = (st in ('drowsy', 'distracted', 'stressed')) or (sc is not None and sc < 70.0)
        if is_risk:
            if active_event is None or active_event['state'] != st:
                if active_event is not None:
                    risk_events.append(active_event)
                active_event = {
                    'state': st,
                    'start_timestamp_ms': ts,
                    'end_timestamp_ms': ts,
                    'min_score': sc,
                    'alerts': list(analysis.get('alerts') or []),
                }
            else:
                active_event['end_timestamp_ms'] = ts
                if sc is not None and (active_event['min_score'] is None or sc < active_event['min_score']):
                    active_event['min_score'] = sc
        elif active_event is not None:
            risk_events.append(active_event)
            active_event = None

    if active_event is not None:
        risk_events.append(active_event)

    total_rows = len(rows)
    overall_score = round(statistics.mean(scores), 1) if scores else None
    total_emo = sum(emotion_counts.values()) or 1

    duration_s = metadata.get('duration_seconds')
    if duration_s is None and len(rows) >= 2:
        t0, t1 = rows[0].get('host_timestamp_ms'), rows[-1].get('host_timestamp_ms')
        if isinstance(t0, (int, float)) and isinstance(t1, (int, float)):
            duration_s = round((t1 - t0) / 1000.0, 2)

    return {
        'session_id': metadata.get('session_id', session_dir.name),
        'driver_id': metadata.get('driver_id'),
        'notes': metadata.get('notes'),
        'sample_count': total_rows,
        'duration_seconds': duration_s,
        'overall_score': overall_score,
        'min_score': round(min(scores), 1) if scores else None,
        'max_score': round(max(scores), 1) if scores else None,
        'grade': score_to_grade(overall_score) if overall_score is not None else None,
        'risk_level': score_to_risk(overall_score) if overall_score is not None else 'unknown',
        'state_distribution': {k: round(v / total_rows, 4) for k, v in state_counts.items()},
        'emotion_distribution': {k: round(v / total_emo, 4) for k, v in emotion_counts.items()},
        'hr_summary': {
            'min_bpm': round(min(hr_vals), 1) if hr_vals else None,
            'mean_bpm': round(statistics.mean(hr_vals), 1) if hr_vals else None,
            'max_bpm': round(max(hr_vals), 1) if hr_vals else None,
            'hrv_available': bool(rmssd_vals),
            'mean_rmssd_ms': round(statistics.mean(rmssd_vals), 1) if rmssd_vals else None,
        },
        'risk_events': risk_events,
    }
