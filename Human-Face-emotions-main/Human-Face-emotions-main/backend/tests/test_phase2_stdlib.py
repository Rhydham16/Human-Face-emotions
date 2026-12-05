"""Stock-Python unit tests for Phase 2 feature extraction, scoring, ML loader, and trip scorecard."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from backend.ml.train_driver_model import generate_synthetic_windows, load_labeled_windows
from backend.services.window_features import (
    DRIVER_STATES,
    EMOTION_LABELS,
    FEATURE_NAMES,
    extract_window_features,
    vectorize_features,
)
from backend.services.phase2_analyzer import DrivePulseAnalyzer, summarize_session
from backend.services.storage import SessionStorage


def _make_snapshot(
    ts_ms,
    dominant='Neutral',
    face_detected=True,
    offset_x=0.0,
    offset_y=0.0,
    hr_bpm=72,
    rmssd_ms=42.0,
    gyro_mag=4.0,
    jerk=1.0,
    pitch=0.0,
    vision_stale=False,
    imu_connected=True,
    polar_connected=True,
):
    probs = {k: 0.01 for k in EMOTION_LABELS}
    probs[dominant] = 0.94
    return {
        'host_timestamp_ms': ts_ms,
        'esp_timestamp_ms': ts_ms % 1_000_000,
        'vision': {
            'probabilities': probs,
            'dominant_emotion': dominant if face_detected else None,
            'confidence': probs[dominant] if face_detected else None,
            'face_detected': face_detected,
            'face_count': 1 if face_detected else 0,
            'face_box': {'x': 0.3, 'y': 0.2, 'w': 0.4, 'h': 0.5} if face_detected else None,
            'face_center': {'x': 0.5 + offset_x, 'y': 0.5 + offset_y} if face_detected else None,
            'face_offset': {'x': offset_x, 'y': offset_y} if face_detected else None,
            'simulated': False,
        },
        'imu': {
            'ax': 0.0,
            'ay': 0.0,
            'az': 9.81,
            'gx': gyro_mag,
            'gy': 0.0,
            'gz': 0.0,
            'accel_magnitude': 9.81,
            'gyro_magnitude': gyro_mag,
            'jerk': jerk,
            'pitch': pitch,
            'roll': 0.0,
        } if imu_connected else None,
        'polar': {
            'connected': polar_connected,
            'hr_bpm': hr_bpm if polar_connected else None,
            'rr_intervals_ms': [],
            'contact': True if polar_connected else None,
            'measurement_age_ms': 0,
            'hrv': {
                'rr_count': 10 if rmssd_ms is not None else 0,
                'rmssd_ms': rmssd_ms,
                'sdnn_ms': rmssd_ms * 1.15 if rmssd_ms is not None else None,
                'mean_hr_bpm': float(hr_bpm) if rmssd_ms is not None else None,
            },
        },
        'health': {
            'vision_stale': vision_stale,
            'imu_connected': imu_connected,
            'esp_connected': imu_connected or polar_connected,
            'polar_connected': polar_connected,
        },
    }


class Phase2Tests(unittest.TestCase):
    def test_feature_extraction_and_optional_hrv(self):
        window = [
            _make_snapshot(1000 + i * 200, hr_bpm=74 + i, rmssd_ms=None)
            for i in range(10)
        ]
        extracted = extract_window_features(window, baseline_hr_bpm=70.0)
        feats = extracted['features']
        self.assertFalse(extracted['meta']['hrv_available'])
        self.assertIsNone(feats['rmssd_ms'])
        self.assertEqual(feats['hrv_available'], 0.0)
        self.assertAlmostEqual(feats['hr_bpm_mean'], 78.5, places=3)
        self.assertGreater(feats['hr_bpm_slope'], 0.0)

        vec = vectorize_features(feats)
        self.assertEqual(len(vec), len(FEATURE_NAMES))
        self.assertTrue(math.isnan(vec[FEATURE_NAMES.index('rmssd_ms')]))

    def test_driver_states_and_scoring(self):
        analyzer = DrivePulseAnalyzer(window_seconds=5.0, ema_alpha=1.0)

        # Seed calm baseline
        calm_win = [_make_snapshot(1000 + i * 200, dominant='Neutral', hr_bpm=70, rmssd_ms=45.0) for i in range(15)]
        calm_res = analyzer.analyze(calm_win)
        self.assertTrue(calm_res['phase2_ready'])
        self.assertEqual(calm_res['state'], 'calm')
        self.assertGreaterEqual(calm_res['score'], 85.0)
        self.assertIn(calm_res['grade'], ('A', 'B'))

        # Stressed / road rage: Angry + elevated HR + low HRV + sharp jerk
        stressed_win = [
            _make_snapshot(
                5000 + i * 200,
                dominant='Angry',
                hr_bpm=106,
                rmssd_ms=14.0,
                gyro_mag=32.0,
                jerk=18.0,
            )
            for i in range(15)
        ]
        stress_res = analyzer.analyze(stressed_win)
        self.assertEqual(stress_res['state'], 'stressed')
        self.assertLess(stress_res['score'], calm_res['score'])
        self.assertTrue(stress_res['alerts'])

        # Distracted: face missing + high gyro yaw/turn
        distracted_win = [
            _make_snapshot(
                10000 + i * 200,
                face_detected=False,
                hr_bpm=73,
                rmssd_ms=38.0,
                gyro_mag=65.0,
                jerk=4.0,
            )
            for i in range(15)
        ]
        dist_res = analyzer.analyze(distracted_win)
        self.assertEqual(dist_res['state'], 'distracted')
        self.assertLess(dist_res['subscores']['attention_stability'], 70.0)

        # Drowsy: Sad/flat + dropping HR + head slump pitch change
        drowsy_win = [
            _make_snapshot(
                15000 + i * 200,
                dominant='Sad',
                hr_bpm=58 - (i // 5),
                rmssd_ms=50.0,
                gyro_mag=7.0,
                jerk=1.2,
                pitch=-18.0,
            )
            for i in range(15)
        ]
        drowsy_res = analyzer.analyze(drowsy_win)
        self.assertEqual(drowsy_res['state'], 'drowsy')
        self.assertLess(drowsy_res['score'], calm_res['score'])

    def test_insufficient_data_when_all_modalities_offline(self):
        analyzer = DrivePulseAnalyzer()
        offline = [
            _make_snapshot(1000, vision_stale=True, imu_connected=False, polar_connected=False)
        ]
        res = analyzer.analyze(offline)
        self.assertEqual(res['state'], 'insufficient_data')
        self.assertIsNone(res['score'])

    def test_session_scorecard_and_training_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage = SessionStorage(tmp)
            started = storage.start('driver_42', 'test drive')
            sid = started['session_id']

            storage.marker('calm', 'highway cruise')
            for i in range(15):
                snap = _make_snapshot(1000 + i * 500, dominant='Neutral', hr_bpm=72)
                snap['analysis'] = {'phase2_ready': False, 'score': None, 'state': 'raw_collection_only'}
                storage.record(snap)

            storage.marker('stressed', 'heavy traffic')
            for i in range(15):
                snap = _make_snapshot(9000 + i * 500, dominant='Angry', hr_bpm=104, rmssd_ms=15.0, jerk=15.0)
                snap['analysis'] = {'phase2_ready': False, 'score': None, 'state': 'raw_collection_only'}
                storage.record(snap)

            storage.stop()

            scorecard = summarize_session(Path(tmp) / sid)
            self.assertEqual(scorecard['session_id'], sid)
            self.assertEqual(scorecard['sample_count'], 30)
            self.assertIsNotNone(scorecard['overall_score'])
            self.assertIn(scorecard['grade'], ('A', 'B', 'C', 'D', 'F'))
            self.assertTrue(scorecard['risk_events'])

            X, y, groups = load_labeled_windows(Path(tmp), window_seconds=3.0, stride_seconds=1.0)
            self.assertGreater(len(X), 0)
            self.assertTrue(set(y).issubset(set(DRIVER_STATES)))
            self.assertEqual(groups[0], sid)

    def test_synthetic_generator_shape(self):
        X, y, groups = generate_synthetic_windows(samples_per_class=5, seed=7)
        self.assertEqual(len(X), 20)
        self.assertEqual(len(X[0]), len(FEATURE_NAMES))
        self.assertEqual(set(y), set(DRIVER_STATES))
        self.assertEqual(len(groups), 20)


if __name__ == '__main__':
    unittest.main()
