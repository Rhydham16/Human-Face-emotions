"""Cross-component regressions runnable without third-party packages."""
import asyncio
import ast
import contextlib
import importlib.util
import io
import json
import math
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.ml import train_driver_model as trainer
from backend.services.aggregator import Aggregator
from backend.services.features import Features
from backend.services.phase2_analyzer import DrivePulseAnalyzer, summarize_session
from backend.services.storage import SessionStorage
from backend.services.vision import LABELS, empty_vision
from backend.services.window_features import FEATURE_NAMES, extract_window_features, vectorize_features
from backend.tests.test_phase2_stdlib import _make_snapshot

ROOT = Path(__file__).resolve().parents[2]

class FakePipeline:
    classes_ = ['calm', 'distracted', 'drowsy', 'stressed']
    n_features_in_ = len(FEATURE_NAMES)

    def predict_proba(self, rows):
        self.rows = rows
        return [[.8, .1, .05, .05]]


def bundle(pipeline):
    return dict(pipeline=pipeline, classes=pipeline.classes_, feature_names=list(FEATURE_NAMES),
                metadata={'feature_contract': 'window_v2_no_baseline', 'synthetic_bootstrap': True})

class AuditTests(unittest.TestCase):
    def test_hrv_expiry_disconnect_and_contact(self):
        first = _make_snapshot(1000)
        absent = _make_snapshot(1100, rmssd_ms=None)
        for last in [absent, _make_snapshot(1100, polar_connected=False)]:
            result = extract_window_features([first, last])
            self.assertFalse(result['meta']['hrv_available'])
            self.assertIsNone(result['features']['rmssd_ms'])
            self.assertIsNone(result['features']['sdnn_ms'])
            self.assertFalse(DrivePulseAnalyzer().analyze([first,last])['modalities_used']['hrv'])
        absent['polar']['contact'] = False
        self.assertEqual(extract_window_features([absent])['meta']['polar_samples'], 0)

    def test_packet_features_no_invented_rr(self):
        f = Features(window_seconds=1)
        packet = _make_snapshot(1000)
        packet['polar']['rr_intervals_ms'] = []
        result = f.update(packet, now=0)
        self.assertFalse(result['polar']['hrv']['hrv_available'])
        self.assertIsNone(result['polar']['hrv']['rmssd_ms'])
        packet['polar']['rr_intervals_ms'] = [800., 900.]
        self.assertTrue(f.update(packet, now=.1)['polar']['hrv']['hrv_available'])
        packet['polar']['rr_intervals_ms'] = []
        self.assertFalse(f.update(packet, now=2)['polar']['hrv']['hrv_available'])

    def test_ml_reload_and_feature_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.joblib'
            path.touch()
            pipeline = FakePipeline()
            fake_joblib = types.SimpleNamespace(load=lambda _: bundle(pipeline))
            with patch.dict('sys.modules', {'joblib': fake_joblib}):
                analyzer = DrivePulseAnalyzer(model_path=path)
                result = []
                thread = threading.Thread(target=lambda: result.append(analyzer.reload_model()), daemon=True)
                thread.start()
                thread.join(2)
                self.assertFalse(thread.is_alive(), 'reload_model deadlocked')
                self.assertTrue(result[0]['model_loaded'])
                window = [_make_snapshot(1000+i*200, hr_bpm=90+i, pitch=10+i) for i in range(4)]
                analyzer._baseline_hr = 60
                analyzer._baseline_pitch = -10
                output = analyzer.analyze(window)
                self.assertEqual(output['model_mode'], 'ml')
                self.assertEqual(output['state'], 'calm')
                expected = vectorize_features(extract_window_features(window)['features'])
                for actual, wanted in zip(pipeline.rows[0], expected):
                    self.assertTrue((math.isnan(actual) and math.isnan(wanted)) or actual == wanted)
                self.assertAlmostEqual(sum(output['state_probabilities'].values()), 1)
                path.unlink()
                self.assertFalse(analyzer.reload_model()['model_loaded'])
                self.assertEqual(analyzer.status()['model_metadata'], {})

    def test_incompatible_model_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.joblib'
            path.touch()
            for key, value in [('feature_names', list(reversed(FEATURE_NAMES))), ('metadata', {}), ('classes', ['stressed'])]:
                artifact = bundle(FakePipeline())
                artifact[key] = value
                with patch.dict('sys.modules', {'joblib': types.SimpleNamespace(load=lambda _: artifact)}):
                    analyzer = DrivePulseAnalyzer(model_path=path)
                    self.assertFalse(analyzer.status()['model_loaded'])
                    self.assertTrue(analyzer.status()['model_load_error'])

    def test_training_uses_shared_extractor_and_baseline_independent_features(self):
        self.assertIs(trainer.extract_window_features, extract_window_features)
        self.assertIs(trainer.FEATURE_NAMES, FEATURE_NAMES)
        with patch.object(trainer, 'extract_window_features', wraps=extract_window_features) as extract:
            trainer.generate_synthetic_windows(samples_per_class=1)
            self.assertEqual(extract.call_count, 4)
            for call in extract.call_args_list:
                self.assertEqual(call.kwargs, {})

    def test_scorecard_phase1_phase2_empty_shape_and_stale_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream = root/'multimodal_stream.jsonl'
            stream.write_text('')
            empty = summarize_session(root)
            raw = _make_snapshot(1000)
            raw['analysis'] = {'phase2_ready': False, 'score': None}
            stream.write_text(json.dumps(raw)+'\n')
            replayed = summarize_session(root)
            self.assertIsNotNone(replayed['overall_score'])
            self.assertEqual(set(empty), set(replayed))
            raw['analysis'] = {'phase2_ready': True, 'score': 12, 'state': 'stressed', 'alerts': ['recorded']}
            raw['health'].update(vision_stale=True, polar_connected=False)
            stream.write_text(json.dumps(raw)+'\n')
            recorded = summarize_session(root)
            self.assertEqual(recorded['overall_score'], 12)
            self.assertIsNone(recorded['hr_summary']['mean_bpm'])
            self.assertFalse(recorded['hr_summary']['hrv_available'])
            self.assertEqual(sum(recorded['emotion_distribution'].values()), 0)
            raw['analysis'].update(score=None, state='insufficient_data')
            stream.write_text(json.dumps(raw)+'\n')
            self.assertIsNone(summarize_session(root)['overall_score'])

    def test_session_boundary_drops_inflight_previous_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage = SessionStorage(tmp)
            storage.start()
            old = storage.info()
            storage.stop()
            storage.start()
            storage.record({'host_timestamp_ms': 1, 'session': old})
            storage.record({'host_timestamp_ms': 2, 'session': None})
            self.assertEqual(storage.stop()['sample_count'], 0)

    def test_legacy_preprocessing_and_class_order_static(self):
        tree = ast.parse((ROOT/'main.py').read_text())
        labels = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'emotion_labels' for t in node.targets))
        self.assertEqual(LABELS, labels)
        self.assertEqual(set(empty_vision()['probabilities']), set(labels))
        for filename in ['main.py', 'backend/services/vision.py']:
            source = (ROOT/filename).read_text().replace(' ', '')
            for token in ['cv2.COLOR_BGR2GRAY', '(48,48)', 'cv2.INTER_AREA', "/255.0"]:
                self.assertIn(token, source)

    def test_firmware_transport_and_units_static(self):
        config = (ROOT/'firmware/esp32_s3_hub/include/config.h').read_text()
        for definition in ['SERIAL_BAUD 115200', 'UDP_PORT 8766', 'IMU_HZ 25']:
            self.assertIn(definition, config)
        imu = (ROOT/'firmware/esp32_s3_hub/include/imu.h').read_text()
        self.assertIn('16384.f*9.80665f', imu)
        self.assertIn('/131.f', imu)
        ini = (ROOT/'firmware/esp32_s3_hub/platformio.ini').read_text()
        self.assertIn('NimBLE-Arduino@', ini)
        self.assertIn('ArduinoJson@', ini)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ['sklearn','joblib','numpy']),
                         'scikit-learn/joblib/NumPy not installed')
    def test_real_bootstrap_train_reload_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)/'model.joblib'
            with contextlib.redirect_stdout(io.StringIO()):
                trainer.main(['--sessions-dir', tmp, '--bootstrap-synthetic',
                              '--synthetic-samples-per-class', '20', '--output', str(model)])
            analyzer = DrivePulseAnalyzer(model_path=model)
            self.assertTrue(analyzer.reload_model()['model_loaded'])
            self.assertEqual(analyzer.analyze([_make_snapshot(1000)])['model_mode'], 'ml')

class AggregatorAuditTests(unittest.IsolatedAsyncioTestCase):
    async def test_simulated_tick_recording_events_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = types.SimpleNamespace(buffer_seconds=2, tick_hz=25, stale_seconds=3, simulate=True)
            storage = SessionStorage(tmp)
            storage.start()
            aggregator = Aggregator(settings, storage, DrivePulseAnalyzer())
            aggregator.set_telemetry(Features().update(_make_snapshot(1000)))
            queue = asyncio.Queue(maxsize=1)
            aggregator.subscribers.add(queue)
            task = asyncio.create_task(aggregator.run())
            try:
                state = await asyncio.wait_for(queue.get(), 2)
                self.assertEqual(len(state['telemetry_events']), 1)
                self.assertTrue(state['analysis']['phase2_ready'])
                self.assertFalse(state['analysis']['modalities_used']['hrv'])
                self.assertTrue(state['health']['imu_connected'])
                state2 = await asyncio.wait_for(queue.get(), 2)
                self.assertEqual(state2['telemetry_events'], [])
                self.assertEqual(storage.info()['sample_count'], 2)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                summary = storage.stop()
            self.assertEqual(len(Path(summary['files']['jsonl']).read_text().splitlines()), 2)
