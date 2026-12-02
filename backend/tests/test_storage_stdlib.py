"""Runs with stock Python: python3 -m unittest backend.tests.test_storage_stdlib"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from backend.services.storage import SessionStorage

class StorageTests(unittest.TestCase):
    def test_roundtrip_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage=SessionStorage(tmp)
            with self.assertRaises(ValueError): storage.stop()
            with self.assertRaises(ValueError): storage.marker('calm')
            started=storage.start('driver','notes')
            with self.assertRaises(ValueError): storage.start()
            marker=storage.marker('drowsy','ground truth')
            storage.record(dict(host_timestamp_ms=123,esp_timestamp_ms=45,vision={'face_detected':False},imu=None,polar=None,health={},analysis={},session=storage.info()))
            summary=storage.stop()
            self.assertEqual(summary['sample_count'],1)
            self.assertEqual(summary['markers'],[marker])
            self.assertIsNone(storage.info())
            row=json.loads(Path(summary['files']['jsonl']).read_text())
            self.assertEqual(row['label'],'drowsy')
            with Path(summary['files']['csv']).open() as source:
                rows=list(csv.DictReader(source))
            self.assertEqual(json.loads(rows[0]['vision']),{'face_detected':False})
            self.assertEqual(storage.list_sessions()[0]['session_id'],started['session_id'])
            self.assertGreaterEqual(summary['duration_seconds'],0)

if __name__=='__main__': unittest.main()
