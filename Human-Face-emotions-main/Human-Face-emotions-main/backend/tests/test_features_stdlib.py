import math
import unittest
from backend.services.features import Features


def sample(stamp=0, rr=(), ax=0., connected=True):
    return dict(esp_timestamp_ms=stamp,imu=dict(ax=ax,ay=0.,az=9.80665,gx=0.,gy=0.,gz=0.),
        polar=dict(connected=connected,contact=True,hr_bpm=75,rr_intervals_ms=list(rr)))

class FeaturesTests(unittest.TestCase):
    def test_hrv_event_semantics_and_expiry(self):
        f=Features(window_seconds=2)
        result=f.update(sample(rr=[800.,900.,1000.]),now=0)
        self.assertEqual(result['polar']['hrv']['rmssd_ms'],100)
        self.assertEqual(result['polar']['hrv']['sdnn_ms'],100)
        self.assertAlmostEqual(result['polar']['hrv']['mean_hr_bpm'],60000/900)
        self.assertEqual(f.update(sample(40),now=.04)['polar']['hrv']['rr_count'],3)
        self.assertIsNone(f.update(sample(80),now=3)['polar']['hrv']['rmssd_ms'])
        f.update(sample(120,rr=[800.]),now=3.1)
        self.assertEqual(f.update(sample(160,connected=False),now=3.2)['polar']['hrv']['rr_count'],0)

    def test_imu_and_rollover(self):
        f=Features()
        first=f.update(sample(0xfffffff0),now=0)
        self.assertIsNone(first['imu']['jerk'])
        self.assertEqual(first['imu']['pitch'],0)
        result=f.update(sample(24,ax=1.),now=.04)['imu']
        self.assertAlmostEqual(result['jerk'],25)
        self.assertAlmostEqual(result['accel_magnitude'],math.hypot(1,9.80665))
        self.assertEqual(result['gyro_magnitude'],0)
        self.assertIsNone(f.update(sample(1),now=.08)['imu']['jerk'])

    def test_missing_imu_and_no_rr(self):
        f=Features()
        p=sample()
        p['imu']=None
        result=f.update(p,now=0)
        self.assertIsNone(result['imu'])
        self.assertIsNone(result['polar']['hrv']['mean_hr_bpm'])
        self.assertEqual(result['polar']['hrv']['rr_count'],0)
