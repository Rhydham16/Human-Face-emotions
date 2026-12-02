"""Stock-Python compatibility layer for per-packet telemetry Features."""
import math
import statistics
import time
from collections import deque


class Features:
    """Computes rolling Polar HRV and IMU kinematic features from dict or model packets."""

    def __init__(self, window_seconds=60):
        self.window = window_seconds
        self.rr = deque(maxlen=10000)
        self.previous = None

    def update(self, packet, now=None):
        now = time.monotonic() if now is None else now
        raw = packet if isinstance(packet, dict) else packet.model_dump()
        polar = dict(raw['polar'])
        if not polar['connected'] or polar.get('contact') is False:
            self.rr.clear()
        else:
            for rr in polar.get('rr_intervals_ms') or ():
                self.rr.append((now, rr))
        while self.rr and now - self.rr[0][0] > self.window:
            self.rr.popleft()
        values = [v for _, v in self.rr]
        polar['hrv'] = {
            'rr_count': len(values),
            'hrv_available': len(values) > 1,
            'rmssd_ms': math.sqrt(statistics.mean([(b - a) ** 2 for a, b in zip(values, values[1:])])) if len(values) > 1 else None,
            'sdnn_ms': statistics.stdev(values) if len(values) > 1 else None,
            'mean_hr_bpm': 60000 / statistics.mean(values) if values else None,
        }
        imu_in = raw.get('imu')
        imu = dict(imu_in) if imu_in else None
        if imu:
            a = [imu[k] for k in ('ax', 'ay', 'az')]
            g = [imu[k] for k in ('gx', 'gy', 'gz')]
            stamp = raw['esp_timestamp_ms']
            dt = ((stamp - self.previous[0]) & 0xffffffff) / 1000 if self.previous else 0
            jerk = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, self.previous[1]))) / dt if self.previous and 0 < dt <= 1 else None
            self.previous = (stamp, a)
            imu.update(
                accel_magnitude=math.sqrt(sum(x * x for x in a)),
                gyro_magnitude=math.sqrt(sum(x * x for x in g)),
                jerk=jerk,
                pitch=math.degrees(math.atan2(-a[0], math.hypot(a[1], a[2]))),
                roll=math.degrees(math.atan2(a[1], a[2])),
            )
        else:
            self.previous = None
        return {'esp_timestamp_ms': raw['esp_timestamp_ms'], 'imu': imu, 'polar': polar}
