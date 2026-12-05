import asyncio
import copy
import time
from collections import deque
from .analyzer_base import RawCollectionAnalyzer
from .vision import empty_vision

class Aggregator:
    def __init__(self, settings, storage, analyzer=None):
        self.settings, self.storage = settings, storage
        self.analyzer = analyzer or RawCollectionAnalyzer()
        self.buffer = deque(maxlen=max(1,int(settings.buffer_seconds*settings.tick_hz)))
        self.vision = empty_vision()
        self.telemetry = {'esp_timestamp_ms': None,'imu': None,'polar': None}
        self.vision_time = self.telemetry_time = None
        self.latest = {}
        self.subscribers = set()
        self.pending_events = deque(maxlen=2000)
        self.dropped_events = 0

    def set_vision(self, value):
        self.vision, self.vision_time = value, time.monotonic()

    def reset_sensors(self):
        self.vision = empty_vision()
        self.telemetry = {'esp_timestamp_ms': None, 'imu': None, 'polar': None}
        self.vision_time = self.telemetry_time = None
        self.pending_events.clear()

    def set_telemetry(self, value):
        self.telemetry, self.telemetry_time = value, time.monotonic()
        if len(self.pending_events) == self.pending_events.maxlen:
            self.dropped_events += 1
        self.pending_events.append(dict(host_timestamp_ms=int(time.time()*1000), **copy.deepcopy(value)))

    def snapshot(self):
        now = time.monotonic()
        age = lambda stamp: (now-stamp)*1000 if stamp is not None else None
        va,ta = age(self.vision_time),age(self.telemetry_time)
        connected = ta is not None and ta<self.settings.stale_seconds*1000
        polar = self.telemetry['polar']
        polar_age = polar.get('measurement_age_ms') if polar else None
        polar_limit = max(self.settings.stale_seconds * 1000, 10000 if not self.settings.simulate and getattr(self.settings, 'transport', '') == 'ble' else 0)
        polar_live = bool(connected and polar and polar['connected'] and (polar_age is None or polar_age+ta<polar_limit))
        return dict(host_timestamp_ms=int(time.time()*1000),**copy.deepcopy(self.telemetry),
            vision=copy.deepcopy(self.vision),health=dict(vision_stale=va is None or va>self.settings.stale_seconds*1000,
            imu_connected=connected and self.telemetry['imu'] is not None,
            esp_connected=connected and (self.settings.simulate or getattr(self.settings, 'transport', 'serial') != 'ble' or self.telemetry['imu'] is not None),polar_connected=polar_live,
            vision_age_ms=va,telemetry_age_ms=ta,simulation=self.settings.simulate,dropped_events=self.dropped_events),session=self.storage.info())

    async def run(self):
        deadline = time.monotonic()
        while True:
            if self.settings.simulate:
                vision = empty_vision()
                vision.update(simulated=True, face_detected=True, face_count=1,
                    probabilities={k:float(k=='Neutral') for k in vision['probabilities']}, dominant_emotion='Neutral',confidence=1.,
                    face_box=dict(x=.3,y=.2,w=.4,h=.6),face_center=dict(x=.5,y=.5),face_offset=dict(x=0.,y=0.))
                self.set_vision(vision)
            snapshot = self.snapshot()
            snapshot['telemetry_events'] = list(self.pending_events)
            self.pending_events.clear()
            window = copy.deepcopy(list(self.buffer)) + [copy.deepcopy(snapshot)]
            try:
                snapshot['analysis'] = await asyncio.to_thread(self.analyzer.analyze, window)
            except Exception as exc:
                snapshot['analysis'] = dict(phase2_ready=False,score=None,state='analyzer_error',error=str(exc))
            self.latest = snapshot
            self.buffer.append(snapshot)
            try:
                await asyncio.to_thread(self.storage.record,snapshot)
            except OSError as exc:
                self.storage.error = str(exc)
            for queue in self.subscribers:
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(snapshot)
            deadline += 1/self.settings.tick_hz
            await asyncio.sleep(max(0,deadline-time.monotonic()))
            if deadline<time.monotonic()-1/self.settings.tick_hz:
                deadline=time.monotonic()
