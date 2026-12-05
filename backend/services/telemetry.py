"""Bounded, strict telemetry parsing and event-based feature extraction."""
import asyncio
import json
import math
import random
import socket
import time
from .features import Features
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, strict=True)

class IMU(StrictModel):
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float

class Polar(StrictModel):
    connected: bool
    hr_bpm: Optional[int] = Field(None, ge=0, le=65535)
    rr_intervals_ms: list[float] = Field(default_factory=list, max_length=128)
    contact: Optional[bool] = None
    energy_expended: Optional[int] = Field(None, ge=0, le=65535)
    measurement_age_ms: Optional[int] = Field(None, ge=0)

class Packet(StrictModel):
    esp_timestamp_ms: int = Field(ge=0, le=4294967295)
    imu: Optional[IMU]
    polar: Polar


def parse_packet(data):
    if len(data) > 16384:
        raise ValueError('telemetry packet too large')
    packet = Packet.model_validate_json(data)
    if any(not 250 <= rr <= 2500 for rr in packet.polar.rr_intervals_ms):
        raise ValueError('RR outside supported 250–2500 ms range')
    return packet

class Telemetry:
    def __init__(self, settings, callback):
        self.settings, self.callback = settings, callback
        self.features = Features(settings.hrv_seconds)
        self.status = {'connected': False, 'error': None, 'invalid_packets': 0}

    def accept(self, data):
        try:
            result = self.features.update(parse_packet(data))
        except (ValueError, TypeError):
            self.status['invalid_packets'] += 1
            return
        self.status.update(connected=True, error=None)
        self.callback(result)

    async def run(self):
        while True:
            try:
                if self.settings.simulate:
                    await self.simulate()
                elif self.settings.transport == 'ble':
                    from .ble_sensors import BLESensors
                    await BLESensors(self).run()
                elif self.settings.transport == 'udp':
                    await self.udp()
                elif self.settings.transport == 'websocket':
                    import websockets
                    async with websockets.connect(self.settings.websocket_url, max_size=16384) as ws:
                        async for message in ws:
                            self.accept(message)
                else:
                    import serial
                    port = await asyncio.to_thread(serial.Serial, self.settings.serial_port, self.settings.serial_baud, timeout=.2)
                    try:
                        buffered = b''
                        dropping = False
                        while True:
                            part = await asyncio.to_thread(port.read_until, b'\n', 16385)
                            buffered += part
                            if len(buffered) > 16384:
                                dropping = True
                                buffered = b''
                            if part.endswith(b'\n'):
                                if not dropping:
                                    self.accept(buffered)
                                else:
                                    self.status['invalid_packets'] += 1
                                buffered, dropping = b'', False
                    finally:
                        port.close()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.status.update(connected=False, error=str(exc))
            await asyncio.sleep(1)

    async def udp(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        try:
            sock.bind((self.settings.udp_host, self.settings.udp_port))
            while True:
                data, _ = await asyncio.get_running_loop().sock_recvfrom(sock, 16385)
                self.accept(data)
        finally:
            sock.close()

    async def simulate(self):
        start = time.monotonic()
        next_beat = 0
        hr = 72
        while True:
            t = time.monotonic()-start
            rr = []
            if t >= next_beat:
                interval = 830+35*math.sin(t/4)+random.uniform(-10,10)
                rr = [interval]
                hr = round(60000/interval)
                next_beat = t+interval/1000
            self.accept(json.dumps({'esp_timestamp_ms': int(t*1000)&0xffffffff,
                'imu': dict(ax=.15*math.sin(t),ay=.12*math.cos(t),az=9.80665+.03*math.sin(2*t),gx=math.sin(t),gy=.5*math.cos(t),gz=.2*math.sin(t)),
                'polar': dict(connected=True,hr_bpm=hr,rr_intervals_ms=rr,contact=True,measurement_age_ms=0)}))
            await asyncio.sleep(.04)
