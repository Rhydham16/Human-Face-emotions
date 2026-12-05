import asyncio
import math
import struct
from types import SimpleNamespace

import pytest

from backend.config import Settings
from backend.services.ble_sensors import BLESensors, matches_name, parse_hr, parse_watch
from backend.services.telemetry import Telemetry


@pytest.mark.parametrize('name', ['ESP32 Watch Right', 'esp32-watch-left', 'ESP32_WATCH_RIGHT', 'ESP32-Watch'])
def test_watch_names(name):
    assert matches_name(name, 'watch')
    assert not matches_name(name, 'polar')


def test_role_and_side_selection():
    assert not matches_name('ESP32 Watch Left', 'watch', 'right')
    assert not matches_name('ESP32 Watch Right extra', 'watch')
    assert matches_name('Polar Verity Sense ABC123', 'polar')
    assert not matches_name('Polar H10', 'polar')
    assert not matches_name('Polar Verity Sense', 'watch')


def v2(stamp=1000):
    return struct.pack('<IHB6fB', stamp, 1, 0, 0, 0, 9.80665, 0, 0, math.pi, 90)


def test_v2_units_and_timestamp():
    stamp, imu = parse_watch(v2(), Settings(), 0)
    assert stamp == 1000
    assert imu['az'] == pytest.approx(9.80665)
    assert imu['gz'] == pytest.approx(180)


@pytest.mark.parametrize('data', [struct.pack('<6f', 0, 0, 1, 0, 0, 90),
                                  struct.pack('<I6f', 123, 0, 0, 1, 0, 0, 90),
                                  b'0,0,1,0,0,90', b'123,0,0,1,0,0,90'])
def test_legacy_formats_require_units(data):
    with pytest.raises(ValueError, match='units unknown'):
        parse_watch(data, Settings(), 0)
    _, imu = parse_watch(data, Settings(watch_accel_unit='g', watch_gyro_unit='dps'), 0)
    assert imu['az'] == pytest.approx(9.80665)
    assert imu['gz'] == 90


@pytest.mark.parametrize('data', [b'', b'1,2,3', struct.pack('<6f', 0, 0, float('nan'), 0, 0, 0)])
def test_invalid_watch(data):
    with pytest.raises(ValueError):
        parse_watch(data, Settings(watch_accel_unit='g', watch_gyro_unit='dps'), 0)


def test_hr_fields():
    assert parse_hr(bytes([0, 72]))['rr_intervals_ms'] == []
    result = parse_hr(bytes([0x1f]) + struct.pack('<HHHH', 300, 20, 1024, 512))
    assert result['hr_bpm'] == 300
    assert result['contact'] is True
    assert result['energy_expended'] == 20
    assert result['rr_intervals_ms'] == [1000, 500]


@pytest.mark.parametrize('data', [b'', b'\x01\x48', b'\x10\x48', b'\x10\x48\x00', b'\x00\x48\x01'])
def test_invalid_hr(data):
    with pytest.raises(ValueError):
        parse_hr(data)


def test_independent_sources_staleness_and_single_rr(monkeypatch):
    now = [10.0]
    monkeypatch.setattr('backend.services.ble_sensors.time.monotonic', lambda: now[0])
    received = []
    adapter = BLESensors(Telemetry(Settings(), received.append))
    adapter.notification('watch', v2())
    adapter.notification('polar', bytes([0x10, 72, 0, 4]))
    adapter.notification('watch', v2(1040))
    assert received[-1]['polar']['rr_intervals_ms'] == [1000]
    adapter.notification('watch', v2(1080))
    assert received[-1]['polar']['rr_intervals_ms'] == []
    now[0] += 4
    adapter.notification('polar', bytes([0, 80]))
    assert received[-1]['imu'] is None
    assert received[-1]['polar']['hr_bpm'] == 80
    now[0] += 4
    adapter.notification('watch', v2(9000))
    assert received[-1]['imu'] is not None
    assert received[-1]['polar']['connected'] is False


def test_ble_subscription_and_cleanup(monkeypatch):
    import sys
    calls = []

    class Scanner:
        @staticmethod
        async def find_device_by_filter(predicate, timeout):
            device = SimpleNamespace(name='ESP32 Watch Right', address='watch-id')
            assert predicate(device, SimpleNamespace(local_name=device.name))
            return device

    class Client:
        def __init__(self, device):
            self.is_connected = True
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            calls.append('closed')
        async def start_notify(self, uuid, callback):
            calls.append(uuid)
            callback(None, v2())

    monkeypatch.setitem(sys.modules, 'bleak', SimpleNamespace(BleakClient=Client, BleakScanner=Scanner))

    async def exercise():
        adapter = BLESensors(Telemetry(Settings(), lambda _: None))
        task = asyncio.create_task(adapter.connect('watch'))
        await asyncio.sleep(.01)
        assert adapter.devices['watch']['connected']
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert adapter.watch_time is None
        assert not adapter.devices['watch']['connected']
    asyncio.run(exercise())
    assert calls == ['0000ffe1-0000-1000-8000-00805f9b34fb', 'closed']


def test_ble_health_does_not_mark_missing_watch_connected(tmp_path):
    from backend.services.aggregator import Aggregator
    from backend.services.storage import SessionStorage
    aggregator = Aggregator(Settings(), SessionStorage(tmp_path))
    telemetry = Telemetry(Settings(), aggregator.set_telemetry)
    adapter = BLESensors(telemetry)
    adapter.publish()
    health = aggregator.snapshot()['health']
    assert not health['esp_connected']
    assert not health['imu_connected']
    assert not health['polar_connected']
    adapter.notification('polar', bytes([0, 72]))
    health = aggregator.snapshot()['health']
    assert health['polar_connected']
    assert not health['esp_connected']
    adapter.notification('watch', v2())
    assert aggregator.snapshot()['health']['imu_connected']
