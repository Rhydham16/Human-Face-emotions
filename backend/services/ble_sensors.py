"""Separate BLE sources: ESP32 watch motion and Polar Verity heart rate.

Watch layouts follow the existing ryde-sense ESP32 watch parser. No firmware
writes or companion commands are sent. Legacy packet units require configuration.
"""
import asyncio
import json
import math
import re
import struct
import sys
import time

from .telemetry import IMU, Polar

WATCH_UUID = '0000ffe1-0000-1000-8000-00805f9b34fb'
HR_UUID = '00002a37-0000-1000-8000-00805f9b34fb'


def matches_name(name, role, side='auto'):
    name = re.sub(r'[-_\s]+', ' ', name or '').strip().casefold()
    if role == 'watch':
        return name in ({'esp32 watch', 'esp32 watch right', 'esp32 watch left'}
                        if side == 'auto' else {f'esp32 watch {side}'})
    return name in {'polar verity', 'polar sense'} or name.startswith(('polar verity ', 'polar sense '))


async def scan_ble_devices(timeout=4.0, watch_side='auto'):
    """Scan nearby BLE peripherals and tag recognized ESP32 Watch / Polar Verity devices."""
    try:
        from bleak import BleakScanner
        discovered = await BleakScanner.discover(timeout=timeout, return_adv=True)
    except Exception as exc:
        return {'devices': [], 'bluetooth_available': False, 'error': str(exc)}

    devices = []
    for entry in discovered.values():
        device, adv = entry if isinstance(entry, tuple) else (entry, None)
        name = (getattr(adv, 'local_name', None) or device.name or '').strip()
        role = (
            'watch' if matches_name(name, 'watch', watch_side)
            else ('polar' if matches_name(name, 'polar') else None)
        )
        if not name and role is None:
            continue
        rssi = getattr(adv, 'rssi', None)
        devices.append({
            'name': name or device.address,
            'address': device.address,
            'rssi': rssi if isinstance(rssi, int) else None,
            'role': role,
        })

    devices.sort(key=lambda d: (0 if d['role'] else 1, -(d['rssi'] if d['rssi'] is not None else -999), d['name']))
    return {'devices': devices, 'bluetooth_available': True, 'error': None}


def parse_watch(data, settings, now_ms):
    data = bytes(data)
    stamp = now_ms & 0xffffffff
    v2 = False
    if b',' in data and all(b in (10, 13) or 32 <= b <= 126 for b in data):
        values = [float(v.strip()) for v in data.decode('ascii').strip().split(',')]
        if len(values) == 7:
            timestamp = values.pop(0)
            if not math.isfinite(timestamp) or not timestamp.is_integer() or not 0 <= timestamp <= 0xffffffff:
                raise ValueError('Invalid watch timestamp')
            stamp = int(timestamp)
        if len(values) != 6:
            raise ValueError('Watch must supply all six IMU axes')
    elif len(data) == 32:
        v2 = True
        stamp = struct.unpack_from('<I', data)[0]
        values = list(struct.unpack_from('<6f', data, 7))
    elif len(data) == 28:
        stamp, *values = struct.unpack('<I6f', data)
    elif len(data) == 24:
        values = list(struct.unpack('<6f', data))
    else:
        raise ValueError(f'Unsupported watch packet ({len(data)} bytes); expected six-axis telemetry')
    accel = 'mps2' if v2 else settings.watch_accel_unit
    gyro = 'radps' if v2 else settings.watch_gyro_unit
    if accel == 'unknown' or gyro == 'unknown':
        raise ValueError('Legacy watch units unknown: set WATCH_ACCEL_UNIT=mps2|g and WATCH_GYRO_UNIT=radps|dps to match installed firmware')
    values = [v * (9.80665 if accel == 'g' else 1) for v in values[:3]] + [
        math.degrees(v) if gyro == 'radps' else v for v in values[3:]]
    return stamp, IMU.model_validate(dict(zip(('ax', 'ay', 'az', 'gx', 'gy', 'gz'), values))).model_dump()


def parse_hr(data):
    if not data:
        raise ValueError('Empty heart-rate measurement')
    flags, offset = data[0], 1

    def read(size):
        nonlocal offset
        if offset + size > len(data):
            raise ValueError('Truncated heart-rate measurement')
        value = int.from_bytes(data[offset:offset + size], 'little')
        offset += size
        return value

    hr = read(2 if flags & 1 else 1)
    contact = bool(flags & 2) if flags & 4 else None
    energy = read(2) if flags & 8 else None
    rr = []
    if flags & 16:
        if offset == len(data):
            raise ValueError('Missing RR intervals')
        while offset < len(data):
            rr.append(read(2) * 1000 / 1024)
    if offset != len(data) or any(not 250 <= r <= 2500 for r in rr):
        raise ValueError('Invalid heart-rate measurement')
    return Polar(connected=True, hr_bpm=hr, contact=contact,
                 energy_expended=energy, rr_intervals_ms=rr, measurement_age_ms=0).model_dump()


class BLESensors:
    def __init__(self, telemetry):
        self.telemetry = telemetry
        self.settings = telemetry.settings
        self.imu = None
        self.stamp = 0
        self.watch_time = self.polar_time = None
        self.polar = {'connected': False}
        self.scan_lock = None
        self.ble_lock = None
        self.devices = {role: dict(connected=False, name=None, address=None, error=None, packets=0)
                        for role in ('watch', 'polar')}
        telemetry.status['devices'] = self.devices

    def publish(self):
        now = time.monotonic()
        watch_live = self.watch_time is not None and now - self.watch_time < self.settings.stale_seconds
        polar_ble_open = bool(self.devices['polar'].get('connected'))
        polar_hold = max(self.settings.stale_seconds, 10.0) if polar_ble_open else self.settings.stale_seconds
        polar_live = self.polar_time is not None and now - self.polar_time < polar_hold
        if polar_live:
            polar = dict(self.polar)
            polar['measurement_age_ms'] = int((now - self.polar_time) * 1000)
        elif polar_ble_open:
            polar = {'connected': True, 'hr_bpm': None, 'rr_intervals_ms': [], 'contact': False, 'measurement_age_ms': None}
        else:
            polar = {'connected': False}
        # Do not replay an IMU sample on HR notifications: this would corrupt jerk.
        self.telemetry.accept(json.dumps(dict(esp_timestamp_ms=self.stamp,
                                              imu=self.imu if watch_live else None, polar=polar)))
        self.polar['rr_intervals_ms'] = []

    def notification(self, role, data):
        try:
            if role == 'watch':
                self.stamp, self.imu = parse_watch(data, self.settings, int(time.monotonic() * 1000))
                self.watch_time = time.monotonic()
                self.devices['watch']['packets'] = self.devices['watch'].get('packets', 0) + 1
                self.publish()
            else:
                polar = parse_hr(data)
                # Preserve every beat until the next watch packet, bounded by schema.
                polar['rr_intervals_ms'] = (self.polar.get('rr_intervals_ms', []) + polar['rr_intervals_ms'])[-128:]
                self.polar, self.polar_time = polar, time.monotonic()
                self.devices['polar']['packets'] = self.devices['polar'].get('packets', 0) + 1
                if self.watch_time is None or self.polar_time - self.watch_time >= self.settings.stale_seconds:
                    self.publish()
            self.devices[role]['error'] = None
        except (ValueError, TypeError, struct.error) as exc:
            self.telemetry.status['invalid_packets'] += 1
            self.devices[role]['error'] = str(exc)

    async def connect(self, role):
        from bleak import BleakClient, BleakScanner
        if self.ble_lock is None:
            self.ble_lock = asyncio.Lock()
            self.scan_lock = self.ble_lock
        state = self.devices[role]
        address = getattr(self.settings, f'{role}_address')
        while True:
            disconnected = asyncio.Event()
            locked = False
            try:
                await self.ble_lock.acquire()
                locked = True
                device = await BleakScanner.find_device_by_filter(
                    lambda d, a: (d.address.casefold() == address.casefold()) if address else
                    matches_name(a.local_name or d.name, role, self.settings.watch_side), timeout=8)
                if device is None:
                    raise RuntimeError(f'{role} not found; turn on Bluetooth and sensor broadcasting')
                state.update(name=device.name, address=device.address)
                try:
                    kwargs = {'disconnected_callback': lambda _: disconnected.set(), 'timeout': 15.0}
                    if sys.platform == 'win32':
                        kwargs['winrt'] = {'use_cached_services': False}
                    client = BleakClient(device, **kwargs)
                except TypeError:
                    client = BleakClient(device)
                async with client:
                    await client.start_notify(WATCH_UUID if role == 'watch' else HR_UUID,
                                              lambda _, data: self.notification(role, data))
                    state.update(connected=True, error=None)
                    if role == 'polar':
                        self.publish()
                    self.ble_lock.release()
                    locked = False
                    while client.is_connected and not disconnected.is_set():
                        await asyncio.sleep(.25)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state['error'] = str(exc)
            finally:
                if locked:
                    self.ble_lock.release()
                state['connected'] = False
                if role == 'watch':
                    self.watch_time, self.imu = None, None
                    self.telemetry.features.previous = None
                else:
                    self.polar_time, self.polar = None, {'connected': False}
            await asyncio.sleep(2.5)

    async def monitor(self):
        while True:
            # Maintain Polar-only operation and expire sensors independently.
            if self.watch_time is None or time.monotonic() - self.watch_time >= self.settings.stale_seconds:
                self.publish()
            await asyncio.sleep(.2)

    async def run(self):
        # Import before spawning tasks so a missing dependency reaches /health.
        import bleak  # noqa: F401
        tasks = [asyncio.create_task(self.connect(role)) for role in self.devices]
        tasks.append(asyncio.create_task(self.monitor()))
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
