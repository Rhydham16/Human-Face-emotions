# DrivePulse ESP32-S3 hub

Arduino-framework PlatformIO project for ESP32-S3 DevKitC-1. Dependencies are pinned in
`platformio.ini`: Espressif32 platform 6.9.0, NimBLE-Arduino 2.3.6, ArduinoJson 7.4.2.
Wire, WiFi and WiFiUDP come with the Arduino ESP32 core. Install dependencies only
when you choose to do so; a first PlatformIO build may download them.

## Wiring and configuration

| MPU6050 breakout | ESP32-S3 default |
|---|---|
| VCC | 3.3 V |
| GND | GND |
| SDA | GPIO 8 |
| SCL | GPIO 9 |
| AD0 | GND (address 0x68; use 0x69 if high) |

Check your board's actual pinout and breakout voltage requirements. Configure pins,
address and sample rate (20–50 Hz; default 25) in `include/config.h`. The MPU6050
is configured for ±2 g and ±250 deg/s; output units are m/s² and deg/s. The
`ImuDriver` interface exposes `begin()` and `read()`; implement it for another sensor
and replace the global driver instance. A failed sensor produces `imu: null` and is
retried every two seconds. Pitch/roll are calculated on the host from acceleration.

Connect the board's native USB port to the laptop. Serial emits one JSON object per
line at 115200 baud; set both firmware and backend to 921600 if desired. Native USB
CDC is enabled in the build flags. Bootloader/debug output may appear during boot;
the backend counts and ignores malformed lines.

## Polar connection

Power on the Verity Sense in heart-rate broadcasting mode and wear it according to
its instructions. The hub actively scans for the configured name prefix and service
0x180D, connects to characteristic 0x2A37, and subscribes to notifications. It retries
after connection failures/disconnects. BLE connection work runs in its own FreeRTOS
task so it does not pause IMU sampling. If several armbands match, the first match
wins; narrow the name prefix for a particular device.

The parser supports 8/16-bit BPM, contact-supported/detected bits, optional energy
expended (kJ), and every RR value, converted from 1/1024 seconds to milliseconds.
Contact is `null` if unsupported. RR intervals are optional in the BLE protocol;
do not assume your Verity Sense exposes them. No RR means HRV stays unavailable.
Pending RR values are emitted once and then cleared, not repeated at the IMU rate.
A bounded 128-value queue avoids unbounded growth. `measurement_age_ms` indicates
age of the most recent HR notification, separately from BLE connection status.

## Build / flash

After approving/installing the listed toolchain and libraries yourself:

```sh
cd firmware/esp32_s3_hub
pio run
pio run --target upload --upload-port /dev/cu.usbmodemYOUR_DEVICE
pio device monitor --port /dev/cu.usbmodemYOUR_DEVICE --baud 115200
```

Close the serial monitor before the backend opens the port. For Arduino IDE, use an
ESP32-S3 board with USB CDC enabled, copy `src/main.cpp` to a sketch `.ino`, put the
three `include/*.h` files beside it, and install the same NimBLE/ArduinoJson versions.

## Wireless

Set `ENABLE_WIFI_UDP` to 1 and configure SSID, password, laptop IP (`UDP_HOST`), and
port in `config.h`. USB output remains enabled; the same packet is sent as a UDP
datagram. Run the host with `TRANSPORT=udp`. Firmware uses UDP, not a WebSocket
server; the backend's optional WebSocket client is for a compatible external JSON
publisher. Only select one host transport to avoid duplicate RR events. UDP is
best-effort; use USB for collection where packet loss matters. Keep credentials out
of commits and run on a trusted local network.

The full wire schema and host setup are in `../../BACKEND_README.md`.

## Host-side parser check (no Arduino libraries needed)

```sh
clang++ -std=c++11 -Wall -Wextra -pedantic test/hr_parser_test.cpp -o /tmp/drivepulse-hr-test
/tmp/drivepulse-hr-test
```

Reference specifications: [Bluetooth Heart Rate Service](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/HRS_v1.0/out/en/index-en.html)
and [NimBLE 2.x migration guide](https://github.com/h2zero/NimBLE-Arduino/blob/master/docs/1.x_to2.x_migration_guide.md).

## Alignment audit and physical acceptance

The host-side parser check currently executes 14 assertions, including null/truncated
input, 8/16-bit HR, energy offsets, unsupported contact, multiple RR values, reserved
flags, and output remaining unchanged on parse failure. The Python API tests also
check the firmware wire-field set and nullable disconnected packet. This is not an
ESP32 target compilation; the target toolchain and libraries were not installed locally.

Physical checks still required: flash the target, verify native USB CDC at the configured
baud, confirm level/resting axes (~9.81 m/s² magnitude) and gyro units, verify BLE
notification/reconnect behavior, and test the actual armband's optional RR/contact
fields. Unplug the IMU and verify `imu:null`; reconnect and confirm recovery. Compare
USB and optional UDP packets and verify the backend staleness flags when links drop.
Run only one ingest transport at a time. See the root `AUDIT_REPORT.md` for the full
camera, recording and frontend acceptance steps.
