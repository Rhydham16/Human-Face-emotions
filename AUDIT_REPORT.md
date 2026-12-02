# DrivePulse alignment audit — 2 December 2026

Delivery status: code and documentation audited and corrected; all locally runnable
checks pass. Hardware operation, FastAPI integration execution, ESP32 target compilation,
and actual scikit-learn training remain unverified because their dependencies/devices
are unavailable. No libraries or toolchains were installed during this audit.

## Corrections made

- **Model reload deadlock:** `reload_model()` called `status()` while holding a
  non-reentrant lock. The lock is now reentrant; a timed threaded regression checks
  successful reload, inference in ML mode, and unload after deleting the artifact.
- **Training/live ML mismatch:** real-data training used no baselines, synthetic
  training used fixed baselines, and live ML used adaptive baselines. All ML vectors
  now use the same shared baseline-independent extractor and feature order. Adaptive
  baselines remain available for heuristic scoring. Artifacts require the new
  `window_v2_no_baseline` contract; old artifacts must be retrained. Loader validation
  checks feature names/order, feature width, class order, and supported classes.
- **Training leakage:** removed the fallback that randomly split overlapping windows
  from a single session. At least two independent groups are required for holdout.
- **Optional RR/HRV:** per-packet derived HRV now explicitly reports `hrv_available`.
  Window extraction no longer carries a historical RMSSD/SDNN through a latest
  snapshot that lacks valid HRV. Contact false excludes physiology. No BPM-to-RR
  estimation was introduced. Analyzer summaries include SDNN and HRV availability.
- **Scorecards:** empty and populated sessions now share the same top-level keys;
  stale HR/facial labels no longer enter summaries. Recorded Phase 2 null scores
  remain null rather than being silently rescored. Phase 1 streams are replayed.
- **Lifecycle/API:** analyzers are initialized per lifespan; model loading, status
  and reset operations run off the event loop. Disabled-phase status/reset/reload
  responses are aligned. Bad scorecard source data returns 422; storage operation
  failures return 503. Environment CORS origins are trimmed; UDP ports/baud validated.
- **Recording boundaries:** an in-flight snapshot belonging to a prior session is
  not written into a newly started session. Session file paths are absolute even
  with a relative configured storage directory.
- **Vision/firmware:** old JPEG frames stop emitting when the camera reports failure.
  BLE parser now rejects null input; disconnected Polar fields are read under the
  HR mutex. Added parser checks for reserved flags, both HR widths, energy offsets,
  unsupported contact, truncation and unchanged output on failure.
- **Documentation/artifacts:** updated the root README, full backend/API guide,
  firmware guide, environment example and ignore rules. Generated models/metadata
  and coverage outputs are excluded alongside runtime sessions and firmware builds.

## Alignment findings

Firmware wire keys match the strict Python `Packet`, `IMU`, and `Polar` models:
`esp_timestamp_ms`, nullable `imu` with six axes, and `polar` with connection status,
nullable HR/contact, RR array, optional energy and measurement age. No-HR firmware
packets omit optional energy; the backend defaults it to null. Acceleration is m/s²,
gyro deg/s, RR ms, energy kJ. Serial defaults to 115200, UDP to 8766, and firmware
sampling/simulation to 25 Hz. Optional Wi-Fi firmware transport is UDP; the backend's
WebSocket ingest is for an external compatible publisher, not a firmware WS server.
The backend's physiological RR range (250–2500 ms) is stricter than the BLE encoding:
out-of-range RR rejects that packet and increments invalid_packets, as documented.

`platformio.ini` pins the Espressif32 Arduino platform, NimBLE-Arduino and ArduinoJson;
Wire/WiFi/WiFiUDP come from the Arduino core. BLE decoding was executed on the host;
actual Arduino API linking, board USB behavior and reconnect timing require a target build.

Backend preprocessing and class order match `main.py`: grayscale, 48×48 INTER_AREA,
float /255, seven classes in original order. The backend selects the largest face
and emits full probabilities plus normalized top-left box, center and center-minus-0.5
offset. Legacy model/cascade/scripts and root requirements are unchanged. Structural
asset checks pass; legacy inference is not claimed runnable without its dependencies.

All requested routes exist and are documented in `BACKEND_README.md`, including
Phase 1/2 live contracts, analysis status/reset/reload, recording and markers,
CSV/JSONL export, and scorecard retrieval. Tests cover valid/invalid browser origins,
CORS preflight, recording conflicts, invalid/missing IDs, malformed scorecards,
Phase 1/2 control responses, simulation WebSockets, and shutdown recording closure.
These FastAPI tests are present but were not executed locally.

## Exact verification commands and results

Commands run from the repository root; final counts below do not add repeated runs.

```sh
python3 -m unittest discover -s backend/tests -p '*stdlib.py' -v
```

**20 discovered: 19 passed, 0 failed/errors, 1 skipped.** The skipped test is the real
`--bootstrap-synthetic` → train → save → reload → ML inference cycle, conditional on
scikit-learn/joblib/NumPy. The mock bundle reload and ML inference test **passed**,
including fixed feature-order/value parity with the shared training extractor.

```sh
clang++ -std=c++11 -Wall -Wextra -pedantic firmware/esp32_s3_hub/test/hr_parser_test.cpp -o /tmp/drivepulse-hr-parser-test
/tmp/drivepulse-hr-parser-test
```

**Compilation exit 0; 14 parser assertions passed, 0 failed.** No Arduino dependencies
are used in this standalone parser executable.

```sh
python3 -m backend.audit
```

**Exit 0:** 23 Python files parsed; 5 legacy files byte-identical to Git HEAD;
cascade XML parsed; model HDF5 signature valid; 6 documentation JSON examples parsed;
4 runtime artifact paths ignored and `sessions/.gitkeep` retained.

```sh
python3 -m pytest backend/tests -q
```

**Blocked, exit 1: `No module named pytest`. Zero tests collected/executed**, not a
pytest assertion failure. FastAPI/Pydantic and the ML dependencies are also absent
from the checked local Python environments. No installation was attempted.

```sh
git diff --check
```

**Exit 0; no whitespace errors in tracked diffs.** New Python files are covered by
the AST audit above. PlatformIO target build was not run because no cached target
platform/toolchain was available; running a first build could install new components.

## Remaining verification when dependencies/hardware are available

1. Run `python -m pytest backend/tests -q` in an environment with the declared
   packages. Run the conditional bootstrap/reload test there; check its model mode
   is `ml`. This validates software plumbing, not real-world model accuracy.
2. Build/flash using the commands in the firmware README. Confirm the actual board
   USB port and firmware baud; capture JSON and check the expected 25 Hz cadence.
3. With MPU6050 wired to GPIO 8/9 and address 0x68, verify resting acceleration
   magnitude near 9.81 m/s² and sensible gyro axes/signs. Disconnect/reconnect the
   sensor and check null IMU packets, backend health flags and automatic recovery.
4. Power/wear the Polar, verify name-prefix matching, HR subscription, supported
   contact state and reconnect after power cycling. Inspect actual RR availability:
   if absent, verify null RMSSD/SDNN and HRV false after any old RR window expires.
5. Test USB loss/reconnect, optional UDP reception on the laptop LAN IP, and link
   staleness. Use only one ingest transport at a time. UDP loss/reordering has no
   retransmission guarantee; use USB where reliable RR acquisition matters.
6. Test the webcam/model with no face, one face and multiple faces. Check largest-face
   selection, seven probabilities, normalized coordinates and overlay on/off MJPEG.
   Disconnect the camera and confirm stale flags; verify camera recovery behavior
   on the actual OS/driver (a process restart may be needed).
7. Connect the separate frontend from an allowed origin; verify live updates, health,
   start/marker/stop, dataset export and scorecard download. Confirm labels and sample
   counts in the saved files and that session operations remain responsive.
8. Test a full stationary bench recording with all sensors before interpreting any
   trip data. Record several independent labeled sessions for training/evaluation;
   synthetic scores and heuristic labels are not validated driving assessments.
