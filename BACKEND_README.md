# DrivePulse — backend, firmware, and Phase 2

FastAPI backend and ESP32-S3 firmware for collecting synchronized camera, heart-rate
and IMU observations, experimental multimodal scoring, and a trainable classifier. No frontend is included. The
original `main.py`, training script, model, cascade and root requirements are unchanged.

## Run

Use Python 3.9+ for the backend (Python 3.10 is a practical choice when using the
repository's legacy TensorFlow/Keras stack). Backend-only dependencies are declared
in `backend/requirements.txt`; these do not replace or upgrade the root ML dependencies.
No extra packages were installed during implementation or the alignment audit. When you choose to install
them, in your chosen virtual environment:

```sh
python -m pip install -r backend/requirements.txt
```

For real camera inference, that environment also needs the repository's original
OpenCV, NumPy, TensorFlow and Keras dependencies, compatible with its saved model.
Simulation does not import those libraries or open the webcam.

```sh
# From the repository root, with backend dependencies available:
python -m backend --simulate
# Equivalent:
SIMULATE_HARDWARE=true python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

API docs: `http://127.0.0.1:8000/docs`. Synthetic IMU/HR/RR run at 25 Hz, with
new RR events at roughly the heartbeat rate. Synthetic vision is explicitly marked
and returns a neutral face. Simulation has no MJPEG image stream (`503`).

### ESP32 watch + Polar Verity (default)

```sh
SIMULATE_HARDWARE=false TRANSPORT=ble python -m backend
```

Install `backend/requirements.txt` first (includes Bleak), enable Bluetooth on the
computer, and turn on the watch and Polar's HR broadcasting. Existing firmware is
used unchanged. Watch discovery accepts `ESP32 Watch Right`, `ESP32 Watch Left`,
and `ESP32-Watch`, ignoring case and space/hyphen/underscore differences.
Polar discovery accepts `Polar Verity` and names beginning with `Polar Verity `,
including `Polar Verity Sense` with a device ID suffix. Only the watch provides IMU;
only Polar provides heart rate. Each reconnects independently. `/health` exposes
`telemetry.devices.watch` and `.polar` with selected name, address and errors.

`WATCH_SIDE=right` or `left` selects that side; `auto` uses the first matching
watch discovered. Set `WATCH_ADDRESS` / `POLAR_ADDRESS` to select an exact device
(macOS Bluetooth UUID, MAC address on other platforms). One watch is used at a time.

The watch adapter uses FFE1 notifications, based on the existing local ryde-sense
watch protocol: 32-byte V2 (timestamp, sequence, role, six float32 axes, battery),
28-byte timestamp + six floats, 24-byte six floats, or six/seven-value CSV.
Binary fields are little endian. V2 uses m/s² and rad/s; gyroscope values are
converted to the backend's deg/s. Legacy formats have no unit metadata: explicitly
set `WATCH_ACCEL_UNIT=mps2` or `g` and `WATCH_GYRO_UNIT=radps` or `dps` to match
installed firmware. Unknown units or unsupported packets report an error instead
of inventing measurements. Acceleration-only packets cannot supply this six-axis
pipeline. Actual installed firmware compatibility still requires a hardware check.

Polar uses the standard 2A37 Heart Rate Measurement. Optional measured RR intervals
are used when present; BPM is never converted into synthetic RR/HRV.
References: [Bleak notifications](https://bleak.readthedocs.io/en/latest/api/client.html)
and [Bluetooth Heart Rate Service](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/HRS_v1.0/out/en/index-en.html).

Real USB, using the actual device path shown on your laptop:

```sh
SIMULATE_HARDWARE=false TRANSPORT=serial SERIAL_PORT=/dev/cu.usbmodemYOUR_DEVICE python -m backend
# Linux commonly uses /dev/ttyACM0; Windows commonly uses COM3.
```

For Wi-Fi, enable UDP in the firmware and set its destination to your laptop's IP:

```sh
TRANSPORT=udp UDP_HOST=0.0.0.0 UDP_PORT=8766 python -m backend
```

Optional external WebSocket telemetry publisher (one JSON packet per message):

```sh
TRANSPORT=websocket WEBSOCKET_URL=ws://192.168.1.50:81 python -m backend
```

The supplied firmware supports USB and UDP. It does not host a WebSocket server.
Serial and WebSocket failures retry every second; malformed packets are counted and
ignored. Sensor failure does not prevent API startup. Model/camera errors appear in
`/health`. Restart the backend after correcting a model initialization error.

See [firmware setup](firmware/esp32_s3_hub/README.md) for wiring, BLE pairing-by-scan,
configuration, and flash commands. No operating-system BLE pairing is necessary.

## Configuration

Export environment variables before startup; `backend/.env.example` is a reference,
not automatically loaded. Python callers can pass `Settings(...)` to `create_app`.

| Variable | Default | Meaning |
|---|---|---|
| `SIMULATE_HARDWARE` | `false` | Synthetic telemetry and vision |
| `CAMERA_ENABLED`, `CAMERA_INDEX` | `true`, `0` | Real camera selection |
| `VISION_FPS`, `TICK_HZ` | `15`, `10` | Target inference / snapshot rates |
| `BUFFER_SECONDS` | `60` | In-memory snapshot history |
| `STALE_SECONDS` | `3` | Sensor age threshold |
| `HRV_SECONDS` | `60` | RR arrival-time window |
| `TRANSPORT` | `ble` | `ble`, `serial`, `udp`, `websocket` |
| `SERIAL_PORT`, `SERIAL_BAUD` | `/dev/ttyACM0`, `115200` | Match firmware |
| `UDP_HOST`, `UDP_PORT` | `0.0.0.0`, `8766` | UDP bind address |
| `WEBSOCKET_URL` | `ws://192.168.1.50:81` | External telemetry source |
| `SESSIONS_DIR` | repository `sessions/` | Recording directory |
| `MODEL_PATH`, `CASCADE_PATH` | original repository files | Vision assets |
| `ENABLE_PHASE2` | `true` | Enable experimental analyzer; false selects raw Phase 1 |
| `PHASE2_WINDOW_SECONDS` | `5` | Trailing live/replay feature window (keep ≤ BUFFER_SECONDS) |
| `PHASE2_MODEL_PATH` | `backend/models/driver_behavior_model.joblib` | Trusted locally trained model bundle |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Comma-separated origins; also checked for browser WebSockets |

Run one backend process / Uvicorn worker per hub and camera. Session state is
process-local. The API is intended for trusted local development and has no login.
Bind HTTP to localhost by default; UDP must be reachable by the ESP32 on your LAN.

## Firmware wire schema

USB: UTF-8 JSON followed by newline. UDP: one JSON object per datagram. Maximum
packet size 16 KiB. Unknown fields and nonfinite numbers are rejected.

```json
{
  "esp_timestamp_ms": 123456,
  "imu": {"ax": 0.1, "ay": 0.0, "az": 9.80665, "gx": 0.0, "gy": 0.0, "gz": 0.0},
  "polar": {
    "connected": true,
    "hr_bpm": 72,
    "rr_intervals_ms": [833.0078125],
    "contact": true,
    "energy_expended": null,
    "measurement_age_ms": 20
  }
}
```

Required: `esp_timestamp_ms` (uint32 device uptime), `imu` (six finite numeric axes,
or null on sensor failure), `polar.connected` (boolean). Polar optional defaults:
`hr_bpm: null`, `rr_intervals_ms: []`, `contact: null`, `energy_expended: null`,
`measurement_age_ms: null`. HR range is 0–65535. RR values must be 250–2500 ms,
maximum 128 per packet; out-of-range values reject the whole packet. Contact is a
boolean or null when unsupported. Energy is the BLE cumulative energy value in kJ.
All firmware acceleration values are m/s²; gyroscope values are deg/s.

RR arrays contain **new beats only**, never a repeatedly transmitted history. A
Polar device can expose HR without RR; HRV then stays null. The protocol's optional
RR field does not guarantee that a particular Verity Sense firmware supplies it.

## Live snapshot schema

`GET /state/latest` and each `/ws/live` message use the same object. The example below
shows every top-level field and the nested fields emitted for available sensors, with `ENABLE_PHASE2=false`. The default Phase 2 analysis object is specified below:

```json
{
  "host_timestamp_ms": 1796227200000,
  "esp_timestamp_ms": 123456,
  "vision": {
    "probabilities": {"Angry": 0.0, "Disgust": 0.0, "Fear": 0.0, "Happy": 0.0, "Neutral": 1.0, "Sad": 0.0, "Surprise": 0.0},
    "dominant_emotion": "Neutral", "confidence": 1.0,
    "face_detected": true, "face_count": 1,
    "face_box": {"x": 0.3, "y": 0.2, "w": 0.4, "h": 0.6},
    "face_center": {"x": 0.5, "y": 0.5},
    "face_offset": {"x": 0.0, "y": 0.0},
    "simulated": true
  },
  "imu": {"ax": 0.1, "ay": 0.0, "az": 9.80665, "gx": 0.0, "gy": 0.0, "gz": 0.0,
    "accel_magnitude": 9.80716, "gyro_magnitude": 0.0, "jerk": null, "pitch": -0.5842, "roll": 0.0},
  "polar": {"connected": true, "hr_bpm": 72, "rr_intervals_ms": [], "contact": true,
    "energy_expended": null, "measurement_age_ms": 20,
    "hrv": {"hrv_available": true, "rr_count": 3, "rmssd_ms": 10.0, "sdnn_ms": 10.0, "mean_hr_bpm": 72.0}},
  "health": {"vision_stale": false, "imu_connected": true, "esp_connected": true, "polar_connected": true,
    "vision_age_ms": 10.0, "telemetry_age_ms": 8.0, "simulation": true, "dropped_events": 0},
  "session": {"session_id": "0123456789abcdef0123456789abcdef", "label": "calm", "sample_count": 42},
  "analysis": {"phase2_ready": false, "score": null, "state": "raw_collection_only"},
  "telemetry_events": []
}
```

`telemetry_events` contains **all accepted sensor events since the previous tick**,
each shaped as `{host_timestamp_ms, esp_timestamp_ms, imu, polar}` using the same
raw-plus-derived IMU/Polar schemas above. This preserves RR events and 25 Hz IMU
samples that a 10 Hz latest-value snapshot alone could miss. The queue is bounded
at 2,000; overflow increments `health.dropped_events`. The top-level Polar RR array
is only the latest packet's array; use `telemetry_events` to reconstruct beats.

Before telemetry arrives, `esp_timestamp_ms`, `imu`, and `polar` are null. `session`
is null outside recording. Absent faces have seven zero probabilities, null dominant
emotion/confidence/box/center/offset, false detection and zero count. With multiple
faces, the largest box is selected for inference; `face_count` includes all detections.
An all-black ROI can have a detected box but no valid prediction. Boxes are normalized
top-left x/y and width/height. Center is normalized; offset = center minus 0.5.
Preprocessing matches `main.py`: grayscale, 48×48 INTER_AREA resize, float /255,
then batch/channel dimensions. Model output order is exactly the seven labels above.

RMSSD is sqrt(mean successive RR differences squared); SDNN is sample standard
deviation (`n-1`). Both require at least two intervals. Mean HR is 60000 / mean RR
and requires one interval. `hrv_available` is true only with at least two valid measured RR intervals. RR history expires by host arrival time and is cleared
when BLE disconnects or contact is explicitly false. Metrics are observational,
not a Phase 2 score. Acceleration magnitude includes gravity. Jerk is the norm of
successive acceleration-vector differences divided by device time delta, in m/s³;
it is null for the first sample, gaps over one second, or invalid/restarted time.
Unsigned subtraction handles normal 32-bit uptime rollover. Pitch/roll are
accelerometer-only tilt in degrees, not a fused orientation estimate.

## Synchronization and backpressure

Each accepted modality gets a monotonic host reception time. The fixed-rate aggregator
carries forward the latest observation and reports its age; wall-clock Unix milliseconds
are used for persisted timestamps. ESP uptime is preserved rather than treated as UTC.
This is arrival-time alignment, not hardware clock synchronization or latency correction.
Multiple RR values in one notification share its arrival time. UDP can drop or reorder
packets and has no retransmission/clock negotiation; prefer USB for reliable acquisition.

`polar.connected` is the last reported BLE status. `health.polar_connected` also
requires fresh ESP data and, when supplied, a fresh HR notification age. A disconnected
or stale sensor may retain its last values; consumers must check health flags. Camera
and inference run in a dedicated thread; file operations and analyzer calls run off the
event loop. Slow WebSocket clients have a single pending snapshot (old ones replaced)
and a five-second send timeout. Disk and inference delays may reduce the achieved
rate; the loop does not emit artificial catch-up samples after a long stall.

## REST and WebSocket API

| Endpoint | Input | Success response |
|---|---|---|
| `GET /health` | none | `{simulation, camera: {camera, model, error}, telemetry: {connected, error, invalid_packets, transport}, polar_connected, storage_error, health}` |
| `GET /state/latest` | none | Snapshot above |
| `GET /video_feed?overlay=true` | optional boolean | MJPEG `multipart/x-mixed-replace; boundary=frame`; false gives unannotated JPEG frames |
| `POST /session/start` | optional `{driver_id: string|null, notes: string|null}` | Metadata object below |
| `POST /session/stop` | none | Final metadata with duration, sample count and paths |
| `POST /session/marker` | `{label: string, note?: string|null}` | `{host_timestamp_ms: integer, label: string, note: string|null}` |
| `GET /sessions` | none | Array of metadata objects |
| `GET /sessions/{session_id}/export?format=csv` | `csv` (default) or `jsonl` | Download of completed session dataset |
| `GET /analysis/status` | none | Analyzer status (schemas below) |
| `POST /analysis/reset_baseline` | none | `{reset: boolean, status: analyzer status}` |
| `POST /analysis/reload_model` | none | Analyzer status after reload; a rejected/missing model uses heuristic mode |
| `GET /sessions/{session_id}/analysis` | completed session ID | Scorecard object (schema below) |
| `WS /ws/live` | connect; no subscription needed | Initial snapshot, then target 10 Hz updates |

Errors: `409` for conflicting recording operations or exporting an active session;
`400` for invalid export format/session ID (also scorecard ID); `404` for missing export/scorecard; `422` for invalid
request bodies or malformed scorecard source data; `503` for unavailable video. Labels are nonempty strings up to 100
characters, notes up to 4,000, and driver IDs up to 200. Example labels: `calm`,
`drowsy`, `distracted`, `stressed`; arbitrary labels are allowed.

Metadata keys: `session_id` (32 lowercase hex UUID characters), `driver_id`, `notes`,
`start_timestamp_ms`, `end_timestamp_ms` (null until stopped), `sample_count`,
`duration_seconds` (null until stopped), `markers` (array of marker objects), `label`
(current label or null), and `files: {csv, jsonl, metadata}` (absolute server paths).
The session list reflects metadata persisted at start, markers and stop; live counts
are available in snapshots, and final counts are authoritative after stop.

```sh
curl -X POST http://127.0.0.1:8000/session/start -H 'Content-Type: application/json' -d '{"driver_id":"driver-01","notes":"simulated run"}'
curl -X POST http://127.0.0.1:8000/session/marker -H 'Content-Type: application/json' -d '{"label":"calm","note":"baseline"}'
curl http://127.0.0.1:8000/state/latest
curl -X POST http://127.0.0.1:8000/session/stop
```

## Recording and Phase 2

`sessions/<id>/` contains `metadata.json`, `multimodal_stream.jsonl`, and
`multimodal_stream.csv`. JSONL stores the complete snapshot plus top-level `label`.
CSV columns are `host_timestamp_ms, esp_timestamp_ms, label, vision, imu, polar,
health, analysis, session, telemetry_events`; nested fields are JSON strings, null
scalars are empty cells. JSONL is the lossless preferred training export. A marker
changes the label for subsequent writes until the next marker; it does not relabel
older samples. Files flush each tick. Shutdown finalizes an active session; an abrupt
process/power failure may leave unfinished metadata and a partial final row. There is
no automatic crash recovery or fsync-per-row guarantee. Recording errors are exposed
as `storage_error` in health. Session data is git-ignored.

Implement `MultimodalAnalyzer.analyze(window_buffer)` and pass an instance to
`create_app(settings, analyzer=...)`. It receives a copied chronological window,
including the current snapshot, and returns JSON-serializable results placed in
`analysis`. `ENABLE_PHASE2=false` selects the raw Phase 1 placeholder. The default
uses `DrivePulseAnalyzer`, described below. Exceptions produce
`{phase2_ready:false, score:null, state:"analyzer_error", error:string}`. No automatic
driver intervention is implemented.

## Tests and verification

With backend test dependencies already available:

```sh
python -m pytest backend/tests -q
```

Tests cover strict packet validation, HRV, kinematics, timestamp wrap/restart,
staleness/buffering, malformed ingestion, recording conflicts and markers, simulation
WebSockets, CSV/JSONL export and shutdown finalization. Standard-library-only tests:

```sh
python3 -m unittest discover -s backend/tests -p '*stdlib.py' -v
clang++ -std=c++11 -Wall -Wextra -pedantic firmware/esp32_s3_hub/test/hr_parser_test.cpp -o /tmp/drivepulse-hr-test
/tmp/drivepulse-hr-test
```

Current verification results and hardware-only checks are recorded in [AUDIT_REPORT.md](AUDIT_REPORT.md).

## Phase 2 analysis contract

Phase 2 defaults to enabled. With no compatible model file it runs
`model_mode: "heuristic_fusion"`. With a validated model it runs `"ml"`; the class
probabilities come from ML while the subscores and smoothed overall score still use
heuristic formulas. These are experimental engineering outputs, not validated
measurements of attention, fatigue, emotion, or driving fitness. Synthetic training
only verifies the software pipeline. IMU pitch describes the sensor's mounting
orientation; it is not head pose unless the sensor is mounted and calibrated for that.

The seven-class facial model order remains unchanged. The four driver labels are
`calm`, `drowsy`, `distracted`, `stressed`. No RR intervals are inferred from BPM.
Once HRV expires, disconnects, or loses contact, current window HRV becomes unavailable
even if earlier snapshots contain it. A packet with no new RR can still have measured
HRV from the unexpired rolling RR history. `features_summary.hrv_available` and
`modalities_used.hrv` express availability; RMSSD and SDNN are null when unavailable.

A Phase 2 `analysis` object has these exact keys (illustrative values):

```json
{
  "phase2_ready": true,
  "model_mode": "heuristic_fusion",
  "score": 96.5,
  "raw_score": 96.5,
  "grade": "A",
  "risk_level": "low",
  "state": "calm",
  "state_probabilities": {"calm": 0.94, "drowsy": 0.03, "distracted": 0.02, "stressed": 0.01},
  "subscores": {"emotional_composure": 99.0, "physiological_readiness": 95.0, "attention_stability": 96.0},
  "alerts": [],
  "modalities_used": {"vision": true, "imu": true, "polar": true, "hrv": false},
  "features_summary": {
    "hr_bpm_mean": 72.0, "hr_bpm_delta": 0.0, "rmssd_ms": null,
    "sdnn_ms": null, "hrv_available": false, "face_presence_ratio": 1.0, "jerk_max": 1.0
  }
}
```

With no usable modalities in the trailing window, the same keys exist:
`state: "insufficient_data"`, `score/raw_score/grade: null`, `risk_level: "unknown"`,
all probabilities zero, all subscores null, all modality flags false, all numeric
feature summaries null and `hrv_available: false`. Window availability can lag a
current disconnect until the last valid snapshot leaves the window; immediate link
state is always in the snapshot's `health` object. Score ranges 0–100; grade cutoffs
are A ≥90, B ≥80, C ≥70, D ≥55, F otherwise. Risk cutoffs are low ≥80, moderate ≥60,
high ≥40, critical otherwise. Probabilities are rounded and may sum approximately to 1.

Phase 1 `analysis` is exactly:

```json
{"phase2_ready": false, "score": null, "state": "raw_collection_only"}
```

`GET /analysis/status` and `POST /analysis/reload_model` return:

```json
{
  "phase2_ready": true,
  "model_mode": "heuristic_fusion",
  "model_path": "/absolute/path/to/driver_behavior_model.joblib",
  "model_loaded": false,
  "model_load_error": null,
  "model_metadata": {},
  "supported_states": ["calm", "drowsy", "distracted", "stressed"],
  "baseline": {"hr_bpm": null, "rmssd_ms": null, "pitch_deg": null, "samples": 0}
}
```

A missing model is normal heuristic mode with no load error. An incompatible/broken
bundle sets a string `model_load_error` and leaves `model_loaded: false`; HTTP remains
200 because the fallback is usable. `model_metadata` holds the training metadata when
loaded. Phase 1 status/reload instead return
`{"phase2_ready":false,"model_mode":"raw_collection_only"}`. Reset returns
`{reset:true,status:<Phase 2 status>}` or `{reset:false,status:<Phase 1 status>}`.
Reset clears adaptive physiological/tilt baselines and score smoothing. Call reset
before collecting a new driver's baseline. CORS allows the configured browser origins;
WebSockets from other browser origins are rejected (1008). Clients without an Origin
header are permitted. REST validation/conflict errors use FastAPI's `detail` envelope.

## ML training and deployment

The trainer, live ML path and synthetic generator all use the shared `FEATURE_NAMES`,
`extract_window_features` and `vectorize_features` in `window_features.py`.
ML uses baseline-independent window features; adaptive baselines apply only to
heuristic scoring. Missing values vectorize to NaN and are handled by the fitted
imputer. The versioned bundle requires `feature_contract: "window_v2_no_baseline"`
and exact feature names, order, width and class order. Older artifacts must be retrained.
Only load trusted local joblib files; joblib deserialization executes Python objects.

With the declared dependencies already installed, a **software smoke-test model**:

```sh
python -m backend.ml.train_driver_model --sessions-dir /tmp/drivepulse-empty-sessions --bootstrap-synthetic --output backend/models/driver_behavior_model.joblib
curl -X POST http://127.0.0.1:8000/analysis/reload_model
curl http://127.0.0.1:8000/analysis/status
```

For recorded labeled sessions (label using `/session/marker`, then stop recording):

```sh
python -m backend.ml.train_driver_model --sessions-dir sessions --window-seconds 5 --stride-seconds 1 --output backend/models/driver_behavior_model.joblib
```

Windows require ≥80% one supported ground-truth label. Training requires ≥12 windows,
≥2 classes, and ≥2 independent session groups. Holdout uses session groups, never
randomly splits overlapping windows from one session. If a grouped training split
contains fewer than two classes, collect more independent sessions with class coverage.
Synthetic data is used only when explicitly requested and can augment existing data.
The final artifact is refit on all supplied windows after holdout evaluation. A sibling
`.metadata.json` records the classification report. Model metadata keys are
`window_count`, `classes`, `holdout_accuracy`, `synthetic_bootstrap`, `feature_count`,
and `feature_contract`. Accuracy from synthetic data is not evidence of real-driver
performance. Use the same window duration for training and deployment, and validate
with held-out drivers before interpreting the scores beyond a prototype.

## End-of-trip scorecard export

After stopping a session, retrieve or save its scorecard:

```sh
curl http://127.0.0.1:8000/sessions/SESSION_ID/analysis -o scorecard.json
curl 'http://127.0.0.1:8000/sessions/SESSION_ID/export?format=jsonl' -o trip.jsonl
```

The scorecard endpoint computes JSON on demand; it does not create another server
file. Phase 2 recorded scores are preserved, including insufficient-data null scores.
Phase 1 recordings are replayed through a fresh analyzer using the configured model
and window. The scorecard excludes stale/contact-invalid HR and stale facial labels.
A Phase 1 replay may change if the chosen model changes. Preserve the model artifact
and configuration alongside a dataset when reproducible replay matters.

All scorecards, including empty sessions, use these keys:

```json
{
  "session_id": "0123456789abcdef0123456789abcdef",
  "driver_id": "driver-01", "notes": null,
  "sample_count": 100, "duration_seconds": 10.0,
  "overall_score": 88.5, "min_score": 65.0, "max_score": 96.0,
  "grade": "B", "risk_level": "low",
  "state_distribution": {"calm": 0.9, "distracted": 0.1},
  "emotion_distribution": {"Angry": 0.0, "Disgust": 0.0, "Fear": 0.0, "Happy": 0.0, "Neutral": 1.0, "Sad": 0.0, "Surprise": 0.0},
  "hr_summary": {"min_bpm": 70.0, "mean_bpm": 72.0, "max_bpm": 76.0, "hrv_available": false, "mean_rmssd_ms": null},
  "risk_events": [{"state": "distracted", "start_timestamp_ms": 1000, "end_timestamp_ms": 2000, "min_score": 65.0, "alerts": []}]
}
```

`state_distribution` contains observed states, possibly `insufficient_data`, as
fractions of snapshots. Nonempty emotion distribution includes all seven labels,
normalized across valid detected-face snapshots (all zero if none). Empty sessions
return empty distributions, null scores/grade, `risk_level: "unknown"`, empty events,
and null HR metrics with HRV false. Overall score is the mean of non-null snapshot
scores; summary HR is also snapshot-weighted, not beat-weighted. Risk events group
consecutive snapshots of the same flagged state or score below 70. These are
experimental classifier events, not verified incidents.
