# DrivePulse frontend

React + Vite + TypeScript + Tailwind dashboard in the visual direction of the supplied
reference: dark rounded navigation, a light workspace, lime accents, soft pastel
signal cards and dark vision/insight panels. Responsive at desktop/tablet/mobile widths.

## Start locally

Node 22.18+ recommended (the dependency-free TypeScript tests use Node type stripping).
Frontend dependencies were installed with user approval. For a fresh checkout,
install the declared packages before launching:

```sh
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173** or **http://localhost:5173**. Vite uses strict port 5173.
Neither this frontend nor the backend is publicly deployed.

```sh
npm run typecheck
npm run build
npm test
```

The parser/fallback tests can run without npm installation on a compatible Node:

```sh
node --experimental-strip-types --test frontend/tests/*.test.ts
```

## Two explicit modes

**Browser demo** is the default, so a preview does not require Python, a webcam,
ESP32 or Polar. Values are illustrative, the camera is a synthetic reticle, and the
screen is labeled DEMO DATA. Browser sessions exist in this tab only, survive view
changes, and are lost on refresh. Export before refreshing. Each demo recording is
capped at 3,000 snapshots (~10 minutes). No fabricated past trips are preloaded.
Demo scorecards summarize actual captured demo snapshots; no inference model is run.

**Live backend** is selected with the top-right mode switch or Settings. It connects
to `/ws/live`, automatically reconnects with capped exponential backoff, and marks
signals stale after 3.5 seconds without valid data. It never silently falls back to
demo data. Recording, markers, history, scorecards, downloads, baseline reset and
model reload use the real API. Stop an active recording before switching modes.

For a simulated backend with the required Python packages already available:

```sh
# Separate terminal, repository root:
SIMULATE_HARDWARE=true ENABLE_PHASE2=true python -m backend --simulate
```

Then select **Live backend** in the website. This is distinct from browser demo:
the Python backend creates the simulation and persists sessions to disk.

## Environment

Copy `.env.example` to `.env` to override configuration before starting Vite:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_WS_URL=ws://127.0.0.1:8000/ws/live
```

The backend must allow the frontend's exact browser origin. `http://localhost:5173`
is already allowed by default; if opening the 127.0.0.1 URL, configure:

```sh
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173 SIMULATE_HARDWARE=true python -m backend --simulate
```

The browser UI consumes the Phase 1 placeholder and Phase 2 analysis union. HRV nulls
are explicitly explained. Video uses `/video_feed?overlay=true|false` only when the
snapshot indicates a real fresh camera; simulations and image errors show a face
position placeholder. Camera access remains on the Python host, not the browser.

## Views

- **Live cockpit:** sensor health, model/source badges, rating gauge, subscores,
  emotion probabilities, video/reticle, heart rate and optional HRV, IMU attitude,
  score/heart-rate charts, alerts, session controls and ground-truth markers.
- **Trip history:** completed sessions, scorecard modal, state/emotion distributions,
  flagged moments, CSV/JSONL exports, scorecard JSON download.
- **System settings:** endpoint information, data-source selection, baseline reset,
  model reload and status.

Charts retain a maximum of 300 points, sampled at 5 Hz (60 seconds). Snapshot
rendering is also throttled to 5 Hz even when the WebSocket sends 10 Hz. Browser demo
recordings use that cadence; backend recordings retain their configured server rate.

Scores and driver-state labels are experimental, not validated assessments of driving
fitness. Missing signals are not proof of a driver state.

## Verification

Seven Node tests pass for full/Phase 1 snapshot parsing, malformed input rejection,
null-HRV messages, simulation/stale camera fallback, bounded history and reconnect
backoff. Verified after dependency installation: `npm run build` passes TypeScript checking
and the production Vite build; `npm test` passes all seven tests. The development
server serves on port 5173. Visual browser inspection and live Python backend
integration remain unverified.
