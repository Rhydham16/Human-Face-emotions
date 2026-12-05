(() => {
  const API = 'http://127.0.0.1:8000';
  const WS_URL = 'ws://127.0.0.1:8000/ws/live';
  const EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'];
  const STATES = ['calm', 'drowsy', 'distracted', 'stressed'];

  const $ = (id) => document.getElementById(id);
  const titleCase = (s) => (s ? String(s).replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase()) : 'Unavailable');
  const fmtNum = (val, digits = 0) => (val == null || !Number.isFinite(val) ? 'Unavailable' : Number(val).toFixed(digits));

  let latestSnapshot = null;
  let history = [];
  let ws = null;
  let reconnectAttempt = 0;
  let reconnectTimer = null;
  let lastSeenMs = 0;
  let activeSession = null;
  let activeScorecard = null;
  let videoFailed = false;

  function showError(msg) {
    if (!msg) {
      $('error-banner').hidden = true;
      return;
    }
    $('error-text').textContent = msg;
    $('error-banner').hidden = false;
  }

  function showNotice(msg) {
    if (!msg) {
      $('notice-banner').hidden = true;
      return;
    }
    $('notice-text').textContent = msg;
    $('notice-banner').hidden = false;
  }

  async function apiRequest(path, body) {
    const opts = {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(10000),
    };
    const res = await fetch(`${API}${path}`, opts);
    if (!res.ok) {
      let detail = '';
      try {
        const data = await res.json();
        detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      } catch (_) {}
      throw new Error(detail || `HTTP ${res.status} on ${path}`);
    }
    return res.json();
  }

  function setSensorBadge(id, isOn) {
    const el = $(id);
    el.classList.toggle('on', Boolean(isOn));
    el.classList.toggle('off', !isOn);
  }

  function renderEmotionBars(probabilities, dominant) {
    const container = $('emotion-chart');
    container.innerHTML = EMOTIONS.map((label) => {
      const p = probabilities && Number.isFinite(probabilities[label]) ? probabilities[label] : 0;
      const pct = Math.max(0, Math.min(100, Math.round(p * 100)));
      const cls = label === dominant ? 'dominant' : '';
      return `<div class="emotion-row"><span>${label}</span><div class="emotion-track"><i class="${cls}" style="width:${pct}%"></i></div><b>${pct}%</b></div>`;
    }).join('');
  }

  function renderStateProbs(probs) {
    const container = $('state-probs-list');
    container.innerHTML = STATES.map((st) => {
      const p = probs && Number.isFinite(probs[st]) ? probs[st] : 0;
      const pct = Math.max(0, Math.min(100, Math.round(p * 100)));
      return `<div>
        <div class="subscore-row"><span>${titleCase(st)}</span><b>${pct}%</b></div>
        <div class="progress"><i style="width:${pct}%"></i></div>
      </div>`;
    }).join('');
  }

  function renderTimeline() {
    const lineFor = (getter, maxVal) =>
      history
        .map((snap, idx) => {
          const val = getter(snap);
          if (val == null || !Number.isFinite(val)) return null;
          const x = (idx / Math.max(history.length - 1, 1)) * 600;
          const y = 110 - (Math.min(Math.max(val, 0), maxVal) / maxVal) * 100;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .filter(Boolean)
        .join(' ');

    $('line-score').setAttribute('points', lineFor((s) => s.analysis?.score, 140));
    $('line-hr').setAttribute('points', lineFor((s) => s.polar?.hr_bpm, 140));
  }

  function updateRecorderUI(session) {
    activeSession = session || null;
    const isRec = Boolean(activeSession);
    $('input-driver').disabled = isRec;
    $('input-notes').disabled = isRec;
    document.querySelectorAll('.marker').forEach((b) => (b.disabled = !isRec));
    $('input-custom-label').disabled = !isRec;
    $('input-marker-note').disabled = !isRec;
    $('btn-custom-marker').disabled = !isRec;

    const btn = $('btn-session-toggle');
    btn.textContent = isRec ? 'Stop recording' : 'Start recording';
    btn.className = isRec ? 'button stop' : 'button primary';

    const pill = $('recorder-pill');
    pill.textContent = isRec ? 'RECORDING' : 'READY';
    pill.className = isRec ? 'pill pink' : 'pill muted';

    if (isRec) {
      $('recorder-title').textContent = 'Recording active session';
      const lbl = activeSession.label ? titleCase(activeSession.label) : 'Unlabeled';
      $('recorder-subtitle').textContent = `${activeSession.session_id.slice(0, 12)} · ${activeSession.sample_count} samples · Label: ${lbl}`;
      document.querySelectorAll('.marker').forEach((b) => {
        b.classList.toggle('active', b.dataset.marker === activeSession.label);
      });
    } else {
      $('recorder-title').textContent = 'Session recording';
      $('recorder-subtitle').textContent = 'Capture synchronized snapshots to disk and generate end-of-trip scorecards.';
      document.querySelectorAll('.marker').forEach((b) => b.classList.remove('active'));
    }
  }

  function renderSnapshot(s) {
    latestSnapshot = s;
    const isOnline = Boolean(lastSeenMs && Date.now() - lastSeenMs <= 3500);
    const h = s.health || {};
    const a = s.analysis || {};
    const v = s.vision || {};
    const p = s.polar;
    const imu = s.imu;

    setSensorBadge('health-ws', isOnline);
    setSensorBadge('health-vision', isOnline && !h.vision_stale);
    setSensorBadge('health-imu', isOnline && h.imu_connected);
    setSensorBadge('health-polar', isOnline && h.polar_connected);
    setSensorBadge('health-esp', isOnline && h.esp_connected);

    $('sim-pill').hidden = !h.simulation;
    $('demo-banner').textContent = h.simulation ? 'DEMO — simulated sensors' : 'LIVE HARDWARE';
    $('sidebar-mode').textContent = h.simulation ? 'DEMO · Simulated' : 'Live sensors';
    $('live-status').classList.toggle('online', isOnline);
    $('live-status-text').textContent = isOnline ? 'Updating live (WS)' : 'Reconnecting…';

    const mode = a.model_mode === 'ml' ? 'ML model' : a.model_mode === 'heuristic_fusion' ? 'heuristic_fusion' : a.state || 'unknown';
    $('model-badge').textContent = `Analyzer: ${mode} (experimental)`;

    // Score & subscores
    const score = a.score;
    $('gauge-arc').setAttribute('stroke-dasharray', `${score == null ? 0 : Math.max(0, Math.min(100, score))} 100`);
    $('score-value').textContent = score == null ? '—' : Math.round(score);
    $('grade-value').textContent = a.grade || '—';
    const risk = a.risk_level || 'unknown';
    const riskPill = $('risk-pill');
    riskPill.textContent = score == null ? 'No data' : `${titleCase(risk)} risk`;
    riskPill.className = score != null && score >= 80 ? 'pill lime' : 'pill muted';

    $('driver-state').textContent = titleCase(a.state || 'insufficient_data');
    $('driver-state-sub').textContent = a.phase2_ready
      ? `Experimental Phase 2 (${mode})`
      : 'Phase 1 raw collection only';

    const subs = a.subscores || {};
    const setSub = (idText, idBar, val) => {
      $(idText).textContent = val == null ? 'Unavailable' : fmtNum(val, 1);
      $(idBar).style.width = `${val == null ? 0 : Math.max(0, Math.min(100, val))}%`;
    };
    setSub('sub-emotional', 'bar-emotional', subs.emotional_composure);
    setSub('sub-physiological', 'bar-physiological', subs.physiological_readiness);
    setSub('sub-attention', 'bar-attention', subs.attention_stability);

    // Vision & placeholder
    const canStreamVideo = isOnline && !h.simulation && !v.simulated && !h.vision_stale && !videoFailed;
    const img = $('video-img');
    const placeholder = $('video-placeholder');
    const overlayOn = $('overlay-toggle').checked;
    if (canStreamVideo) {
      const wantedSrc = `${API}/video_feed?overlay=${overlayOn}`;
      if (img.getAttribute('src') !== wantedSrc) img.setAttribute('src', wantedSrc);
      img.hidden = false;
      placeholder.hidden = true;
    } else {
      img.hidden = true;
      img.removeAttribute('src');
      placeholder.hidden = false;
      $('video-placeholder-label').textContent = h.simulation || v.simulated
        ? 'SIMULATION · NO CAMERA FEED'
        : 'CAMERA UNAVAILABLE';
      const box = v.face_box;
      const reticle = $('face-reticle');
      if (overlayOn && box) {
        reticle.hidden = false;
        reticle.style.left = `${box.x * 100}%`;
        reticle.style.top = `${box.y * 100}%`;
        reticle.style.width = `${box.w * 100}%`;
        reticle.style.height = `${box.h * 100}%`;
        $('reticle-label').textContent = v.dominant_emotion || 'Face';
      } else {
        reticle.hidden = true;
      }
    }

    $('vision-subtitle').textContent = v.simulated ? 'Synthetic vision state (no MJPEG stream)' : 'Live camera facial expression';
    $('face-detected-tag').textContent = v.face_detected ? `Face detected (${v.face_count ?? 1})` : 'No face signal';
    $('dominant-emotion').textContent = v.dominant_emotion || 'Unavailable';
    $('emotion-confidence').textContent = v.confidence == null ? 'Unavailable' : `${Math.round(v.confidence * 100)}%`;
    renderEmotionBars(v.probabilities || {}, v.dominant_emotion);

    // Polar HR & HRV (never show 0 for unavailable HRV)
    const polarLive = Boolean(isOnline && h.polar_connected && p && p.connected);
    $('polar-status-label').textContent = polarLive ? 'Connected' : 'Offline';
    $('polar-status-label').classList.toggle('on', polarLive);
    $('hr-value').textContent = polarLive && p.hr_bpm != null ? String(p.hr_bpm) : 'Unavailable';
    const hrDelta = a.features_summary?.hr_bpm_delta;
    $('hr-delta').textContent = polarLive && hrDelta != null ? `${hrDelta >= 0 ? '+' : ''}${fmtNum(hrDelta, 1)} vs baseline` : '';

    if (!polarLive) {
      $('polar-contact').textContent = 'Polar offline';
      $('sdnn-value').textContent = 'SDNN: Unavailable';
      $('hrv-info').textContent = 'HRV: Unavailable (sensor offline)';
    } else {
      $('polar-contact').textContent = p.contact === true ? 'Skin contact' : p.contact === false ? 'No contact' : 'Contact unknown';
      const hrv = p.hrv || {};
      const hrvAvail = Boolean(hrv.hrv_available && hrv.rmssd_ms != null);
      $('sdnn-value').textContent = hrvAvail && hrv.sdnn_ms != null ? `SDNN: ${fmtNum(hrv.sdnn_ms, 1)} ms` : 'SDNN: Unavailable';
      $('hrv-info').textContent = hrvAvail
        ? `HRV: ${fmtNum(hrv.rmssd_ms, 1)} ms RMSSD (${hrv.rr_count ?? 0} RR intervals)`
        : 'HRV: Unavailable (waiting for RR intervals)';
    }

    // IMU
    const imuLive = Boolean(isOnline && h.imu_connected && imu);
    $('imu-status-label').textContent = imuLive ? 'Connected' : 'Offline';
    $('imu-status-label').classList.toggle('on', imuLive);
    $('imu-pitch').textContent = imuLive && imu.pitch != null ? `${fmtNum(imu.pitch, 1)}°` : 'Unavailable';
    $('imu-roll').textContent = imuLive && imu.roll != null ? `${fmtNum(imu.roll, 1)}°` : 'Unavailable';
    $('imu-accel').textContent = imuLive && imu.accel_magnitude != null ? `${fmtNum(imu.accel_magnitude, 2)} m/s²` : 'Unavailable';
    $('imu-gyro').textContent = imuLive && imu.gyro_magnitude != null ? `${fmtNum(imu.gyro_magnitude, 2)} deg/s` : 'Unavailable';
    $('imu-jerk').textContent = imuLive && imu.jerk != null ? `${fmtNum(imu.jerk, 2)} m/s³` : 'Unavailable';
    $('imu-axes').textContent = imuLive
      ? `${fmtNum(imu.ax, 2)} / ${fmtNum(imu.ay, 2)} / ${fmtNum(imu.az, 2)}`
      : 'Unavailable';

    // Alerts & State probs
    const alerts = Array.isArray(a.alerts) ? a.alerts : [];
    $('alerts-box').hidden = alerts.length === 0;
    $('alerts-box').textContent = alerts.length ? `Alerts: ${alerts.join(' · ')}` : '';
    renderStateProbs(a.state_probabilities || {});

    updateRecorderUI(s.session);
    renderTimeline();
  }

  function connectWebSocket() {
    clearTimeout(reconnectTimer);
    try {
      ws = new WebSocket(WS_URL);
    } catch (err) {
      showError(`WebSocket connection error: ${err.message}`);
      scheduleReconnect();
      return;
    }

    ws.onopen = () => {
      reconnectAttempt = 0;
      showError('');
    };

    ws.onmessage = (event) => {
      try {
        const snap = JSON.parse(event.data);
        lastSeenMs = Date.now();
        history = [...history.slice(-299), snap];
        showError('');
        renderSnapshot(snap);
      } catch (err) {
        showError(`Invalid snapshot payload: ${err.message}`);
      }
    };

    ws.onerror = () => {
      showError('Backend WebSocket unavailable. Retrying automatically…');
    };

    ws.onclose = () => {
      setSensorBadge('health-ws', false);
      $('live-status').classList.remove('online');
      $('live-status-text').textContent = 'Disconnected — reconnecting…';
      scheduleReconnect();
    };
  }

  function scheduleReconnect() {
    const delay = Math.min(1000 * 2 ** Math.min(reconnectAttempt++, 5), 30000);
    reconnectTimer = setTimeout(connectWebSocket, delay);
  }

  async function refreshInitialState() {
    try {
      const [health, latest] = await Promise.all([apiRequest('/health'), apiRequest('/state/latest')]);
      $('cfg-sim').textContent = String(Boolean(health.simulation));
      $('cfg-transport').textContent = String(health.telemetry?.transport || 'unknown');
      if (latest && latest.host_timestamp_ms) {
        lastSeenMs = Date.now();
        history = [latest];
        renderSnapshot(latest);
      }
    } catch (err) {
      showError(`Could not reach backend at ${API}: ${err.message}`);
    }
  }

  async function loadSessions() {
    try {
      const list = await apiRequest('/sessions');
      $('sessions-count').textContent = String(list.length);
      const container = $('sessions-container');
      if (!list.length) {
        container.innerHTML = '<p class="subtitle">No sessions recorded yet. Start and stop a session in Live cockpit.</p>';
        return;
      }
      const ordered = [...list].reverse();
      container.innerHTML = ordered
        .map((sess) => {
          const started = new Date(sess.start_timestamp_ms).toLocaleString();
          const dur = sess.duration_seconds == null ? 'Recording' : `${sess.duration_seconds.toFixed(1)}s`;
          const disabled = sess.end_timestamp_ms == null ? 'disabled' : '';
          return `<article>
            <div class="session-meta">
              <h3>${sess.driver_id || 'Unnamed driver'} <span class="pill muted">${sess.session_id.slice(0, 8)}</span></h3>
              <p>${started} · ${dur} · ${sess.sample_count} samples${sess.notes ? ' · ' + sess.notes : ''}</p>
            </div>
            <div class="session-actions">
              <button class="button secondary" data-action="scorecard" data-id="${sess.session_id}" ${disabled}>Scorecard</button>
              <button class="button secondary" data-action="csv" data-id="${sess.session_id}" ${disabled}>CSV</button>
              <button class="button secondary" data-action="jsonl" data-id="${sess.session_id}" ${disabled}>JSONL</button>
            </div>
          </article>`;
        })
        .join('');
    } catch (err) {
      showError(`Failed to load sessions: ${err.message}`);
    }
  }

  async function openScorecard(sessionId) {
    try {
      const card = await apiRequest(`/sessions/${sessionId}/analysis`);
      activeScorecard = card;
      $('sc-title').textContent = `Scorecard · ${card.session_id.slice(0, 12)}`;
      const hr = card.hr_summary || {};
      const hrvText = hr.hrv_available && hr.mean_rmssd_ms != null
        ? `${fmtNum(hr.mean_rmssd_ms, 1)} ms`
        : 'Unavailable (no RR intervals)';
      const stateDist = Object.entries(card.state_distribution || {})
        .map(([k, v]) => `<div class="subscore-row"><span>${titleCase(k)}</span><b>${Math.round(v * 100)}%</b></div>`)
        .join('') || '<p class="subtitle">Empty</p>';
      const emoDist = Object.entries(card.emotion_distribution || {})
        .map(([k, v]) => `<div class="subscore-row"><span>${k}</span><b>${Math.round(v * 100)}%</b></div>`)
        .join('') || '<p class="subtitle">Empty</p>';
      const eventsHtml = (card.risk_events || []).length
        ? card.risk_events
            .map(
              (ev) => `<div class="risk-event"><strong>${titleCase(ev.state)}</strong> · min score ${fmtNum(ev.min_score, 1)}<div>${(ev.alerts || []).join(' · ')}</div></div>`
            )
            .join('')
        : '<p class="subtitle">No flagged risk events.</p>';

      $('sc-body').innerHTML = `
        <p class="subtitle">Overall score: <strong>${fmtNum(card.overall_score, 1)}</strong> (Grade: <strong>${card.grade || 'Unavailable'}</strong>, Risk: <strong>${titleCase(card.risk_level)}</strong>)</p>
        <p class="subtitle">Score range: ${fmtNum(card.min_score, 1)} – ${fmtNum(card.max_score, 1)} · Duration: ${fmtNum(card.duration_seconds, 1)}s · Samples: ${card.sample_count}</p>
        <p class="subtitle">Heart rate min / mean / max: ${fmtNum(hr.min_bpm, 1)} / ${fmtNum(hr.mean_bpm, 1)} / ${fmtNum(hr.max_bpm, 1)} BPM · Mean RMSSD: ${hrvText}</p>
        <div class="scorecard-grid">
          <div><h3>Driver states</h3>${stateDist}</div>
          <div><h3>Facial expressions</h3>${emoDist}</div>
        </div>
        <h3>Flagged moments</h3>
        ${eventsHtml}
      `;
      $('scorecard-dialog').showModal();
    } catch (err) {
      showError(`Failed to load scorecard: ${err.message}`);
    }
  }

  function triggerDownload(filename, content, mime) {
    const url = URL.createObjectURL(new Blob([content], { type: mime }));
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function downloadSessionExport(sessionId, format) {
    try {
      const res = await fetch(`${API}/sessions/${sessionId}/export?format=${format}`, { signal: AbortSignal.timeout(10000) });
      if (!res.ok) throw new Error(`Export failed (HTTP ${res.status})`);
      const text = await res.text();
      triggerDownload(`${sessionId}.${format}`, text, format === 'csv' ? 'text/csv' : 'application/x-ndjson');
    } catch (err) {
      showError(err.message);
    }
  }

  async function refreshSettings() {
    try {
      const [health, st] = await Promise.all([apiRequest('/health'), apiRequest('/analysis/status')]);
      $('cfg-sim').textContent = String(Boolean(health.simulation));
      $('cfg-transport').textContent = String(health.telemetry?.transport || 'unknown');
      $('cfg-model-mode').textContent = String(st.model_mode || 'Unavailable');
      $('cfg-model-loaded').textContent = String(Boolean(st.model_loaded));
      $('cfg-baseline-samples').textContent = String(st.baseline?.samples ?? 0);
      $('cfg-model-error').textContent = st.model_load_error ? `Model load note: ${st.model_load_error}` : '';
    } catch (err) {
      showError(`Failed to load settings status: ${err.message}`);
    }
  }

  function switchView(view) {
    ['cockpit', 'history', 'settings'].forEach((v) => {
      $(`view-${v}`).hidden = v !== view;
    });
    document.querySelectorAll('.nav-item').forEach((btn) => {
      btn.classList.toggle('selected', btn.dataset.view === view);
    });
    const titles = {
      cockpit: ['Welcome to your cockpit.', 'Real-time backend telemetry, experimental Phase 2 scoring, and synchronized session recording.'],
      history: ['Trip history', 'Review recorded sessions, end-of-trip scorecards, and CSV/JSONL exports.'],
      settings: ['System settings', 'Backend endpoints, health status, and Phase 2 analyzer controls.'],
    };
    $('page-title').textContent = titles[view][0];
    $('page-subtitle').textContent = titles[view][1];
    if (view === 'history') loadSessions();
    if (view === 'settings') refreshSettings();
  }

  // Event wiring
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
  });
  document.querySelector('[data-nav="cockpit"]').addEventListener('click', (e) => {
    e.preventDefault();
    switchView('cockpit');
  });

  $('dismiss-error').addEventListener('click', () => showError(''));
  $('dismiss-notice').addEventListener('click', () => showNotice(''));
  $('video-img').addEventListener('error', () => {
    videoFailed = true;
    if (latestSnapshot) renderSnapshot(latestSnapshot);
  });
  $('overlay-toggle').addEventListener('change', () => {
    if (latestSnapshot) renderSnapshot(latestSnapshot);
  });

  $('btn-session-toggle').addEventListener('click', async () => {
    try {
      if (activeSession) {
        const stopped = await apiRequest('/session/stop', {});
        updateRecorderUI(null);
        showNotice(`Session ${stopped.session_id.slice(0, 8)} stopped (${stopped.sample_count} samples). Opening scorecard…`);
        await loadSessions();
        await openScorecard(stopped.session_id);
      } else {
        const driver_id = $('input-driver').value.trim() || null;
        const notes = $('input-notes').value.trim() || null;
        const started = await apiRequest('/session/start', { driver_id, notes });
        updateRecorderUI(started);
        showNotice(`Session ${started.session_id.slice(0, 8)} started. Add a ground-truth marker below.`);
      }
    } catch (err) {
      showError(err.message);
    }
  });

  async function sendMarker(label) {
    const clean = (label || '').trim();
    if (!clean) {
      showError('Enter a non-empty marker label.');
      return;
    }
    try {
      const note = $('input-marker-note').value.trim() || null;
      await apiRequest('/session/marker', { label: clean, note });
      $('input-marker-note').value = '';
      $('input-custom-label').value = '';
      showNotice(`Marker added: ${clean}`);
      if (activeSession) {
        activeSession.label = clean;
        updateRecorderUI(activeSession);
      }
    } catch (err) {
      showError(err.message);
    }
  }

  document.querySelectorAll('.marker').forEach((btn) => {
    btn.addEventListener('click', () => sendMarker(btn.dataset.marker));
  });
  $('btn-custom-marker').addEventListener('click', () => sendMarker($('input-custom-label').value));

  $('btn-refresh-sessions').addEventListener('click', loadSessions);
  $('sessions-container').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    const { action, id } = btn.dataset;
    if (action === 'scorecard') openScorecard(id);
    if (action === 'csv') downloadSessionExport(id, 'csv');
    if (action === 'jsonl') downloadSessionExport(id, 'jsonl');
  });

  $('sc-close').addEventListener('click', () => $('scorecard-dialog').close());
  $('sc-csv').addEventListener('click', () => activeScorecard && downloadSessionExport(activeScorecard.session_id, 'csv'));
  $('sc-jsonl').addEventListener('click', () => activeScorecard && downloadSessionExport(activeScorecard.session_id, 'jsonl'));
  $('sc-json').addEventListener('click', () => {
    if (activeScorecard) {
      triggerDownload(`scorecard-${activeScorecard.session_id}.json`, JSON.stringify(activeScorecard, null, 2), 'application/json');
    }
  });

  async function resetBaseline() {
    try {
      await apiRequest('/analysis/reset_baseline', {});
      showNotice('Adaptive baseline reset.');
      refreshSettings();
    } catch (err) {
      showError(err.message);
    }
  }

  $('btn-reset-baseline').addEventListener('click', resetBaseline);
  $('btn-settings-reset').addEventListener('click', resetBaseline);
  $('btn-settings-reload').addEventListener('click', async () => {
    try {
      await apiRequest('/analysis/reload_model', {});
      showNotice('Analyzer model reloaded.');
      refreshSettings();
    } catch (err) {
      showError(err.message);
    }
  });
  $('btn-settings-refresh').addEventListener('click', refreshSettings);

  setInterval(() => {
    if (lastSeenMs && Date.now() - lastSeenMs > 3500) {
      setSensorBadge('health-ws', false);
      $('live-status').classList.remove('online');
      $('live-status-text').textContent = 'Stale data (>3.5s) — waiting for backend…';
    }
  }, 1000);

  renderEmotionBars({}, null);
  renderStateProbs({});
  refreshInitialState();
  connectWebSocket();
})();
