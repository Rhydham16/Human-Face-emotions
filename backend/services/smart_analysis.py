"""Groq-powered smart trip analysis grounded in recorded multimodal telemetry."""
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .phase2_analyzer import summarize_session


def _extract_trip_stats(session_dir: Path, metadata: Dict[str, Any], scorecard: Dict[str, Any]) -> Dict[str, Any]:
    jsonl_path = session_dir / 'multimodal_stream.jsonl'
    rows: List[Dict[str, Any]] = []
    with jsonl_path.open('r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    total = len(rows)
    vision_active = 0
    face_detected = 0
    imu_active = 0
    polar_active = 0
    hrv_active = 0
    scores: List[float] = []
    jerks: List[float] = []
    gyros: List[float] = []
    pitches: List[float] = []
    rolls: List[float] = []

    for row in rows:
        health = row.get('health') or {}
        vis = row.get('vision') or {}
        if not health.get('vision_stale', True):
            vision_active += 1
        if vis.get('face_detected'):
            face_detected += 1

        imu = row.get('imu')
        if imu and health.get('imu_connected') is not False:
            imu_active += 1
            if isinstance(imu.get('jerk'), (int, float)) and math.isfinite(imu['jerk']):
                jerks.append(float(imu['jerk']))
            if isinstance(imu.get('gyro_magnitude'), (int, float)) and math.isfinite(imu['gyro_magnitude']):
                gyros.append(float(imu['gyro_magnitude']))
            if isinstance(imu.get('pitch'), (int, float)) and math.isfinite(imu['pitch']):
                pitches.append(float(imu['pitch']))
            if isinstance(imu.get('roll'), (int, float)) and math.isfinite(imu['roll']):
                rolls.append(float(imu['roll']))

        pol = row.get('polar') or {}
        if pol.get('connected') and health.get('polar_connected') is not False:
            polar_active += 1
            hrv = pol.get('hrv') or {}
            if hrv.get('hrv_available'):
                hrv_active += 1

        sc = (row.get('analysis') or {}).get('score')
        if isinstance(sc, (int, float)) and math.isfinite(sc):
            scores.append(float(sc))

    start_ts = metadata.get('start_timestamp_ms')
    markers = []
    for m in metadata.get('markers') or []:
        ts = m.get('host_timestamp_ms')
        offset_s = round((ts - start_ts) / 1000.0, 1) if isinstance(ts, (int, float)) and isinstance(start_ts, (int, float)) else None
        markers.append({'label': m.get('label'), 'note': m.get('note'), 'offset_seconds': offset_s})

    score_trend = None
    if len(scores) >= 6:
        third = max(1, len(scores) // 3)
        early = statistics.mean(scores[:third])
        late = statistics.mean(scores[-third:])
        score_trend = round(late - early, 1)

    denom = total or 1
    return {
        'session_id': scorecard['session_id'],
        'driver_id': metadata.get('driver_id'),
        'notes': metadata.get('notes'),
        'duration_seconds': scorecard.get('duration_seconds'),
        'sample_count': total,
        'markers': markers,
        'modality_coverage_pct': {
            'vision_camera': round(100.0 * vision_active / denom, 1),
            'face_detected': round(100.0 * face_detected / denom, 1),
            'imu_watch': round(100.0 * imu_active / denom, 1),
            'polar_hr': round(100.0 * polar_active / denom, 1),
            'hrv_rr': round(100.0 * hrv_active / denom, 1),
        },
        'score_summary': {
            'overall': scorecard.get('overall_score'),
            'min': scorecard.get('min_score'),
            'max': scorecard.get('max_score'),
            'grade': scorecard.get('grade'),
            'risk_level': scorecard.get('risk_level'),
            'start_to_end_delta': score_trend,
        },
        'state_distribution': scorecard.get('state_distribution', {}),
        'emotion_distribution': scorecard.get('emotion_distribution', {}),
        'hr_summary': scorecard.get('hr_summary', {}),
        'imu_summary': {
            'mean_gyro_dps': round(statistics.mean(gyros), 2) if gyros else None,
            'max_gyro_dps': round(max(gyros), 2) if gyros else None,
            'mean_jerk_mps3': round(statistics.mean(jerks), 2) if jerks else None,
            'max_jerk_mps3': round(max(jerks), 2) if jerks else None,
            'pitch_range_deg': round(max(pitches) - min(pitches), 1) if len(pitches) >= 2 else None,
            'roll_range_deg': round(max(rolls) - min(rolls), 1) if len(rolls) >= 2 else None,
        },
        'risk_events_count': len(scorecard.get('risk_events') or []),
        'risk_events_sample': (scorecard.get('risk_events') or [])[:5],
    }


def generate_smart_analysis(
    session_dir: Path,
    api_key: str,
    model: str = 'openai/gpt-oss-120b',
    model_path: Optional[Path] = None,
    window_seconds: float = 5.0,
    force: bool = False,
) -> Dict[str, Any]:
    """Generate and persist a Groq smart trip analysis for a completed session."""
    session_dir = Path(session_dir)
    out_path = session_dir / 'smart_analysis.json'
    if not force and out_path.is_file():
        return json.loads(out_path.read_text(encoding='utf-8'))

    if not api_key:
        raise ValueError('GROQ_API_KEY is not configured')

    scorecard = summarize_session(session_dir, model_path=model_path, window_seconds=window_seconds)
    if not scorecard.get('sample_count'):
        raise ValueError('Cannot generate smart analysis for an empty recording (0 samples)')

    metadata_path = session_dir / 'metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.is_file() else {}
    stats = _extract_trip_stats(session_dir, metadata, scorecard)

    prompt = (
        'You are DrivePulse Smart Trip Analyst. Analyze the following recorded multimodal driving/telemetry session JSON. '
        'Only cite numbers and modalities actually present in the JSON. If a sensor (camera, Polar HR, HRV, or Watch IMU) '
        'had 0% coverage or null values, explicitly note it was unavailable rather than inventing metrics. '
        'Remember all scores are experimental engineering outputs, not medical or driving-fitness diagnoses.\n\n'
        f'SESSION DATA:\n{json.dumps(stats, indent=2)}\n\n'
        'Return strictly valid JSON with exactly these keys:\n'
        '- "headline": concise 6-12 word trip summary title\n'
        '- "summary": 2-4 sentence factual summary of the trip performance, stability, and sensor coverage\n'
        '- "driving_insights": array of 3-4 short, specific bullet strings citing observed metrics\n'
        '- "risk_findings": array of 1-3 short strings describing flagged risk moments or sensor gaps\n'
        '- "recommendations": array of 3 practical recommendations for the driver or sensor setup\n'
        '- "confidence_note": 1 sentence noting experimental status and actual modality coverage'
    )

    response = httpx.post(
        'https://api.groq.com/openai/v1/chat/completions',
        headers={'Authorization': f'Bearer {api_key}'},
        json={
            'model': model or 'openai/gpt-oss-120b',
            'messages': [
                {'role': 'system', 'content': 'Return strictly valid JSON matching the requested schema.'},
                {'role': 'user', 'content': prompt},
            ],
            'response_format': {'type': 'json_object'},
            'temperature': 0.3,
            'max_tokens': 900,
        },
        timeout=30.0,
    )
    if response.status_code != 200:
        raise RuntimeError(f'Groq API error ({response.status_code}): {response.text[:300]}')

    payload = response.json()
    content = payload['choices'][0]['message']['content']
    parsed = json.loads(content)

    result = {
        'session_id': scorecard['session_id'],
        'provider': 'groq',
        'model': payload.get('model', model),
        'generated_at_ms': int(time.time() * 1000),
        'headline': str(parsed.get('headline') or 'Recorded Trip Smart Analysis'),
        'summary': str(parsed.get('summary') or ''),
        'driving_insights': [str(x) for x in (parsed.get('driving_insights') or [])],
        'risk_findings': [str(x) for x in (parsed.get('risk_findings') or [])],
        'recommendations': [str(x) for x in (parsed.get('recommendations') or [])],
        'confidence_note': str(parsed.get('confidence_note') or 'Experimental analysis based on recorded DrivePulse telemetry.'),
        'stats': stats,
    }
    tmp = out_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    tmp.replace(out_path)
    return result
