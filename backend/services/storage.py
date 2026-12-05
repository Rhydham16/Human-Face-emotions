"""Serialized disk operations, flushed per tick. JSONL is the lossless dataset."""
import csv
import json
import threading
import time
import uuid
from pathlib import Path

class SessionStorage:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.active = None
        self.error = None

    def _metadata(self):
        path = self.root/self.active['session_id']/'metadata.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.active, indent=2))
        tmp.replace(path)

    def start(self, driver_id=None, notes=None):
        with self.lock:
            if self.active:
                raise ValueError('A session is already active')
            sid = uuid.uuid4().hex
            directory = self.root/sid
            directory.mkdir()
            self.jsonl = (directory/'multimodal_stream.jsonl').open('w')
            self.csvfile = (directory/'multimodal_stream.csv').open('w', newline='')
            self.writer = csv.DictWriter(self.csvfile, fieldnames=['host_timestamp_ms','esp_timestamp_ms','label','vision','imu','polar','health','analysis','session','telemetry_events'])
            self.writer.writeheader()
            self.active = dict(session_id=sid, driver_id=driver_id, notes=notes,
                start_timestamp_ms=int(time.time()*1000),end_timestamp_ms=None,sample_count=0,
                duration_seconds=None,markers=[],label=None,
                files={k:str(directory/v) for k,v in {'csv':'multimodal_stream.csv','jsonl':'multimodal_stream.jsonl','metadata':'metadata.json'}.items()})
            self.error = None
            self._metadata()
            return dict(self.active)

    def record(self, snapshot):
        with self.lock:
            if not self.active:
                return
            # An inference begun before start/stop must not enter another session.
            if 'session' in snapshot and (snapshot['session'] or {}).get('session_id') != self.active['session_id']:
                return
            row = dict(snapshot, label=self.active['label'])
            self.jsonl.write(json.dumps(row, allow_nan=False)+'\n')
            self.jsonl.flush()
            self.writer.writerow({k:json.dumps(row[k]) if isinstance(row.get(k),(dict,list)) else row.get(k) for k in self.writer.fieldnames})
            self.csvfile.flush()
            self.active['sample_count'] += 1
            if self.active['sample_count'] % 20 == 0:
                self._metadata()

    def marker(self,label,note=None):
        with self.lock:
            if not self.active:
                raise ValueError('No recording session active')
            marker = dict(host_timestamp_ms=int(time.time()*1000),label=label,note=note)
            self.active['markers'].append(marker)
            self.active['label'] = label
            self._metadata()
            return marker

    def info(self):
        with self.lock:
            return {k:self.active[k] for k in ('session_id','label','sample_count')} if self.active else None

    def stop(self):
        with self.lock:
            if not self.active:
                raise ValueError('No recording session active')
            self.active['end_timestamp_ms'] = int(time.time()*1000)
            self.active['duration_seconds'] = (self.active['end_timestamp_ms']-self.active['start_timestamp_ms'])/1000
            self._metadata()
            self.jsonl.close()
            self.csvfile.close()
            result, self.active = self.active, None
            return result

    def list_sessions(self):
        result=[]
        with self.lock:
            active_id = self.active['session_id'] if self.active else None
            for path in self.root.glob('*/metadata.json'):
                try:
                    meta = json.loads(path.read_text())
                    session_dir = path.parent
                    # Recover metadata if a prior session was interrupted before stop().
                    if meta.get('end_timestamp_ms') is None and meta.get('session_id') != active_id:
                        jsonl = session_dir / 'multimodal_stream.jsonl'
                        if jsonl.is_file():
                            lines = [ln for ln in jsonl.read_text().splitlines() if ln.strip()]
                            meta['sample_count'] = len(lines)
                            if lines:
                                last_ts = json.loads(lines[-1]).get('host_timestamp_ms')
                                first_ts = meta.get('start_timestamp_ms') or json.loads(lines[0]).get('host_timestamp_ms')
                                if isinstance(last_ts, (int, float)) and isinstance(first_ts, (int, float)):
                                    meta['end_timestamp_ms'] = int(last_ts)
                                    meta['duration_seconds'] = round(max(0.0, (last_ts - first_ts) / 1000.0), 3)
                            tmp = path.with_suffix('.tmp')
                            tmp.write_text(json.dumps(meta, indent=2))
                            tmp.replace(path)
                    meta['has_smart_analysis'] = (session_dir / 'smart_analysis.json').is_file()
                    result.append(meta)
                except (OSError,ValueError):
                    continue
        result.sort(key=lambda m: m.get('start_timestamp_ms') or 0, reverse=True)
        return result
