"""Environment configuration; legacy ML dependencies are optional for simulation."""
import os
from pathlib import Path
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]

class Settings(BaseModel):
    simulate: bool = False
    camera_enabled: bool = True
    camera_index: int = 0
    vision_fps: float = Field(15, gt=0, le=60)
    tick_hz: float = Field(10, gt=0, le=50)
    buffer_seconds: float = Field(60, gt=0)
    stale_seconds: float = Field(3, gt=0)
    hrv_seconds: float = Field(60, gt=0)
    transport: str = Field('ble', pattern='^(ble|serial|udp|websocket)$')
    watch_side: str = Field('auto', pattern='^(auto|right|left)$')
    watch_address: str = ''
    polar_address: str = ''
    watch_accel_unit: str = Field('unknown', pattern='^(unknown|mps2|g)$')
    watch_gyro_unit: str = Field('unknown', pattern='^(unknown|radps|dps)$')
    serial_port: str = '/dev/ttyACM0'
    serial_baud: int = Field(115200, gt=0)
    udp_host: str = '0.0.0.0'
    udp_port: int = Field(8766, ge=1, le=65535)
    websocket_url: str = 'ws://192.168.1.50:81'
    sessions_dir: Path = ROOT / 'sessions'
    model_path: Path = ROOT / 'model.h5'
    cascade_path: Path = ROOT / 'HaarcascadeclassifierCascadeClassifier.xml'
    enable_phase2: bool = True
    phase2_window_seconds: float = Field(5.0, gt=0)
    phase2_model_path: Path = ROOT / 'backend' / 'models' / 'driver_behavior_model.joblib'
    cors_origins: list[str] = ['http://localhost:3000', 'http://localhost:5173', 'http://127.0.0.1:5173']
    groq_api_key: str = ''
    groq_model: str = 'openai/gpt-oss-120b'

    @classmethod
    def from_env(cls):
        env_file = ROOT / 'backend' / '.env'
        file_env = {}
        if env_file.is_file():
            for line in env_file.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, v = line.split('=', 1)
                file_env[k.strip()] = v.strip().strip('"').strip("'")
        values = {}
        for name in cls.model_fields:
            key = 'SIMULATE_HARDWARE' if name == 'simulate' else name.upper()
            raw = os.environ.get(key)
            if raw is None and key in ('GROQ_API_KEY', 'GROQ_MODEL'):
                raw = file_env.get(key)
            if raw is not None:
                values[name] = [v.strip() for v in raw.split(',') if v.strip()] if name == 'cors_origins' else raw
        return cls(**values)
