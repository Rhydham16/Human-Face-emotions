import argparse
import os
import uvicorn

parser = argparse.ArgumentParser(description='DrivePulse multimodal backend')
parser.add_argument('--simulate', action='store_true')
parser.add_argument('--host',default='127.0.0.1')
parser.add_argument('--port',type=int,default=8000)
args=parser.parse_args()
if args.simulate:
    os.environ['SIMULATE_HARDWARE']='true'
if os.environ.get('PRELOAD_VISION', 'true').lower() == 'true':
    try:
        from .config import Settings
        from .services.vision import preload_vision_assets
        s = Settings.from_env()
        preload_vision_assets(s.model_path, s.cascade_path)
    except Exception as exc:
        print(f'[DrivePulse] Vision preload skipped: {exc}')
uvicorn.run('backend.app:app',host=args.host,port=args.port)
