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
uvicorn.run('backend.app:app',host=args.host,port=args.port)
