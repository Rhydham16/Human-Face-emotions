import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from .config import Settings
from .services.aggregator import Aggregator
from .services.analyzer_base import RawCollectionAnalyzer
from .services.phase2_analyzer import DrivePulseAnalyzer, summarize_session
from .services.smart_analysis import generate_smart_analysis
from .services.storage import SessionStorage
from .services.telemetry import Telemetry
from .services.vision import Vision

class StartRequest(BaseModel):
    driver_id: Optional[str] = Field(None,max_length=200)
    notes: Optional[str] = Field(None,max_length=4000)

class MarkerRequest(BaseModel):
    label: str = Field(min_length=1,max_length=100)
    note: Optional[str] = Field(None,max_length=4000)

class PairRequest(BaseModel):
    mode: str = Field('ble', pattern='^(ble|simulation)$')
    watch_address: Optional[str] = Field(None, max_length=128)
    polar_address: Optional[str] = Field(None, max_length=128)
    watch_side: Optional[str] = Field(None, pattern='^(auto|right|left)$')
    watch_accel_unit: Optional[str] = Field(None, pattern='^(unknown|mps2|g)$')
    watch_gyro_unit: Optional[str] = Field(None, pattern='^(unknown|radps|dps)$')
    camera_enabled: Optional[bool] = None

def create_app(settings=None, analyzer=None):
    settings = settings or Settings.from_env()
    @asynccontextmanager
    async def lifespan(app):
        active_analyzer = analyzer
        if active_analyzer is None:
            active_analyzer = await asyncio.to_thread(
                DrivePulseAnalyzer, window_seconds=settings.phase2_window_seconds,
                model_path=settings.phase2_model_path,
            ) if settings.enable_phase2 else RawCollectionAnalyzer()
        storage = SessionStorage(settings.sessions_dir)
        aggregator = Aggregator(settings,storage,active_analyzer)
        telemetry = Telemetry(settings,aggregator.set_telemetry)
        vision = Vision(settings,aggregator.set_vision)
        app.state.storage,app.state.aggregator = storage,aggregator
        app.state.telemetry,app.state.vision = telemetry,vision
        app.state.analyzer = active_analyzer
        app.state.settings = settings
        app.state.switch_lock = asyncio.Lock()
        aggregator.latest = aggregator.snapshot()
        aggregator.latest['telemetry_events'] = []
        aggregator.latest['analysis'] = await asyncio.to_thread(active_analyzer.analyze, [])
        vision.start(asyncio.get_running_loop())
        app.state.telemetry_task = asyncio.create_task(telemetry.run())
        aggregator_task = asyncio.create_task(aggregator.run())
        try:
            yield
        finally:
            for task in (app.state.telemetry_task, aggregator_task):
                task.cancel()
            await asyncio.gather(app.state.telemetry_task, aggregator_task, return_exceptions=True)
            await vision.stop()
            if storage.info():
                await asyncio.to_thread(storage.stop)

    app = FastAPI(title='DrivePulse Multimodal Backend',lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=settings.cors_origins,
        allow_credentials=False,allow_methods=['GET','POST'],allow_headers=['*'])

    @app.get('/health')
    async def health():
        state = app.state.aggregator.snapshot()
        return dict(simulation=settings.simulate,camera=app.state.vision.status,
            telemetry=dict(app.state.telemetry.status,connected=state['health']['esp_connected'] or state['health']['polar_connected'],transport='simulation' if settings.simulate else settings.transport),
            polar_connected=state['health']['polar_connected'],storage_error=app.state.storage.error,
            health=state['health'])

    def sensors_status_payload():
        return {
            'simulate': settings.simulate,
            'transport': 'simulation' if settings.simulate else settings.transport,
            'camera_enabled': settings.camera_enabled,
            'watch_side': settings.watch_side,
            'watch_address': settings.watch_address,
            'polar_address': settings.polar_address,
            'watch_accel_unit': settings.watch_accel_unit,
            'watch_gyro_unit': settings.watch_gyro_unit,
            'devices': app.state.telemetry.status.get('devices', {}),
            'telemetry': app.state.telemetry.status,
            'camera': app.state.vision.status,
        }

    @app.get('/sensors/status')
    async def sensors_status():
        return sensors_status_payload()

    @app.get('/sensors/scan')
    async def sensors_scan(timeout: float=4.0):
        from .services.ble_sensors import scan_ble_devices
        return await scan_ble_devices(timeout=max(1.0, min(float(timeout), 8.0)), watch_side=settings.watch_side)

    @app.post('/sensors/pair')
    async def sensors_pair(body: PairRequest):
        async with app.state.switch_lock:
            old_task = app.state.telemetry_task
            old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)

            settings.simulate = body.mode == 'simulation'
            if body.mode == 'ble':
                settings.transport = 'ble'
            if body.watch_address is not None:
                settings.watch_address = body.watch_address.strip()
            if body.polar_address is not None:
                settings.polar_address = body.polar_address.strip()
            if body.watch_side is not None:
                settings.watch_side = body.watch_side
            if body.watch_accel_unit is not None:
                settings.watch_accel_unit = body.watch_accel_unit
            if body.watch_gyro_unit is not None:
                settings.watch_gyro_unit = body.watch_gyro_unit
            if body.camera_enabled is not None:
                settings.camera_enabled = body.camera_enabled

            keep_vision = not settings.simulate and settings.camera_enabled and app.state.vision.thread and app.state.vision.thread.is_alive()
            if not keep_vision:
                await app.state.vision.stop()

            app.state.aggregator.reset_sensors()
            new_telemetry = Telemetry(settings, app.state.aggregator.set_telemetry)
            app.state.telemetry = new_telemetry
            if not settings.simulate and settings.transport == 'ble':
                new_telemetry.status['devices'] = {
                    role: dict(connected=False, name=None, address=None, error=None, packets=0)
                    for role in ('watch', 'polar')
                }
            if not keep_vision:
                app.state.vision.start(asyncio.get_running_loop())
            app.state.telemetry_task = asyncio.create_task(new_telemetry.run())
            return sensors_status_payload()

    @app.get('/state/latest')
    async def latest():
        return app.state.aggregator.latest

    @app.get('/video_feed')
    async def video(overlay: bool=True):
        if not app.state.vision.status['camera']:
            raise HTTPException(503,'Camera unavailable; simulation supplies state only')
        return StreamingResponse(app.state.vision.frames_stream(overlay),media_type='multipart/x-mixed-replace; boundary=frame')

    async def storage_call(method,*args):
        try:
            return await asyncio.to_thread(method,*args)
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc
        except OSError as exc:
            app.state.storage.error = str(exc)
            raise HTTPException(503, 'Session storage unavailable') from exc

    @app.post('/session/start')
    async def start(body: Optional[StartRequest]=None):
        body = body or StartRequest()
        return await storage_call(app.state.storage.start,body.driver_id,body.notes)

    @app.post('/session/stop')
    async def stop():
        return await storage_call(app.state.storage.stop)

    @app.post('/session/marker')
    async def marker(body: MarkerRequest):
        return await storage_call(app.state.storage.marker,body.label,body.note)

    @app.get('/sessions')
    async def sessions():
        return await asyncio.to_thread(app.state.storage.list_sessions)

    @app.get('/sessions/{session_id}/export')
    async def export(session_id: str, format: str='csv'):
        if not re.fullmatch('[0-9a-f]{32}',session_id) or format not in ('csv','jsonl'):
            raise HTTPException(400,'Invalid session ID or format')
        active = app.state.storage.info()
        if active and active['session_id']==session_id:
            raise HTTPException(409,'Stop recording before export')
        path = settings.sessions_dir/session_id/f'multimodal_stream.{format}'
        if not path.is_file():
            raise HTTPException(404,'Session not found')
        return FileResponse(path,media_type='text/csv' if format=='csv' else 'application/x-ndjson',filename=f'{session_id}.{format}')

    @app.get('/analysis/status')
    async def analysis_status():
        if hasattr(app.state.analyzer, 'status'):
            return await asyncio.to_thread(app.state.analyzer.status)
        return {'phase2_ready': False, 'model_mode': 'raw_collection_only'}

    @app.post('/analysis/reset_baseline')
    async def reset_baseline():
        if hasattr(app.state.analyzer, 'reset_baseline'):
            await asyncio.to_thread(app.state.analyzer.reset_baseline)
            return {'reset': True, 'status': await analysis_status()}
        return {'reset': False, 'status': await analysis_status()}

    @app.post('/analysis/reload_model')
    async def reload_model():
        if hasattr(app.state.analyzer, 'reload_model'):
            return await asyncio.to_thread(app.state.analyzer.reload_model)
        return await analysis_status()

    @app.get('/sessions/{session_id}/analysis')
    async def session_analysis(session_id: str):
        if not re.fullmatch('[0-9a-f]{32}',session_id):
            raise HTTPException(400,'Invalid session ID')
        active = app.state.storage.info()
        if active and active['session_id']==session_id:
            raise HTTPException(409,'Stop recording before generating session scorecard')
        session_dir = settings.sessions_dir/session_id
        if not (session_dir/'multimodal_stream.jsonl').is_file():
            raise HTTPException(404,'Session not found')
        try:
            return await asyncio.to_thread(
                summarize_session, session_dir, settings.phase2_model_path,
                settings.phase2_window_seconds,
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, 'Recorded session contains invalid data') from exc
        except OSError as exc:
            raise HTTPException(503, 'Session storage unavailable') from exc

    @app.get('/sessions/{session_id}/smart-analysis')
    async def get_smart_analysis(session_id: str):
        if not re.fullmatch('[0-9a-f]{32}', session_id):
            raise HTTPException(400, 'Invalid session ID')
        smart_path = settings.sessions_dir / session_id / 'smart_analysis.json'
        if not smart_path.is_file():
            raise HTTPException(404, 'Smart analysis not generated yet')
        try:
            return await asyncio.to_thread(lambda: json.loads(smart_path.read_text(encoding='utf-8')))
        except (OSError, ValueError) as exc:
            raise HTTPException(500, 'Could not read smart analysis') from exc

    @app.post('/sessions/{session_id}/smart-analysis')
    async def create_smart_analysis(session_id: str, force: bool = False):
        if not re.fullmatch('[0-9a-f]{32}', session_id):
            raise HTTPException(400, 'Invalid session ID')
        active = app.state.storage.info()
        if active and active['session_id'] == session_id:
            raise HTTPException(409, 'Stop recording before generating smart analysis')
        session_dir = settings.sessions_dir / session_id
        if not (session_dir / 'multimodal_stream.jsonl').is_file():
            raise HTTPException(404, 'Session not found')
        try:
            return await asyncio.to_thread(
                generate_smart_analysis,
                session_dir,
                settings.groq_api_key,
                settings.groq_model,
                settings.phase2_model_path,
                settings.phase2_window_seconds,
                force,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(502, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, 'Session storage unavailable') from exc

    @app.websocket('/ws/live')
    async def live(ws: WebSocket):
        origin = ws.headers.get('origin')
        if origin and origin not in settings.cors_origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        queue = asyncio.Queue(maxsize=1)
        aggregator = app.state.aggregator
        aggregator.subscribers.add(queue)
        async def sender():
            await ws.send_json(aggregator.latest)
            while True:
                await asyncio.wait_for(ws.send_json(await queue.get()),timeout=5)
        async def receiver():
            while True:
                await ws.receive_text()
        tasks = [asyncio.create_task(sender()),asyncio.create_task(receiver())]
        try:
            done,_ = await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect,RuntimeError,asyncio.TimeoutError):
            pass
        finally:
            aggregator.subscribers.discard(queue)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)

    return app

app = create_app()
