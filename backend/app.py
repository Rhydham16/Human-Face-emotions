import asyncio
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
from .services.storage import SessionStorage
from .services.telemetry import Telemetry
from .services.vision import Vision

class StartRequest(BaseModel):
    driver_id: Optional[str] = Field(None,max_length=200)
    notes: Optional[str] = Field(None,max_length=4000)

class MarkerRequest(BaseModel):
    label: str = Field(min_length=1,max_length=100)
    note: Optional[str] = Field(None,max_length=4000)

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
        aggregator.latest = aggregator.snapshot()
        aggregator.latest['telemetry_events'] = []
        aggregator.latest['analysis'] = await asyncio.to_thread(active_analyzer.analyze, [])
        vision.start(asyncio.get_running_loop())
        tasks = [asyncio.create_task(telemetry.run()),asyncio.create_task(aggregator.run())]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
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
