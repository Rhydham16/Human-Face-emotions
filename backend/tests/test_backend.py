import asyncio
import json
import math
import time
import pytest
from fastapi.testclient import TestClient
from backend.app import create_app
from backend.config import Settings
from backend.services.telemetry import Features, Telemetry, parse_packet
from backend.services.aggregator import Aggregator
from backend.services.storage import SessionStorage


def packet(stamp=0, rr=None, ax=0., connected=True):
    return json.dumps(dict(esp_timestamp_ms=stamp, imu=dict(ax=ax,ay=0.,az=9.80665,gx=0.,gy=0.,gz=0.),
        polar=dict(connected=connected,hr_bpm=75,rr_intervals_ms=rr or [],contact=True)))


def test_parser_validation():
    assert parse_packet(packet()).polar.hr_bpm==75
    for value in ['{}','not json',packet(rr=[0]),packet(rr=[float('nan')]),packet().replace('9.80665','Infinity'), ' '*16385]:
        with pytest.raises(ValueError):
            parse_packet(value)


def test_hrv_and_imu():
    features=Features(2)
    first=features.update(parse_packet(packet(rr=[800.,900.,1000.])),now=0)
    assert first['polar']['hrv']['rmssd_ms']==100
    assert first['polar']['hrv']['sdnn_ms']==100
    assert first['polar']['hrv']['mean_hr_bpm']==pytest.approx(60000/900)
    assert first['imu']['jerk'] is None
    second=features.update(parse_packet(packet(100,ax=1.)),now=.1)
    assert second['imu']['jerk']==pytest.approx(10)
    assert second['imu']['accel_magnitude']==pytest.approx(math.hypot(1,9.80665))
    assert second['polar']['hrv']['rr_count']==3 # carried HR never repeats RR
    assert features.update(parse_packet(packet(200)),now=3)['polar']['hrv']['rr_count']==0
    features.update(parse_packet(packet(300,rr=[800.])),now=3.1)
    assert features.update(parse_packet(packet(400,connected=False)),now=3.2)['polar']['hrv']['rr_count']==0


def test_jerk_wrap_and_restart():
    f=Features()
    f.update(parse_packet(packet(0xfffffff0)),now=0)
    assert f.update(parse_packet(packet(24,ax=1.)),now=.04)['imu']['jerk']==pytest.approx(25)
    assert f.update(parse_packet(packet(1)),now=.08)['imu']['jerk'] is None


def test_bad_packet_does_not_update_state():
    received=[]
    t=Telemetry(Settings(),received.append)
    t.accept('{}')
    assert not received and t.status['invalid_packets']==1
    t.accept(packet())
    assert len(received)==1


def test_staleness_and_ring(tmp_path):
    a=Aggregator(Settings(stale_seconds=.01,sessions_dir=tmp_path,buffer_seconds=1,tick_hz=10),SessionStorage(tmp_path))
    a.set_telemetry(Features().update(parse_packet(packet())))
    assert a.snapshot()['health']['imu_connected']
    a.telemetry_time-=1
    assert not a.snapshot()['health']['polar_connected']
    for n in range(20):
        a.buffer.append(n)
    assert len(a.buffer)==10


def test_api_recording_and_websocket(tmp_path):
    app=create_app(Settings(simulate=True,sessions_dir=tmp_path,tick_hz=25,enable_phase2=False))
    with TestClient(app) as client:
        assert client.get('/health').json()['simulation']
        assert client.get('/video_feed').status_code==503
        assert client.post('/session/marker',json={'label':'calm'}).status_code==409
        assert client.post('/session/stop').status_code==409
        started=client.post('/session/start',json={'driver_id':'test','notes':'synthetic'}).json()
        sid=started['session_id']
        assert client.post('/session/start').status_code==409
        assert client.get(f'/sessions/{sid}/export').status_code==409
        assert client.post('/session/marker',json={'label':''}).status_code==422
        assert client.post('/session/marker',json={'label':'calm','note':'test marker'}).status_code==200
        with client.websocket_connect('/ws/live') as ws:
            states=[ws.receive_json() for _ in range(4)]
        state=states[-1]
        assert state['analysis']['score'] is None
        assert len(state['vision']['probabilities'])==7
        assert state['health']['simulation']
        assert state['health']['imu_connected']
        events=[event for sample in states for event in sample['telemetry_events']]
        assert events
        assert 'host_timestamp_ms' in events[0]
        summary=client.post('/session/stop').json()
        assert summary['sample_count']>0
        assert summary['markers'][0]['label']=='calm'
        rows=client.get(f'/sessions/{sid}/export?format=jsonl').text.splitlines()
        assert len(rows)==summary['sample_count']
        assert json.loads(rows[-1])['label']=='calm'
        assert 'host_timestamp_ms' in client.get(f'/sessions/{sid}/export').text
        assert client.get('/sessions').json()[0]['session_id']==sid
        assert client.get('/sessions/bad/export').status_code==400
        assert client.get('/sessions/'+'a'*32+'/export').status_code==404
        assert client.get(f'/sessions/{sid}/export?format=exe').status_code==400
        assert client.get('/state/latest').status_code==200


def test_phase2_live_scoring_and_session_scorecard(tmp_path):
    app=create_app(Settings(simulate=True,sessions_dir=tmp_path,tick_hz=25,enable_phase2=True))
    with TestClient(app) as client:
        status=client.get('/analysis/status').json()
        assert status['phase2_ready'] is True
        assert status['model_mode']=='heuristic_fusion'
        sid=client.post('/session/start',json={'driver_id':'driver1'}).json()['session_id']
        assert client.get(f'/sessions/{sid}/analysis').status_code==409
        with client.websocket_connect('/ws/live') as ws:
            states=[ws.receive_json() for _ in range(5)]
        analysis=states[-1]['analysis']
        assert analysis['phase2_ready'] is True
        assert 0 <= analysis['score'] <= 100
        assert analysis['state'] in ('calm','drowsy','distracted','stressed')
        assert set(analysis['subscores'])=={'emotional_composure','physiological_readiness','attention_stability'}
        assert client.post('/analysis/reset_baseline').json()['reset'] is True
        client.post('/session/stop')
        scorecard=client.get(f'/sessions/{sid}/analysis').json()
        assert scorecard['session_id']==sid
        assert scorecard['overall_score'] is not None
        assert scorecard['grade'] in ('A','B','C','D','F')


def test_shutdown_closes_session(tmp_path):
    with TestClient(create_app(Settings(simulate=True,sessions_dir=tmp_path))) as client:
        sid=client.post('/session/start').json()['session_id']
    assert json.loads((tmp_path/sid/'metadata.json').read_text())['end_timestamp_ms'] is not None


def test_firmware_packet_contract():
    from backend.services.telemetry import Packet, IMU, Polar
    assert set(Packet.model_fields)=={'esp_timestamp_ms','imu','polar'}
    assert set(IMU.model_fields)=={'ax','ay','az','gx','gy','gz'}
    assert set(Polar.model_fields)=={'connected','hr_bpm','rr_intervals_ms','contact','energy_expended','measurement_age_ms'}
    wire=json.loads(packet())
    wire['polar'].update(energy_expended=123,measurement_age_ms=400,hr_bpm=300,rr_intervals_ms=[1000.,500.])
    assert parse_packet(json.dumps(wire)).polar.hr_bpm==300
    wire.update(imu=None)
    wire['polar']=dict(connected=False,hr_bpm=None,rr_intervals_ms=[],contact=None,measurement_age_ms=None)
    assert parse_packet(json.dumps(wire)).imu is None
    for key,value in [('connected',1),('hr_bpm','72'),('contact','true'),('measurement_age_ms',-1)]:
        bad=json.loads(json.dumps(wire))
        bad['polar'][key]=value
        with pytest.raises(ValueError): parse_packet(json.dumps(bad))
    wire['unknown']=1
    with pytest.raises(ValueError): parse_packet(json.dumps(wire))


@pytest.mark.parametrize('phase2',[False,True])
def test_analysis_controls_cors_and_errors(tmp_path,phase2):
    from starlette.websockets import WebSocketDisconnect
    app=create_app(Settings(simulate=True,sessions_dir=tmp_path,enable_phase2=phase2,
                            phase2_model_path=tmp_path/'missing.joblib'))
    origin={'Origin':'http://localhost:3000'}
    with TestClient(app) as client:
        for path in ['/health','/state/latest','/sessions','/analysis/status']:
            response=client.get(path,headers=origin)
            assert response.status_code==200
            assert response.headers['access-control-allow-origin']==origin['Origin']
        preflight=client.options('/session/start',headers=dict(origin, **{
            'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'}))
        assert preflight.status_code==200
        assert 'access-control-allow-origin' not in client.get('/health',headers={'Origin':'http://untrusted.example'}).headers
        for path in ['/analysis/reload_model','/analysis/reset_baseline']:
            assert client.post(path,headers=origin).status_code==200
        assert client.get('/analysis/status').json()['phase2_ready']==phase2
        assert client.get('/sessions/bad/analysis',headers=origin).status_code==400
        missing=client.get('/sessions/'+'a'*32+'/analysis',headers=origin)
        assert missing.status_code==404
        assert missing.headers['access-control-allow-origin']==origin['Origin']
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect('/ws/live',headers={'Origin':'http://untrusted.example'}):
                pass
        sid=client.post('/session/start').json()['session_id']
        client.post('/session/stop')
        (tmp_path/sid/'multimodal_stream.jsonl').write_text('{broken\n')
        assert client.get(f'/sessions/{sid}/analysis',headers=origin).status_code==422


def test_environment_defaults_and_cors(monkeypatch):
    monkeypatch.setenv('CORS_ORIGINS',' http://localhost:3000 , http://localhost:5173 ')
    monkeypatch.setenv('SIMULATE_HARDWARE','true')
    settings=Settings.from_env()
    assert settings.simulate
    assert settings.cors_origins==['http://localhost:3000','http://localhost:5173']
    assert Settings().serial_baud==115200
    assert Settings().udp_port==8766


def test_serial_fragmentation_invalid_lines_and_close(monkeypatch):
    import sys
    import types
    from collections import deque
    line=packet().encode()+b'\n'
    fragments=deque([b'boot message\n',line[:20],line[20:]])
    class Port:
        closed=False
        def read_until(self,*args):
            if fragments:
                return fragments.popleft()
            time.sleep(.005)
            return b''
        def close(self):
            self.closed=True
    port=Port()
    monkeypatch.setitem(sys.modules,'serial',types.SimpleNamespace(Serial=lambda *a,**kw:port))
    async def check():
        received=asyncio.Event()
        telemetry=Telemetry(Settings(simulate=False,transport='serial'),lambda value:received.set())
        task=asyncio.create_task(telemetry.run())
        try:
            await asyncio.wait_for(received.wait(),2)
            assert telemetry.status['invalid_packets']==1
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
        assert port.closed
    asyncio.run(check())
