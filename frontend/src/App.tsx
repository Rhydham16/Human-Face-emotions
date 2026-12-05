import {useEffect,useRef,useState} from 'react';
import {emotions,labels,videoAvailable,hrvText,type Snapshot,type Session,type Scorecard} from './contract';
import {API,request,useTelemetry} from './useTelemetry';

const fmt=(n:number|null|undefined,d=0)=>n==null?'Unavailable':n.toFixed(d);
const title=(s:string)=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const duration=(n:number|null)=>n==null?'Recording':`${Math.floor(n/60)}m ${Math.floor(n%60)}s`;

type ScannedDevice = {name:string;address:string;rssi:number|null;role:'watch'|'polar'|null};
type BleDeviceState = {connected:boolean;name:string|null;address:string|null;error:string|null;packets?:number};
type SensorsStatus = {simulate:boolean;transport:string;camera_enabled:boolean;watch_side:'auto'|'right'|'left';watch_address:string;polar_address:string;devices:Record<string,BleDeviceState>;camera?:{camera:boolean;model:boolean;error:string|null}};
type SmartAnalysis = {
  session_id:string;
  provider:string;
  model:string;
  generated_at_ms:number;
  headline:string;
  summary:string;
  driving_insights:string[];
  risk_findings:string[];
  recommendations:string[];
  confidence_note:string;
  stats?:{modality_coverage_pct?:Record<string,number>};
};

function Icon({name,size=19}:{name:string;size?:number}){
  const paths:Record<string,string>={
    grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
    pulse:'M2 12h5l3-8 4 16 3-8h5',
    history:'M3 11a9 9 0 1 1 2 7 M3 4v7h7 M12 7v5l3 2',
    settings:'M4 7h16 M4 17h16 M8 4v6 M16 14v6',
    camera:'M3 6h12v12H3z M15 10l6-3v10l-6-3',
    heart:'M12 20S2 14 2 8a5 5 0 0 1 10-1 5 5 0 0 1 10 1c0 6-10 12-10 12Z',
    motion:'M12 2v20 M2 12h20 M8 6l4-4 4 4 M18 8l4 4-4 4',
    refresh:'M20 8a8 8 0 0 0-14-3L3 8 M3 3v5h5 M4 16a8 8 0 0 0 14 3l3-3 M21 21v-5h-5',
    download:'M12 3v12 M7 10l5 5 5-5 M4 16v5h16v-5',
    close:'M6 6l12 12 M18 6L6 18',
    shield:'M12 2l9 4v6c0 5-9 10-9 10S3 17 3 12V6z M8 12l3 3 5-6',
    record:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18',
    bolt:'M13 2L4 14h7l-1 8 10-13h-7z',
    sparkle:'M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8Z'
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]||paths.pulse}/></svg>;
}

function Pill({children,kind=''}:{children:React.ReactNode;kind?:string}){
  return <span className={'pill '+kind}>{children}</span>;
}

function Chart({data,compact=false,motion=false}:{data:Snapshot[];compact?:boolean;motion?:boolean}){
  const line=(key:'score'|'hr')=>data.map((s,i)=>{
    const value=motion?(key==='score'?s.imu?.gyro_magnitude:s.imu?.jerk):(key==='score'?s.analysis.score:(s.polar?.hr_bpm&&s.polar.hr_bpm>0?s.polar.hr_bpm:null));
    const limit=motion?30:140;
    return value==null?null:`${i/Math.max(data.length-1,1)*600},${110-Math.min(value,limit)/limit*100}`;
  }).filter(Boolean).join(' ');
  return (
    <svg className={compact?'sparkline':'timeline'} viewBox="0 0 600 125" preserveAspectRatio="none" role="img" aria-label={motion?'Rolling angular velocity and jerk':'Rolling score and heart rate'}>
      <g stroke="#eef0f6" strokeDasharray="4 5">{[20,50,80,110].map(y=><path key={y} d={`M0 ${y}H600`}/>)}</g>
      <polyline points={line('score')} fill="none" stroke="#84cc16" strokeWidth="2.5" vectorEffect="non-scaling-stroke"/>
      <polyline points={line('hr')} fill="none" stroke="#8b5cf6" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
    </svg>
  );
}

function Gauge({score,grade}:{score:number|null;grade?:string|null}){
  return (
    <div className="gauge">
      <svg viewBox="0 0 220 150">
        <path d="M30 120a80 80 0 1 1 160 0" pathLength="100" stroke="#eceef4"/>
        <path d="M30 120a80 80 0 1 1 160 0" pathLength="100" stroke="#a3e635" strokeDasharray={`${score??0} 100`}/>
      </svg>
      <div>
        <strong>{score==null?'—':Math.round(score)}</strong>
        <span>out of 100 <b>{grade??'—'}</b></span>
      </div>
    </div>
  );
}

function download(name:string,content:string,mime='application/json'){
  const url=URL.createObjectURL(new Blob([content],{type:mime}));
  const a=document.createElement('a');
  a.href=url;a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

function demoCard(session:Session,rows:Snapshot[]):Scorecard{
  const scores=rows.flatMap(s=>s.analysis.score==null?[]:[s.analysis.score]);
  const hrs=rows.flatMap(s=>s.polar?.hr_bpm==null?[]:[s.polar.hr_bpm]);
  const mean=(a:number[])=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null;
  return {session_id:session.session_id,overall_score:mean(scores),min_score:scores.length?Math.min(...scores):null,max_score:scores.length?Math.max(...scores):null,grade:scores.length?'A':null,risk_level:scores.length?'low':'unknown',sample_count:rows.length,duration_seconds:session.duration_seconds,state_distribution:rows.length?{calm:1}:{},emotion_distribution:rows.length?{Neutral:1}:{},hr_summary:{min_bpm:hrs.length?Math.min(...hrs):null,mean_bpm:mean(hrs),max_bpm:hrs.length?Math.max(...hrs):null,mean_rmssd_ms:null,hrv_available:false},risk_events:[]};
}

export default function App(){
  const [demo,setDemo]=useState(false);
  const [view,setView]=useState<'cockpit'|'history'|'settings'>('cockpit');
  const {snapshot:s,history,connected,error}=useTelemetry(demo);
  const [overlay,setOverlay]=useState(true);
  const [videoFailed,setVideoFailed]=useState(false);
  const [videoKey,setVideoKey]=useState(0);
  const [busy,setBusy]=useState(false);
  const [notice,setNotice]=useState('');
  const [driver,setDriver]=useState('');
  const [notes,setNotes]=useState('');
  const [markerNote,setMarkerNote]=useState('');
  const [sessions,setSessions]=useState<Session[]>([]);
  const [localSession,setLocalSession]=useState<Session|null>(null);
  const [card,setCard]=useState<Scorecard|null>(null);
  const [smart,setSmart]=useState<SmartAnalysis|null>(null);
  const [smartLoading,setSmartLoading]=useState(false);
  const [smartError,setSmartError]=useState('');
  const [status,setStatus]=useState<Record<string,unknown>|null>(null);
  const [pairOpen,setPairOpen]=useState(false);
  const [scanning,setScanning]=useState(false);
  const [scanError,setScanError]=useState('');
  const [scanned,setScanned]=useState<ScannedDevice[]>([]);
  const [sensorStatus,setSensorStatus]=useState<SensorsStatus|null>(null);
  const [watchAddr,setWatchAddr]=useState('');
  const [polarAddr,setPolarAddr]=useState('');
  const [watchSide,setWatchSide]=useState<'auto'|'right'|'left'>('auto');
  const [camEnabled,setCamEnabled]=useState(true);

  const demoSessions=useRef<Session[]>([]);
  const records=useRef<Record<string,Snapshot[]>>({});
  const dialog=useRef<HTMLDialogElement>(null);
  const pairDialog=useRef<HTMLDialogElement>(null);

  const active=demo?(localSession?{session_id:localSession.session_id,label:localSession.label??null,sample_count:localSession.sample_count}:null):s?.session;
  const online=connected;
  const score=online?s?.analysis.score??null:null;
  const analysis=s?.analysis;
  const polarOnline=Boolean(online&&s?.health.polar_connected&&s?.polar?.connected);
  const hrVal=polarOnline&&s?.polar?.hr_bpm!=null&&s.polar.hr_bpm>0?s.polar.hr_bpm:null;

  const loadSessions=async()=>{
    const list=demo?demoSessions.current:await request<Session[]>('/sessions');
    setSessions(list);
  };
  const loadSensorStatus=async()=>{
    const st=await request<SensorsStatus>('/sensors/status');
    setSensorStatus(st);
    setWatchAddr(prev=>prev||st.watch_address||'');
    setPolarAddr(prev=>prev||st.polar_address||'');
    setWatchSide(st.watch_side||'auto');
    setCamEnabled(st.camera_enabled);
  };
  async function act(fn:()=>Promise<void>){
    setBusy(true);setNotice('');
    try{await fn();}catch(e){setNotice((e as Error).message);}finally{setBusy(false);}
  }

  useEffect(()=>{setVideoFailed(false);setVideoKey(k=>k+1);},[demo,s?.health.simulation,s?.health.vision_stale]);
  useEffect(()=>{
    if(!demo&&online){void loadSensorStatus().catch(()=>{});}
  },[demo,online,s?.health.simulation]);
  useEffect(()=>{
    if(view==='history')void act(loadSessions);
    if(view==='settings'&&!demo)void act(async()=>{setStatus(await request('/analysis/status'));await loadSensorStatus();});
  },[view,demo]);
  useEffect(()=>{if(card&&!dialog.current?.open)dialog.current?.showModal();},[card]);
  useEffect(()=>{
    if(!pairOpen)return;
    if(!pairDialog.current?.open)pairDialog.current?.showModal();
    void loadSensorStatus().catch(e=>setScanError((e as Error).message));
    const t=setInterval(()=>{void loadSensorStatus().catch(()=>{});},2000);
    return()=>clearInterval(t);
  },[pairOpen]);
  useEffect(()=>{
    if(!demo||!localSession||!s)return;
    const rows=records.current[localSession.session_id];
    if(rows.length>=3000){setNotice('Browser demo recording reached its 10-minute limit. Stop to export.');return;}
    rows.push({...s,session:{session_id:localSession.session_id,label:localSession.label??null,sample_count:rows.length}});
    setLocalSession(prev=>prev?{...prev,sample_count:rows.length}:null);
  },[s]);

  const changeMode=()=>{
    if(active){setNotice('Stop the active recording before changing modes.');return;}
    setDemo(!demo);setSessions([]);setStatus(null);setNotice('');
  };

  const scanBle=async()=>{
    setScanning(true);setScanError('');
    try{
      const res=await request<{devices:ScannedDevice[];bluetooth_available:boolean;error:string|null}>('/sensors/scan');
      setScanned(res.devices||[]);
      if(res.error)setScanError(res.error);
      const w=res.devices.find(d=>d.role==='watch');
      const p=res.devices.find(d=>d.role==='polar');
      if(w&&!watchAddr)setWatchAddr(w.address);
      if(p&&!polarAddr)setPolarAddr(p.address);
    }catch(e){setScanError((e as Error).message);}
    finally{setScanning(false);}
  };

  const pairSensors=(mode:'ble'|'simulation')=>act(async()=>{
    if(demo&&active){setNotice('Stop the active browser demo recording before connecting live sensors.');return;}
    const res=await request<SensorsStatus>('/sensors/pair',{mode,watch_address:watchAddr.trim(),polar_address:polarAddr.trim(),watch_side:watchSide,camera_enabled:camEnabled});
    setSensorStatus(res);setDemo(false);setVideoFailed(false);
    pairDialog.current?.close();setPairOpen(false);
    setNotice(mode==='ble'?'BLE pairing active — connecting to Watch, Polar, and webcam…':'Switched backend to simulated sensors.');
  });

  const openCard=(session:Session)=>act(async()=>{
    setSmart(null);setSmartError('');
    if(demo){setCard(demoCard(session,records.current[session.session_id]??[]));return;}
    const sc=await request<Scorecard>(`/sessions/${session.session_id}/analysis`);
    setCard(sc);
    try{
      const existing=await request<SmartAnalysis>(`/sessions/${session.session_id}/smart-analysis`);
      setSmart(existing);
    }catch{/* Not generated yet; user can generate on demand */}
  });

  const generateSmart=(sessionId:string,force=false)=>async()=>{
    setSmartLoading(true);setSmartError('');
    try{
      const res=await request<SmartAnalysis>(`/sessions/${sessionId}/smart-analysis${force?'?force=true':''}`,{});
      setSmart(res);
      await loadSessions();
    }catch(e){setSmartError((e as Error).message);}
    finally{setSmartLoading(false);}
  };

  const start=()=>act(async()=>{
    if(demo){
      const session:Session={session_id:crypto.randomUUID().replaceAll('-',''),driver_id:driver||'Demo driver',notes,start_timestamp_ms:Date.now(),end_timestamp_ms:null,duration_seconds:null,sample_count:0,label:null,markers:[]};
      records.current[session.session_id]=[];setLocalSession(session);
    }else{
      await request('/session/start',{driver_id:driver||null,notes:notes||null});
    }
    setNotice('Recording started. Add ground-truth markers below.');
  });

  const stop=()=>act(async()=>{
    if(demo&&localSession){
      const ended={...localSession,end_timestamp_ms:Date.now(),duration_seconds:(Date.now()-localSession.start_timestamp_ms)/1000};
      demoSessions.current=[ended,...demoSessions.current];
      setLocalSession(null);setSessions(demoSessions.current);
      setNotice('Demo recording saved in this tab.');
      return;
    }
    const stopped=await request<Session>('/session/stop',{});
    await loadSessions();
    setNotice(`Trip ${stopped.session_id.slice(0,8)} saved (${stopped.sample_count} samples).`);
    await openCard(stopped);
  });

  const marker=(label:string)=>act(async()=>{
    if(demo)setLocalSession(prev=>prev?{...prev,label,markers:[...(prev.markers??[]),{host_timestamp_ms:Date.now(),label,note:markerNote||null}]}:null);
    else await request('/session/marker',{label,note:markerNote||null});
    setMarkerNote('');setNotice(`Marker added: ${title(label)}`);
  });

  const control=(path:string)=>act(async()=>{
    if(demo){setNotice('Browser demo uses illustrative values. Connect the backend to manage its analyzer.');return;}
    const result=await request<Record<string,unknown>>(path,{});
    setStatus(result);setNotice('Analyzer updated.');
  });

  const exportData=(id:string,format:'csv'|'jsonl')=>act(async()=>{
    if(!demo){
      const response=await fetch(`${API}/sessions/${id}/export?format=${format}`,{signal:AbortSignal.timeout(10000)});
      if(!response.ok)throw new Error(`Export failed (${response.status})`);
      download(`${id}.${format}`,await response.text(),format==='csv'?'text/csv':'application/x-ndjson');
      return;
    }
    const rows=(records.current[id]??[]).map(row=>({...row,label:row.session?.label??null}));
    if(format==='jsonl')download(`demo-${id}.jsonl`,rows.map(row=>JSON.stringify(row)).join('\n')+'\n','application/x-ndjson');
    else{
      const keys=['host_timestamp_ms','label','vision','imu','polar','health','analysis','session'] as const;
      const cell=(v:unknown)=>'"'+(typeof v==='object'?JSON.stringify(v):String(v??'')).replaceAll('"','""')+'"';
      download(`demo-${id}.csv`,[keys.join(','),...rows.map(row=>keys.map(k=>cell(row[k])).join(','))].join('\n'),'text/csv');
    }
  });

  const face=s?.vision.face_box;
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={e=>{e.preventDefault();setView('cockpit');}}>
          <span className="brand-symbol"><Icon name="pulse" size={24}/></span>
          <span>DrivePulse<span className="brand-dot">®</span></span>
        </a>
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {([['cockpit','grid','Live cockpit'],['history','history','Trip history'],['settings','settings','System settings']] as const).map(([key,icon,label])=>(
            <button key={key} className={view===key?'nav-item selected':'nav-item'} onClick={()=>setView(key)}>
              <Icon name={icon} size={18}/>{label}{key==='cockpit'&&online&&<span className="nav-live"/>}
            </button>
          ))}
        </nav>
        <div className="side-bottom">
          <div className="side-promo">
            <Icon name="sparkle" size={24}/>
            <h3>Multimodal Driver Intelligence</h3>
            <p>Vision emotion, Polar heart rate, and 6-axis IMU fused with Groq smart trip insights.</p>
            <span className="tiny-tag">EXPERIMENTAL RESEARCH</span>
          </div>
          <div className="profile">
            <div className="avatar">DP</div>
            <div>
              <strong>DrivePulse Studio</strong>
              <small>{demo?'Tab demo':'Backend connected'}</small>
            </div>
          </div>
        </div>
      </aside>

      <main>
        <header className="topbar">
          <div>
            <p className="eyebrow">MULTIMODAL TELEMETRY &amp; AI ANALYTICS</p>
            <h1>{view==='cockpit'?'Live Driver Cockpit':view==='history'?'Recorded Trips & Smart Analysis':'System & Sensor Settings'}</h1>
            <p className="subtitle">{view==='cockpit'?'Real-time facial expressions, Polar Verity heart rate, ESP32 Watch motion, and Phase 2 scoring.':view==='history'?'All trips persisted to disk with end-of-trip scorecards, CSV/JSONL exports, and Groq AI analysis.':'Pair BLE sensors, switch transport modes, and manage the Phase 2 analyzer.'}</p>
          </div>
          <div className="header-actions">
            <button className="button primary pair-trigger" onClick={()=>setPairOpen(true)}><Icon name="bolt" size={16}/>Pair sensors</button>
            <button className={'mode-switch '+(demo?'demo':'')} onClick={changeMode}><span className="status-dot"/>{demo?'Browser demo':'Live backend'}<span className="switch-track"><i/></span></button>
          </div>
        </header>

        <section className="statusbar" aria-label="System health">
          {[
            ['Backend WS',!demo&&online],
            ['Webcam AI',online&&!s?.health.vision_stale],
            ['ESP32 Watch IMU',online&&!!s?.health.imu_connected],
            ['Polar Sense HR',polarOnline],
          ].map(([name,ok])=>(
            <span key={String(name)} className={'sensor '+(ok?'on':'off')}>
              <i/>{name}{demo&&name==='Backend WS'?<small>(Demo)</small>:null}
            </span>
          ))}
          <div className="status-spacer"/>
          {(demo||s?.health.simulation)&&<Pill kind="lime">{demo?'BROWSER DEMO':'SIMULATED SENSORS'}</Pill>}
          {!demo&&s&&!s.health.simulation&&<Pill kind="ink">LIVE BLE HARDWARE</Pill>}
          <span className="model-badge">{demo?'Preview':analysis?.model_mode==='ml'?'ML model':analysis?.model_mode==='heuristic_fusion'?'Heuristic fusion':'Raw collection'}</span>
          <button className="icon-button" title="Reset baseline" aria-label="Reset baseline" disabled={busy||demo} onClick={()=>control('/analysis/reset_baseline')}><Icon name="refresh" size={16}/></button>
        </section>

        {(notice||error)&&<div className={'message '+(error?'warning':'')} role="status"><span>{notice||error}</span>{notice&&<button aria-label="Dismiss message" onClick={()=>setNotice('')}><Icon name="close" size={15}/></button>}</div>}

        {view==='cockpit'&&<>
          <div className="overview-grid">
            <section className="card rating-card">
              <div className="card-heading">
                <span className="icon-tile lavender"><Icon name="shield"/></span>
                <div><h3>Driver rating</h3><p>Experimental Phase 2 score</p></div>
                <Pill kind={score!=null&&score>=80?'lime':'muted'}>{score==null?'No data':title(analysis?.risk_level??'unknown')+' risk'}</Pill>
              </div>
              <Gauge score={score} grade={analysis?.grade}/>
              <div className="rating-state">
                <strong>{online?title(analysis?.state??'insufficient_data'):'Waiting for signals'}</strong>
                <p>{demo?'Preview mode — switch to Live backend for real sensors.':'Experimental interpretation of active modalities.'}</p>
              </div>
              <div className="subscores">
                {[['emotional_composure','Emotional composure'],['physiological_readiness','Physiological readiness'],['attention_stability','Attention & motion']].map(([key,label])=>(
                  <div key={key}>
                    <div><span>{label}</span><b>{online?fmt(analysis?.subscores?.[key]):'—'}</b></div>
                    <div className="progress"><i style={{width:`${online?analysis?.subscores?.[key]??0:0}%`}}/></div>
                  </div>
                ))}
              </div>
            </section>

            <section className="card video-card">
              <div className="card-heading">
                <span className="icon-tile peach"><Icon name="camera"/></span>
                <div><h3>Vision &amp; expression</h3><p>{demo||s?.health.simulation?'Synthetic face positioning':'Live webcam emotion AI'}</p></div>
                {online&&s?.vision.dominant_emotion&&<Pill kind="lime">{s.vision.dominant_emotion}{s.vision.confidence!=null?` ${Math.round(s.vision.confidence*100)}%`:''}</Pill>}
                <label className="overlay-toggle"><input type="checkbox" checked={overlay} onChange={e=>setOverlay(e.target.checked)}/>Overlay</label>
              </div>
              <div className="video-stage">
                {videoAvailable(s,online)&&!videoFailed
                  ?<img key={videoKey} alt="Live camera with facial expression detection" src={`${API}/video_feed?overlay=${overlay}&v=${videoKey}`} onError={()=>setVideoFailed(true)}/>
                  :<>
                    <div className="camera-grid"/>
                    <svg className="face-illustration" viewBox="0 0 240 220" aria-hidden="true"><path d="M72 92c0-48 96-48 96 0v35c0 55-96 55-96 0z M85 99h18 M139 99h18 M120 101v28h10 M99 145q22 12 43 0 M55 220q5-48 45-51 M185 220q-5-48-45-51"/></svg>
                    {overlay&&face&&<div className="face-reticle" style={{left:`${face.x*100}%`,top:`${face.y*100}%`,width:`${face.w*100}%`,height:`${face.h*100}%`}}><span>{s?.vision.dominant_emotion??'No face'}</span></div>}
                    <span className="video-placeholder-label">{demo||s?.health.simulation?'SIMULATION · NO CAMERA FEED':!online?'WAITING FOR BACKEND':s?.health.vision_stale?'INITIALIZING CAMERA & MODEL…':'CAMERA UNAVAILABLE'}</span>
                  </>}
                <span className="video-tag">{online&&s?.vision.face_detected?'Face detected':online&&!s?.health.vision_stale?'No face in frame':'Camera offline'}</span>
                <div className="video-footer">
                  <span>EXPRESSION <b>{online?s?.vision.dominant_emotion??(!s?.health.vision_stale?'No face in frame':'Initializing…'):'Unavailable'}</b></span>
                  <span>CONFIDENCE <b>{online&&s?.vision.confidence!=null?Math.round(s.vision.confidence*100)+'%':'—'}</b></span>
                </div>
              </div>
              <div className="emotion-chart compact-emotions">
                {emotions.map(label=>(
                  <div key={label}>
                    <span>{label}</span>
                    <div className="emotion-track"><i className={label===s?.vision.dominant_emotion?'dominant':''} style={{width:`${online?(s?.vision.probabilities[label]??0)*100:0}%`}}/></div>
                    <b>{online?Math.round((s?.vision.probabilities[label]??0)*100):0}%</b>
                  </div>
                ))}
              </div>
            </section>

            <div className="signal-stack">
              <section className="card biometric-card">
                <div className="card-heading">
                  <span className="icon-tile pink"><Icon name="heart"/></span>
                  <div><h3>Heart &amp; rhythm</h3><p>Polar Sense / Verity</p></div>
                  <span className={'mini-live '+(polarOnline?'on':'')}>{polarOnline?(hrVal!=null?'Streaming':'Connected · Acquiring'):'Offline'}</span>
                </div>
                <div className="bpm">
                  <strong>{polarOnline?(hrVal!=null?hrVal:'—'):'Unavailable'}</strong>
                  <span>{polarOnline&&hrVal==null?'Waiting for pulse':'BPM'}</span>
                  <small>{analysis?.features_summary?.hr_bpm_delta!=null&&polarOnline?`${analysis.features_summary.hr_bpm_delta>=0?'+':''}${fmt(analysis.features_summary.hr_bpm_delta)} vs baseline`:''}</small>
                </div>
                <Chart data={history} compact/>
                <div className="bio-footer">
                  <span><i className={'contact-dot '+(s?.polar?.contact?'on':'')}/>{s?.polar?.contact===true?'Skin contact detected':s?.polar?.contact===false?'Check skin contact':'Contact unknown'}</span>
                  <span>{online&&s?.polar?.hrv.sdnn_ms!=null?`${fmt(s.polar.hrv.sdnn_ms,1)} ms SDNN`:'SDNN unavailable'}</span>
                </div>
                <div className="hrv-info">{hrvText(s,online)}</div>
              </section>

              <section className="card motion-card">
                <div className="card-heading">
                  <span className="icon-tile lime"><Icon name="motion"/></span>
                  <div><h3>Motion &amp; balance</h3><p>ESP32 Watch · 6-axis IMU</p></div>
                  <span className={'mini-live '+(online&&s?.health.imu_connected?'on':'')}>{online&&s?.health.imu_connected?'Streaming':'Offline'}</span>
                </div>
                <div className="attitude">
                  <div className="attitude-orbit"><div className="attitude-line" style={{transform:`rotate(${online?s?.imu?.roll??0:0}deg) translateY(${online?s?.imu?.pitch??0:0}px)`}}/><Icon name="motion" size={26}/></div>
                  <div><span>PITCH <b>{fmt(online?s?.imu?.pitch:null,1)}°</b></span><span>ROLL <b>{fmt(online?s?.imu?.roll:null,1)}°</b></span></div>
                </div>
                <div className="motion-values">
                  <span>Angular velocity<strong>{fmt(online?s?.imu?.gyro_magnitude:null,1)} <small>deg/s</small></strong></span>
                  <span className={(s?.imu?.jerk??0)>12?'danger-text':''}>Jerk<strong>{fmt(online?s?.imu?.jerk:null,1)} <small>m/s³</small></strong></span>
                </div>
                <Chart data={history} compact motion/>
                <p className="motion-chart-caption">60s motion history · gyro (lime) / jerk (violet)</p>
              </section>
            </div>
          </div>

          {!!analysis?.alerts?.length&&<div className="alerts" role="status"><Icon name="bolt"/><span>{analysis.alerts.join(' · ')}</span></div>}

          <div className="bottom-grid">
            <section className="card timeline-card">
              <div className="card-heading">
                <div><h3>The journey, in real time</h3><p>Experimental score &amp; heart rate · last 60 seconds</p></div>
                <div className="chart-key"><span><i/>Score</span><span><i/>Heart rate</span></div>
              </div>
              <div className="chart-shell"><div className="chart-axis"><span>140</span><span>70</span><span>0</span></div><Chart data={history}/></div>
              <div className="time-labels"><span>60s ago</span><span>40s</span><span>20s</span><span>Now</span></div>
            </section>

            <section className="card insight-card">
              <Icon name="sparkle" size={26}/>
              <h3>Smart Trip Analysis</h3>
              <p>Record your drive with synchronized Watch, Polar, and Webcam signals, then generate a Groq-powered trip summary and coaching report.</p>
              <button className="button primary" onClick={()=>setView('history')}>Open Trip History &amp; AI</button>
            </section>
          </div>

          <section className="card recorder" id="recorder">
            <div className="card-heading">
              <span className={'icon-tile '+(active?'pink':'lavender')}><Icon name="record"/></span>
              <div><h3>{active?'Recording trip to disk':'Record a trip'}</h3><p>{active?`${active.session_id.slice(0,12)} · ${active.sample_count} samples · ${active.label?title(active.label):'Unlabeled'}`:demo?'Demo recordings stay in this tab only.':'Synchronized JSONL + CSV saved automatically to sessions/.'}</p></div>
              <Pill kind={active?'pink':'muted'}>{active?'RECORDING':'READY'}</Pill>
            </div>
            <div className="record-controls">
              <label>Driver ID<input value={driver} onChange={e=>setDriver(e.target.value)} placeholder="e.g. driver-01" disabled={!!active} maxLength={200}/></label>
              <label>Trip notes<input value={notes} onChange={e=>setNotes(e.target.value)} placeholder="Route or test notes" disabled={!!active} maxLength={4000}/></label>
              <button className={active?'button stop':'button primary'} onClick={active?stop:start} disabled={busy||(!demo&&!online)}><Icon name="record" size={16}/>{active?'Stop & analyze':'Start recording'}</button>
            </div>
            <div className="marker-bar">
              <span>GROUND TRUTH</span>
              {labels.map(label=><button key={label} disabled={!active||busy} className={active?.label===label?'marker active':'marker'} onClick={()=>marker(label)}>{title(label)}</button>)}
              <input aria-label="Optional marker note" value={markerNote} onChange={e=>setMarkerNote(e.target.value)} placeholder="Optional marker note" disabled={!active} maxLength={4000}/>
            </div>
          </section>
        </>}

        {view==='history'&&(
          <section className="history-view">
            <div className="section-title">
              <h2>Recorded trips <span className="count-tag">{sessions.length}</span></h2>
              <button className="button secondary" disabled={busy} onClick={()=>act(loadSessions)}><Icon name="refresh" size={16}/>Refresh</button>
            </div>
            {sessions.length===0
              ?<div className="card empty-state"><span className="icon-tile lavender"><Icon name="history" size={30}/></span><h2>No recorded trips yet.</h2><p>Start a recording in the Live cockpit to save synchronized sensor streams and generate Groq smart trip analysis.</p><button className="button primary" onClick={()=>setView('cockpit')}>Go to live cockpit</button></div>
              :<div className="card session-list">
                {sessions.map(session=>(
                  <article key={session.session_id}>
                    <span className="icon-tile lime"><Icon name="history"/></span>
                    <div className="session-main">
                      <h3>{session.driver_id||'DrivePulse Trip'} {demo?<Pill kind="lime">DEMO</Pill>:session.has_smart_analysis?<Pill kind="lime">AI Analyzed</Pill>:null}</h3>
                      <p>{new Date(session.start_timestamp_ms).toLocaleString()} · {session.session_id.slice(0,8)}{session.notes?` · ${session.notes}`:''}</p>
                    </div>
                    <span className="session-metrics">{duration(session.duration_seconds)}<small>{session.sample_count} samples · {session.markers?.length??0} markers</small></span>
                    <div className="session-actions">
                      <button className="button primary" disabled={busy||!session.end_timestamp_ms} onClick={()=>openCard(session)}><Icon name="sparkle" size={15}/>Scorecard &amp; AI</button>
                      <button className="button secondary" disabled={!session.end_timestamp_ms||busy} onClick={()=>exportData(session.session_id,'csv')}>CSV</button>
                      <button className="button secondary" disabled={!session.end_timestamp_ms||busy} onClick={()=>exportData(session.session_id,'jsonl')}>JSONL</button>
                    </div>
                  </article>
                ))}
              </div>}
          </section>
        )}

        {view==='settings'&&(
          <section className="settings-grid">
            <div className="card">
              <h2>Sensors &amp; data connection</h2>
              <p className="subtitle">Manage BLE pairing and backend transport.</p>
              <div className="setting-row"><span>Data source</span><b>{demo?'Browser demo':sensorStatus&&!sensorStatus.simulate?`Backend (${sensorStatus.transport.toUpperCase()})`:'Backend simulation'}</b></div>
              <div className="setting-row"><span>Backend API</span><code>{API}</code></div>
              <div className="setting-row"><span>ESP32 Watch BLE</span><b>{sensorStatus?.devices?.watch?.connected?`${sensorStatus.devices.watch.name||sensorStatus.devices.watch.address}`:'Disconnected'}</b></div>
              <div className="setting-row"><span>Polar Sense BLE</span><b>{sensorStatus?.devices?.polar?.connected?`${sensorStatus.devices.polar.name||sensorStatus.devices.polar.address}`:'Disconnected'}</b></div>
              <div className="control-buttons">
                <button className="button primary" onClick={()=>setPairOpen(true)}><Icon name="bolt" size={16}/>Pair BLE sensors</button>
                <button className="button secondary" onClick={changeMode}>{demo?'Connect live backend':'Switch to browser demo'}</button>
              </div>
            </div>
            <div className="card">
              <h2>Analyzer controls</h2>
              <p className="subtitle">Experimental Phase 2 model &amp; baseline settings.</p>
              <div className="setting-row"><span>Model mode</span><b>{demo?'Browser demo':String(status?.model_mode??analysis?.model_mode??'Unavailable')}</b></div>
              <div className="setting-row"><span>Smart AI engine</span><b>Groq API</b></div>
              <div className="control-buttons">
                <button className="button secondary" disabled={demo||busy} onClick={()=>control('/analysis/reset_baseline')}><Icon name="refresh" size={16}/>Reset baseline</button>
                <button className="button secondary" disabled={demo||busy} onClick={()=>control('/analysis/reload_model')}>Reload model</button>
              </div>
              {status?.model_load_error!=null&&<p className="warning">{String(status.model_load_error)}</p>}
              <p className="setting-note">Scores and AI trip summaries are experimental engineering outputs, not validated clinical or driving-fitness assessments.</p>
            </div>
          </section>
        )}

        <footer>
          <span>DrivePulse Multimodal Telemetry</span>
          <span>{demo?'Browser demo':'Real backend'} · Experimental insights</span>
        </footer>
      </main>

      <dialog ref={dialog} className="scorecard-dialog" onCancel={()=>setCard(null)} onClick={e=>{if(e.target===dialog.current){dialog.current?.close();setCard(null);}}}>
        {card&&(
          <>
            <div className="card-heading">
              <div><p className="eyebrow">END-OF-TRIP SCORECARD &amp; GROQ SMART ANALYSIS</p><h2>Trip {card.session_id.slice(0,8)}</h2></div>
              <button className="icon-button" aria-label="Close scorecard" onClick={()=>{dialog.current?.close();setCard(null);}}><Icon name="close"/></button>
            </div>

            <div className="scorecard-summary">
              <Gauge score={card.overall_score} grade={card.grade}/>
              <div>
                <Pill kind="lime">{title(card.risk_level)} risk</Pill>
                <h3>{duration(card.duration_seconds)} · {card.sample_count} samples</h3>
                <p>Score range: {fmt(card.min_score)} – {fmt(card.max_score)}</p>
                <p>Heart rate min / mean / max: {fmt(card.hr_summary.min_bpm)} / {fmt(card.hr_summary.mean_bpm)} / {fmt(card.hr_summary.max_bpm)} BPM</p>
                <p>{card.hr_summary.hrv_available?`Mean RMSSD: ${fmt(card.hr_summary.mean_rmssd_ms,1)} ms`:'HRV unavailable (no RR intervals)'}</p>
              </div>
            </div>

            {!demo&&(
              <section className="smart-panel">
                <div className="smart-head">
                  <div>
                    <span className="pill lime"><Icon name="sparkle" size={13}/>Groq Smart Analysis</span>
                    {smart&&<small className="smart-model">Model: {smart.model}</small>}
                  </div>
                  <button className="button primary" disabled={smartLoading} onClick={generateSmart(card.session_id,Boolean(smart))}>
                    <Icon name="sparkle" size={15}/>{smartLoading?'Analyzing with Groq…':smart?'Regenerate AI analysis':'Generate smart analysis'}
                  </button>
                </div>
                {smartError&&<div className="message warning"><span>{smartError}</span></div>}
                {smart?(
                  <div className="smart-body">
                    <h4>{smart.headline}</h4>
                    <p>{smart.summary}</p>
                    {smart.stats?.modality_coverage_pct&&(
                      <div className="coverage-chips">
                        {Object.entries(smart.stats.modality_coverage_pct).map(([k,v])=>(
                          <span key={k} className="pill muted">{title(k)}: {v}%</span>
                        ))}
                      </div>
                    )}
                    <div className="smart-cols">
                      <div>
                        <h5>Key Insights</h5>
                        <ul>{smart.driving_insights.map((item,i)=><li key={i}>{item}</li>)}</ul>
                      </div>
                      <div>
                        <h5>Risk &amp; Sensor Findings</h5>
                        <ul>{smart.risk_findings.map((item,i)=><li key={i}>{item}</li>)}</ul>
                      </div>
                    </div>
                    <div>
                      <h5>Recommendations</h5>
                      <ul>{smart.recommendations.map((item,i)=><li key={i}>{item}</li>)}</ul>
                    </div>
                    <small className="smart-note">{smart.confidence_note}</small>
                  </div>
                ):!smartLoading&&(
                  <p className="subtitle">Click &ldquo;Generate smart analysis&rdquo; to evaluate this recorded trip with Groq AI.</p>
                )}
              </section>
            )}

            <div className="distribution-grid">
              {([['Driver states',card.state_distribution],['Facial expressions',card.emotion_distribution]] as const).map(([heading,dist])=>(
                <section key={heading}>
                  <h3>{heading}</h3>
                  {Object.entries(dist).map(([key,value])=>(
                    <div className="distribution" key={key}>
                      <span>{title(key)}</span>
                      <div className="progress"><i style={{width:`${value*100}%`}}/></div>
                      <b>{Math.round(value*100)}%</b>
                    </div>
                  ))}
                </section>
              ))}
            </div>

            <h3>Flagged moments</h3>
            {card.risk_events.length
              ?card.risk_events.map((event,i)=>(
                <div className="risk-event" key={i}>
                  <strong>{title(event.state)}</strong>
                  <span>{new Date(event.start_timestamp_ms).toLocaleTimeString()} – {new Date(event.end_timestamp_ms).toLocaleTimeString()} · Min score {fmt(event.min_score)}</span>
                  <p>{event.alerts.join(' · ')}</p>
                </div>
              ))
              :<p className="subtitle">No flagged moments in this recording.</p>}

            <div className="modal-actions">
              <button className="button secondary" disabled={busy} onClick={()=>exportData(card.session_id,'csv')}>Export CSV</button>
              <button className="button secondary" disabled={busy} onClick={()=>exportData(card.session_id,'jsonl')}>Export JSONL</button>
              <button className="button primary" onClick={()=>download(`scorecard-${card.session_id}.json`,JSON.stringify(card,null,2))}>Save scorecard</button>
            </div>
          </>
        )}
      </dialog>

      <dialog ref={pairDialog} className="scorecard-dialog pair-dialog" onCancel={()=>setPairOpen(false)} onClick={e=>{if(e.target===pairDialog.current){pairDialog.current?.close();setPairOpen(false);}}}>
        {pairOpen&&(
          <>
            <div className="card-heading">
              <div><p className="eyebrow">BLUETOOTH LE &amp; WEBCAM</p><h2>Pair sensors for real-time telemetry</h2></div>
              <button className="icon-button" aria-label="Close sensor pairing" onClick={()=>{pairDialog.current?.close();setPairOpen(false);}}><Icon name="close"/></button>
            </div>
            <div className="pair-status-grid">
              <div className="pair-status-card"><span>Backend mode</span><strong>{sensorStatus?sensorStatus.simulate?'Simulated sensors':`Live ${sensorStatus.transport.toUpperCase()}`:'Connecting…'}</strong></div>
              <div className="pair-status-card"><span>ESP32 Watch IMU</span><strong>{sensorStatus?.devices?.watch?.connected?`Connected (${sensorStatus.devices.watch.name||sensorStatus.devices.watch.address})`:sensorStatus?.simulate?'Simulation active':sensorStatus?.devices?.watch?.error||'Scanning / disconnected'}</strong></div>
              <div className="pair-status-card"><span>Polar Sense / Verity</span><strong>{sensorStatus?.devices?.polar?.connected?`Connected (${sensorStatus.devices.polar.name||sensorStatus.devices.polar.address})`:sensorStatus?.simulate?'Simulation active':sensorStatus?.devices?.polar?.error||'Scanning / disconnected'}</strong></div>
            </div>
            <div className="pair-scan-bar">
              <button className="button secondary" disabled={scanning||busy} onClick={()=>void scanBle()}><Icon name="refresh" size={16}/>{scanning?'Scanning BLE…':'Scan nearby BLE sensors'}</button>
              <span className="subtitle">Keep Bluetooth enabled and ensure Polar Sense is in Heart Rate mode on skin.</span>
            </div>
            {scanError&&<div className="message warning" role="status"><span>{scanError}</span></div>}
            <div className="device-list">
              {scanned.length===0
                ?<p className="subtitle">Click &ldquo;Scan nearby BLE sensors&rdquo; or leave addresses blank to auto-match ESP32 Watch &amp; Polar Sense.</p>
                :scanned.map(dev=>(
                  <div key={dev.address} className="device-row">
                    <div><strong>{dev.name}</strong><small>{dev.address}{dev.rssi!=null?` · ${dev.rssi} dBm`:''}</small></div>
                    {dev.role&&<Pill kind="lime">{dev.role==='watch'?'ESP32 Watch':'Polar Sense'}</Pill>}
                    <div className="device-pick">
                      <button className={'button secondary '+(watchAddr===dev.address?'picked':'')} onClick={()=>setWatchAddr(dev.address)}>Use as Watch</button>
                      <button className={'button secondary '+(polarAddr===dev.address?'picked':'')} onClick={()=>setPolarAddr(dev.address)}>Use as Polar</button>
                    </div>
                  </div>
                ))}
            </div>
            <div className="pair-fields">
              <label>ESP32 Watch address (optional)
                <div className="pair-input-row"><input value={watchAddr} onChange={e=>setWatchAddr(e.target.value)} placeholder="Auto-discover ESP32 Watch"/><button type="button" className="button secondary compact-clear" onClick={()=>setWatchAddr('')}>Auto</button></div>
              </label>
              <label>Watch side
                <select value={watchSide} onChange={e=>setWatchSide(e.target.value as 'auto'|'right'|'left')}><option value="auto">Auto (any watch)</option><option value="right">Right</option><option value="left">Left</option></select>
              </label>
              <label>Polar Sense / Verity address (optional)
                <div className="pair-input-row"><input value={polarAddr} onChange={e=>setPolarAddr(e.target.value)} placeholder="Auto-discover Polar Sense"/><button type="button" className="button secondary compact-clear" onClick={()=>setPolarAddr('')}>Auto</button></div>
              </label>
              <label className="pair-cam-toggle"><input type="checkbox" checked={camEnabled} onChange={e=>setCamEnabled(e.target.checked)}/>Enable laptop webcam facial emotion detection (model.h5)</label>
            </div>
            <div className="modal-actions">
              <button className="button secondary" disabled={busy} onClick={()=>void pairSensors('simulation')}>Use simulated sensors</button>
              <button className="button primary" disabled={busy} onClick={()=>void pairSensors('ble')}>Pair &amp; stream live data</button>
            </div>
          </>
        )}
      </dialog>
    </div>
  );
}
