export const emotions = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise'] as const;
export const labels = ['calm','drowsy','distracted','stressed'] as const;
export type Label = typeof labels[number];
export type Analysis = {phase2_ready:boolean;model_mode?:string;score:number|null;raw_score?:number|null;grade?:string|null;risk_level?:string;state:string;state_probabilities?:Record<string,number>;subscores?:Record<string,number|null>;alerts?:string[];modalities_used?:Record<string,boolean>;features_summary?:{hr_bpm_delta?:number|null;rmssd_ms?:number|null;sdnn_ms?:number|null;hrv_available?:boolean}};
export type Snapshot = {host_timestamp_ms:number;esp_timestamp_ms:number|null;vision:{probabilities:Record<string,number>;dominant_emotion:string|null;confidence:number|null;face_detected:boolean;face_count:number;face_box:{x:number;y:number;w:number;h:number}|null;face_center?:{x:number;y:number}|null;face_offset:{x:number;y:number}|null;simulated:boolean};imu:({ax:number;ay:number;az:number;gx:number;gy:number;gz:number;accel_magnitude:number;gyro_magnitude:number;jerk:number|null;pitch:number;roll:number})|null;polar:({connected:boolean;hr_bpm:number|null;contact:boolean|null;rr_intervals_ms:number[];measurement_age_ms?:number|null;hrv:{rr_count:number;rmssd_ms:number|null;sdnn_ms:number|null;mean_hr_bpm:number|null;hrv_available?:boolean}})|null;health:{vision_stale:boolean;imu_connected:boolean;esp_connected:boolean;polar_connected:boolean;simulation:boolean;vision_age_ms?:number|null;telemetry_age_ms?:number|null};session:{session_id:string;label:string|null;sample_count:number}|null;analysis:Analysis};
export type Session = {session_id:string;driver_id:string|null;notes:string|null;start_timestamp_ms:number;end_timestamp_ms:number|null;duration_seconds:number|null;sample_count:number;label?:string|null;has_smart_analysis?:boolean;markers?:{host_timestamp_ms:number;label:string;note:string|null}[]};
export type Scorecard = {session_id:string;overall_score:number|null;min_score:number|null;max_score:number|null;grade:string|null;risk_level:string;sample_count:number;duration_seconds:number|null;state_distribution:Record<string,number>;emotion_distribution:Record<string,number>;hr_summary:{min_bpm:number|null;mean_bpm:number|null;max_bpm:number|null;mean_rmssd_ms:number|null;hrv_available:boolean};risk_events:{state:string;start_timestamp_ms:number;end_timestamp_ms:number;min_score:number|null;alerts:string[]}[]};
const object = (v:unknown):v is Record<string,unknown> => !!v && typeof v==='object' && !Array.isArray(v);
const number = (v:unknown):v is number => typeof v==='number' && Number.isFinite(v);
export function parseSnapshot(raw:string):Snapshot {
  const d:unknown=JSON.parse(raw);
  if(!object(d)||!number(d.host_timestamp_ms)||!object(d.health)||!object(d.vision)||!object(d.analysis)) throw new Error('Incomplete live snapshot');
  const vision=d.vision;
  for(const k of ['vision_stale','imu_connected','esp_connected','polar_connected','simulation']) if(typeof d.health[k]!=='boolean') throw new Error('Invalid sensor health');
  if(!object(vision.probabilities)||emotions.some(k=>!number((vision.probabilities as Record<string,unknown>)[k]))) throw new Error('Invalid emotion probabilities');
  if(d.analysis.score!==null && (!number(d.analysis.score)||d.analysis.score<0||d.analysis.score>100)) throw new Error('Invalid score');
  if(typeof d.analysis.state!=='string'||typeof d.analysis.phase2_ready!=='boolean') throw new Error('Invalid analysis');
  if(d.imu!==null && (!object(d.imu)||['ax','ay','az','gx','gy','gz','pitch','roll','gyro_magnitude'].some(k=>!number((d.imu as Record<string,unknown>)[k])))) throw new Error('Invalid IMU');
  if(d.polar!==null && (!object(d.polar)||!object(d.polar.hrv))) throw new Error('Invalid Polar payload');
  const nullableNumber=(v:unknown)=>v===null||number(v);
  if(object(d.polar)) {
    const hrv=d.polar.hrv as Record<string,unknown>;
    if(!nullableNumber(d.polar.hr_bpm)||!nullableNumber(hrv.rmssd_ms)||!nullableNumber(hrv.sdnn_ms)) throw new Error('Invalid biometrics');
  }
  if(d.analysis.alerts!==undefined&&(!Array.isArray(d.analysis.alerts)||d.analysis.alerts.some(a=>typeof a!=='string'))) throw new Error('Invalid alerts');
  if(d.analysis.subscores!==undefined&&(!object(d.analysis.subscores)||Object.values(d.analysis.subscores).some(v=>!nullableNumber(v)))) throw new Error('Invalid subscores');
  if(!nullableNumber(vision.confidence)) throw new Error('Invalid confidence');
  if(vision.face_box!==null&&(!object(vision.face_box)||['x','y','w','h'].some(k=>!number((vision.face_box as Record<string,unknown>)[k])))) throw new Error('Invalid face box');
  return d as unknown as Snapshot;
}
export function appendBounded<T>(items:T[], item:T, max=300):T[]{return [...items.slice(-(max-1)),item].slice(-max);}
export function videoAvailable(s:Snapshot|null,connected:boolean){return !!(connected&&s&&!s.health.simulation&&!s.vision.simulated&&!s.health.vision_stale);}
export function hrvText(s:Snapshot|null,connected=true){if(!connected||!s?.health.polar_connected) return 'HRV unavailable · sensor offline';if(s.polar?.hrv.rmssd_ms==null) return 'HRV unavailable (no RR intervals)';return `${s.polar.hrv.rmssd_ms.toFixed(1)} ms RMSSD`;}
export function reconnectDelay(attempt:number){return Math.min(1000*2**Math.min(attempt,5),30000);}
export function demoSnapshot(t:number,rr=false):Snapshot {
 const phase=t/8000, hr=Math.round(73+3*Math.sin(phase)),score=92+2*Math.sin(phase/2);
 return {host_timestamp_ms:t,esp_timestamp_ms:t%4294967296,vision:{probabilities:{Angry:.01,Disgust:.01,Fear:.02,Happy:.12,Neutral:.8,Sad:.02,Surprise:.02},dominant_emotion:'Neutral',confidence:.8,face_detected:true,face_count:1,face_box:{x:.35+.015*Math.sin(phase),y:.2,w:.3,h:.6},face_offset:{x:.015*Math.sin(phase),y:0},simulated:true},imu:{ax:.1*Math.sin(phase),ay:.15,az:9.81,gx:.5,gy:.3,gz:.2,accel_magnitude:9.81,gyro_magnitude:2+Math.sin(phase),jerk:.8+.2*Math.cos(phase),pitch:2*Math.sin(phase),roll:1.2*Math.cos(phase)},polar:{connected:true,hr_bpm:hr,rr_intervals_ms:[],contact:true,measurement_age_ms:100,hrv:{rr_count:rr?10:0,rmssd_ms:rr?42:null,sdnn_ms:rr?46:null,mean_hr_bpm:rr?hr:null,hrv_available:rr}},health:{vision_stale:false,imu_connected:true,esp_connected:true,polar_connected:true,simulation:true},session:null,analysis:{phase2_ready:true,model_mode:'browser_demo',score,raw_score:score,grade:'A',risk_level:'low',state:'calm',subscores:{emotional_composure:96,physiological_readiness:91,attention_stability:94},alerts:[],state_probabilities:{calm:.94,drowsy:.02,distracted:.02,stressed:.02},features_summary:{hr_bpm_delta:hr-72,hrv_available:rr}}};
}
