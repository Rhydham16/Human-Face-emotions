import {useEffect,useRef,useState} from 'react';
import {appendBounded,demoSnapshot,parseSnapshot,reconnectDelay,type Snapshot} from './contract';
export const API=(import.meta.env.VITE_API_BASE_URL||'http://127.0.0.1:8000').replace(/\/$/,'');
export const WS=import.meta.env.VITE_WS_URL||API.replace(/^http/,'ws')+'/ws/live';
export async function request<T>(path:string,body?:unknown):Promise<T>{
 const response=await fetch(API+path,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(10000)});
 if(!response.ok){let detail='';try{const data=await response.json();detail=typeof data.detail==='string'?data.detail:JSON.stringify(data.detail);}catch{/* HTTP status is sufficient */}throw new Error(detail||`Request failed (${response.status})`);}
 return response.json();
}
export function useTelemetry(demo:boolean){
 const [snapshot,setSnapshot]=useState<Snapshot|null>(null),[history,setHistory]=useState<Snapshot[]>([]),[connected,setConnected]=useState(false),[error,setError]=useState('');
 const latest=useRef<Snapshot|null>(null);
 useEffect(()=>{
  let stopped=false,attempt=0,socket:WebSocket|undefined,timer:ReturnType<typeof setTimeout>|undefined,lastSeen=0,lastDraw=0;
  latest.current=null;setSnapshot(null);setHistory([]);setError('');setConnected(false);
  const accept=(s:Snapshot)=>{latest.current=s;lastSeen=Date.now();setConnected(true);setError('');};
  const connect=()=>{socket=new WebSocket(WS);socket.onmessage=e=>{try{accept(parseSnapshot(e.data));attempt=0;}catch(err){setError((err as Error).message);}};socket.onerror=()=>setError('Backend unavailable. Retrying automatically.');socket.onclose=()=>{if(stopped)return;setConnected(false);timer=setTimeout(connect,reconnectDelay(attempt++));};};
  if(!demo) connect();
  const tick=setInterval(()=>{if(demo)accept(demoSnapshot(Date.now()));if(lastSeen&&Date.now()-lastSeen>3500){setConnected(false);setError('Live data is stale. Waiting for the backend.');}if(latest.current&&Date.now()-lastDraw>=195){setSnapshot(latest.current);if(Date.now()-lastSeen<3500)setHistory(h=>appendBounded(h,latest.current!));lastDraw=Date.now();}},200);
  return()=>{stopped=true;clearInterval(tick);clearTimeout(timer);socket?.close();};
 },[demo]);
 return {snapshot,history,connected,error};
}
