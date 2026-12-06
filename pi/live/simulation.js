const byId = id => document.getElementById(id);
const readings = [
  ['FPS modèle', 'fps', '', 2], ['Latence p95', 'p95', ' ms', 0], ['Latence p50','p50',' ms',0],
  ['Réseau p50','net_p50',' ms',0], ['Puissance nette','w_net',' W',2], ['Énergie / image','j_img',' J',3],
  ['Température SoC','temp',' °C',1], ['Bridage','throttled','',0], ['CPU','cpu',' %',0],
  ['RAM processus','rss',' Mo',0], ['Détections / image','dets','',1],
];
const cells=readings.map(([name])=>{
  const cell=document.createElement('div'),label=document.createElement('span'),value=document.createElement('b');
  cell.className='metric';label.textContent=name;value.textContent='—';
  cell.append(label,value);byId('metrics').append(cell);return value;
});
const shown=[];
function showMetrics(values){
  values=Object.assign({},values);const now=performance.now();while(shown.length&&now-shown[0]>5000)shown.shift();values.fps_aff=shown.length>1?(shown.length-1)/((shown.at(-1)-shown[0])/1000):null;
  readings.forEach(([,key,unit,digits],i)=>{
    const val=values[key];
    cells[i].textContent=val==null?'—':typeof val==='number'?val.toFixed(digits)+unit:val;
  });
}
let running=false, review=false, lastId=-1, current=null, displayToken=0;
const buffer=[];
const decode=src=>{const img=new Image();img.src='data:image/jpeg;base64,'+src;return img.decode().then(()=>img)};
async function display(f){
  if(!f)return;
  const token=++displayToken;
  const [original,masked]=await Promise.all([decode(f.raw),decode(f.mask)]);
  if(token!==displayToken)return;
  shown.push(performance.now());byId('raw').src=original.src;byId('masked').src=masked.src;current=f;
  byId('cx').textContent='X '+(f.x*.02).toFixed(1)+' m';
  byId('cy').textContent='Y '+(f.y*.02).toFixed(1)+' m';
  byId('clock').textContent=(review?'Relecture':'Direct')+' · image '+(f.position+1)+' / '+f.total+(f.t_video!=null?' · t '+f.t_video.toFixed(1)+' s':'')+(f.vitesse_m_s!=null?' · '+f.vitesse_m_s.toFixed(2)+' m/s':'')+' · '+f.tracking+' · '+f.model;
  showMetrics(f.metrics);
}
byId('seek').oninput=()=>{review=true;byId('direct').hidden=false;display(buffer[Number(byId('seek').value)])};
byId('direct').onclick=()=>{review=false;byId('direct').hidden=true;byId('seek').value=buffer.length-1;display(buffer.at(-1))};
byId('theme').onclick=()=>document.body.classList.toggle('light');
byId('pause').onclick=async()=>{
  try{const r=await fetch(running?'/api/stop':'/api/start');if(!r.ok)throw Error();running=!running;byId('pause').textContent=running?'Pause':'Reprendre'}
  catch{byId('status').textContent='Commande non confirmée par le Pi.'}
};
// La Pi n'est prise que si cet onglet est VISIBLE ; caché ou fermé -> libérée tout de suite (la démo reprend)
const visible=()=>document.visibilityState==='visible';
const release=()=>{try{navigator.sendBeacon('/api/sim_release')}catch(e){fetch('/api/sim_release',{keepalive:true})}};
document.addEventListener('visibilitychange',()=>{if(!visible())release()});
addEventListener('pagehide',release);
async function poll(){
  if(!visible()){byId('status').textContent='Onglet caché : Pi rendue à la démo en direct';setTimeout(poll,500);return}
  try{
    const res=await fetch('/simulation.json?v=2&after='+lastId,{cache:'no-store'});
    if(!res.ok)throw Error();
    const d=await res.json();running=d.running;byId('pause').textContent=running?'Pause':'Reprendre';
    byId('status').textContent=(d.sensors_real?'Capteurs du Pi':'Capteurs simulés sur PC')+' · '+(running?d.phase:'en pause');
    if(!review)showMetrics(d.metrics);
    if(d.frame){
      lastId=d.frame.id;
      // Keep a bounded local replay. Freeze its range while the operator reviews it.
      if(!review){
        buffer.push(d.frame);if(buffer.length>40)buffer.shift();
        byId('seek').max=buffer.length-1;byId('seek').value=buffer.length-1;
        await display(d.frame);
      }
    }
  }catch{byId('status').textContent='Connexion au Pi interrompue · reconnexion…'}
  setTimeout(poll,250);
}
let previousPaint=0;
function animate(ms){
  if(visible() && current && ms-previousPaint>=85){render3d(current.x,current.y,running&&!review?ms/1000:current.id/10);previousPaint=ms}
  requestAnimationFrame(animate);
}
poll();requestAnimationFrame(animate);
