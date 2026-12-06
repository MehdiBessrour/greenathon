let render3d=()=>{}, updateTerrain=()=>{};
try{
const scene=new THREE.Scene(),renderer=new THREE.WebGLRenderer({antialias:true}),camera=new THREE.PerspectiveCamera(54,1,.1,320);
renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));world.appendChild(renderer.domElement);scene.background=new THREE.Color(0xa9d6df);scene.fog=new THREE.FogExp2(0xc3dbe0,.009);
scene.add(new THREE.HemisphereLight(0xfff7df,0x827363,2));const sun=new THREE.DirectionalLight(0xfff0cc,3);sun.position.set(-24,44,33);scene.add(sun);
const mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.82});
function mesh(g,c,x,y,z,parent=scene){const m=new THREE.Mesh(g,mat(c));m.position.set(x,y,z);parent.add(m);return m}
function box(w,h,d,c,x,y,z,parent){return mesh(new THREE.BoxGeometry(w,h,d),c,x,y,z,parent)}
let seed=100;function rand(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
const sand=box(300,.3,300,0xe2c38c,0,-.2,0), sea=box(140,.22,300,0x36999f,-85,0,0);
for(let i=0;i<160;i++){let x=-15-rand()*65,z=rand()*160-80;box(.10,.04,1+rand()*4,0xa8dddd,x,.14,z)}
for(let j=0;j<35;j++){let z=rand()*160-80;const hill=mesh(new THREE.IcosahedronGeometry(1,1),j%2?0x92965f:0xa0a376,48+rand()*48,0,z);hill.scale.set(7+rand()*7,2+rand()*7,7+rand()*10)}
for(let i=0;i<95;i++){let x=rand()*44-12,z=rand()*68-14;const shell=mesh(new THREE.DodecahedronGeometry(.12+rand()*.18),[0xb1a489,0xc4b496,0x938c76][i%3],x,0,z);shell.scale.y=.4}
const drone=new THREE.Group();scene.add(drone);let body=box(1.18,.33,1.65,0x2e3b45,0,0,0,drone);box(.82,.18,1.02,0xdbe2de,0,.19,0,drone);box(.48,.33,.44,0x1f252a,0,-.31,-.53,drone);
const rotors=[];for(const dx of [-1,1])for(const dz of [-1,1]){
 const arm=box(.18,.15,1.62,0x43525a,dx*.68,.02,dz*.60,drone);arm.rotation.y=dx*dz*.84;
 mesh(new THREE.CylinderGeometry(.18,.18,.23,14),0x313940,dx*1.25,.13,dz*1.10,drone);
 const blade=box(1.35,.045,.13,0x263338,dx*1.25,.30,dz*1.10,drone);rotors.push(blade);
 box(.16,.10,.17,dz>0?0xea5946:0x7bcab1,dx*1.23,0,dz*1.11,drone)}
const shadow=mesh(new THREE.CircleGeometry(1.25,32),0xa89871,0,.05,0);shadow.rotation.x=-Math.PI/2;
// Place the current camera footprint on the virtual beach in local flight coordinates.
const groundTexture = new THREE.Texture();
groundTexture.colorSpace = THREE.SRGBColorSpace;
groundTexture.minFilter = THREE.LinearFilter;
groundTexture.generateMipmaps = false;
const footprint = new THREE.Mesh(new THREE.PlaneGeometry(12.8,12.8),
  new THREE.MeshBasicMaterial({map:groundTexture}));
footprint.rotation.x=-Math.PI/2;
scene.add(footprint);
updateTerrain=(img,x,y)=>{
  groundTexture.image=img; groundTexture.needsUpdate=true;
  footprint.position.set(x*.02,.015,y*.02);
};
let lastX=0,lastZ=0;
render3d=(x,y,t)=>{const p={x:x*.02,z:y*.02};
if(Math.hypot(p.x-lastX,p.z-lastZ)>.005)drone.rotation.y=Math.atan2(p.x-lastX,p.z-lastZ);
lastX=p.x;lastZ=p.z;
drone.position.set(p.x,8,p.z);
rotors.forEach((r,j)=>r.rotation.y=t*64*(j%2?1:-1));shadow.position.set(p.x,.06,p.z);const w=world.clientWidth,h=world.clientHeight;if(w&&h){if(renderer.domElement.width!==Math.floor(w*renderer.getPixelRatio()) || renderer.domElement.height!==Math.floor(h*renderer.getPixelRatio()))renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();camera.position.set(p.x+7,12.5,p.z+12);camera.lookAt(p.x,6.2,p.z);renderer.render(scene,camera)}};
}catch(e){world.textContent='Rendu 3D indisponible : activer WebGL dans le navigateur du PC.'}
