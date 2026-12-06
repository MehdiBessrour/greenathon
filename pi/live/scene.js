let render3d=()=>{}, updateTerrain=()=>{};
try{
const scene=new THREE.Scene(),renderer=new THREE.WebGLRenderer({antialias:true}),camera=new THREE.PerspectiveCamera(54,1,.1,320);
renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));world.appendChild(renderer.domElement);scene.background=new THREE.Color(0x8d877f);
scene.add(new THREE.HemisphereLight(0xfff7df,0x827363,2));const sun=new THREE.DirectionalLight(0xfff0cc,3);sun.position.set(-24,44,33);scene.add(sun);
const mat=c=>new THREE.MeshStandardMaterial({color:c,roughness:.82});
function mesh(g,c,x,y,z,parent=scene){const m=new THREE.Mesh(g,mat(c));m.position.set(x,y,z);parent.add(m);return m}
function box(w,h,d,c,x,y,z,parent){return mesh(new THREE.BoxGeometry(w,h,d),c,x,y,z,parent)}
let seed=100;function rand(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
// Fond = la plage de la VIDÉO : panorama construit à partir des images (24_sim_trajectory.py), à la même échelle (2 cm/px).
fetch('/trajectory.json').then(r=>r.json()).then(T=>{
  const rgb=T.couleur_moyenne_rgb||[141,135,129];const c=new THREE.Color(rgb[0]/255,rgb[1]/255,rgb[2]/255);
  scene.background=c;scene.fog=new THREE.FogExp2(c,.006);box(400,.3,400,c.getHex(),0,-.2,0);
  const P=T.panorama;if(!P)return;
  new THREE.TextureLoader().load('/panorama.jpg',tex=>{tex.colorSpace=THREE.SRGBColorSpace;
    const pano=new THREE.Mesh(new THREE.PlaneGeometry(P.largeur_px*.02,P.hauteur_px*.02),new THREE.MeshBasicMaterial({map:tex}));
    pano.rotation.x=-Math.PI/2;pano.position.set((P.x_min_px+P.largeur_px/2)*.02,.005,(P.y_min_px+P.hauteur_px/2)*.02);scene.add(pano);
    // trajectoire de la caméra (vidéo) dessinée au sol
    const pts=T.trajectoire.map(p=>new THREE.Vector3(p.x*.02,.03,p.y*.02));
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:0xffd24a})));
  });
}).catch(()=>{});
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
let lastX=0,lastZ=0,sx=null,sz=null;
render3d=(x,y,t)=>{if(sx===null||Math.hypot(x*.02-sx,y*.02-sz)>4){sx=x*.02;sz=y*.02}sx+=(x*.02-sx)*.35;sz+=(y*.02-sz)*.35;const p={x:sx,z:sz};
if(Math.hypot(p.x-lastX,p.z-lastZ)>.005)drone.rotation.y=Math.atan2(p.x-lastX,p.z-lastZ);
lastX=p.x;lastZ=p.z;
drone.position.set(p.x,8,p.z);
rotors.forEach((r,j)=>r.rotation.y=t*64*(j%2?1:-1));shadow.position.set(p.x,.06,p.z);const w=world.clientWidth,h=world.clientHeight;if(w&&h){if(renderer.domElement.width!==Math.floor(w*renderer.getPixelRatio()) || renderer.domElement.height!==Math.floor(h*renderer.getPixelRatio()))renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();camera.position.set(p.x+7,12.5,p.z+12);camera.lookAt(p.x,6.2,p.z);renderer.render(scene,camera)}};
}catch(e){world.textContent='Rendu 3D indisponible : activer WebGL dans le navigateur du PC.'}
