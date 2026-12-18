
/* ================= shared ================= */
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
const BN=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const TIPS=[4,8,12,16,20];
const fitCanvas=(c,g)=>{const d=Math.min(devicePixelRatio||1,2),w=c.clientWidth,h=c.clientHeight;c.width=Math.max(1,Math.round(w*d));c.height=Math.max(1,Math.round(h*d));g.setTransform(d,0,0,d,0,0);return [w,h]};

/* ================= hero: Blender render sequence ================= */
{
const cv=document.getElementById('seq'),g=cv.getContext('2d'),tk=document.getElementById('tk'),wd=document.getElementById('wd'),fn=document.getElementById('fn');
const N=60,imgs=[];let ready=0,W=0,H=0,vis=true,on=false,shown=-1;
const draw=(i,a=1)=>{const im=imgs[i];if(!im||!im.complete||!im.naturalWidth)return false;
  const s=Math.min(W/im.naturalWidth,H/im.naturalHeight)*.98,w=im.naturalWidth*s,h=im.naturalHeight*s;
  g.globalAlpha=a;g.drawImage(im,(W-w)/2,(H-h)/2,w,h);g.globalAlpha=1;return true};
const ui=i=>{tk.style.width=(i/(N-1)*100).toFixed(1)+'%';fn.textContent=String(Math.round(i/(N-1)*29)+1).padStart(2,'0');const f=i===N-1;if(f!==on){on=f;wd.classList.toggle('on',f)}};
const size=()=>{[W,H]=fitCanvas(cv,g);shown=-1};
for(let i=0;i<N;i++){const im=new Image();im.decoding='async';im.src=`media/hero/${String(i).padStart(3,'0')}.webp`;im.onload=()=>{ready++;if(still&&i===N-1){g.clearRect(0,0,W,H);draw(N-1);ui(N-1)}else if(i===0&&shown<0){draw(0);ui(0)}};imgs.push(im)}
new ResizeObserver(()=>{size();const k=still?N-1:Math.max(0,shown);draw(k)}).observe(cv);size();
new IntersectionObserver(e=>{vis=e[0].isIntersecting}).observe(cv);
const PLAY=N/24*1000,HOLD=1100,FADE=420,CYC=PLAY+HOLD;
if(!still){let t0=null;const loop=t=>{requestAnimationFrame(loop);if(!vis||ready<N*.9)return;if(t0===null)t0=t;
  const c=(t-t0)%CYC;let i=c<PLAY?Math.min(N-1,Math.floor(c/PLAY*N)):N-1;
  if(c>CYC-FADE){g.clearRect(0,0,W,H);draw(N-1);draw(0,(c-(CYC-FADE))/FADE);ui(0);shown=-2;return}
  if(i!==shown){g.clearRect(0,0,W,H);if(draw(i)){shown=i;ui(i)}}};requestAnimationFrame(loop)}
}

/* ================= anatomy: interactive 3D viewer of the real data ================= */
{
const SG=JSON.parse(document.getElementById('signs').textContent);
const cv=document.getElementById('vw'),g=cv.getContext('2d');
const L=document.createElement('canvas'),lg=L.getContext('2d');
const rng=document.getElementById('vt'),out=document.getElementById('vto'),xyz=document.getElementById('vxyz'),num=document.getElementById('vnum'),pb=document.getElementById('vplay');
const lyT=document.getElementById('ly-tr'),lyB=document.getElementById('ly-bd'),lyG=document.getElementById('ly-gh');
let W=0,H=0,S=null,curK='asslema',fr=0,playing=!still,yaw=-.45,pitch=.16,vis=true,idle=0,hold=0,dirty=true;
/* the realistic person, one rendered image per real frame */
const pv=document.getElementById('pv'),pg=pv.getContext('2d');let PW=0,PH=0;const PI={};
const loadP=k=>{if(PI[k])return;PI[k]=[];for(let i=0;i<30;i++){const im=new Image();im.decoding='async';im.src=`media/anat/${k}/${String(i).padStart(2,'0')}.webp`;im.onload=()=>{dirty=true};PI[k].push(im)}};
let lastP='';
const drawP=fi=>{const arr=PI[curK];if(!arr)return;let im=arr[fi];if(!im||!im.naturalWidth){im=arr.find(x=>x.naturalWidth);if(!im)return}
  const key=curK+fi+PW+'x'+PH+(im.naturalWidth?1:0);if(key===lastP)return;lastP=key;
  pg.clearRect(0,0,PW,PH);const s=Math.min(PW/im.naturalWidth,PH/im.naturalHeight)*1.06,w=im.naturalWidth*s,h=im.naturalHeight*s;pg.drawImage(im,(PW-w)/2,PH-h,w,h)};
new ResizeObserver(()=>{[PW,PH]=fitCanvas(pv,pg);lastP='';dirty=true}).observe(pv);
const prep=k=>{const d=SG[k];
  const hands=d.h.map(h=>h.map(f=>f.map(p=>[p[0],-p[1],(p[2]-f[0][2])*.8])));
  const pose=d.p.map(f=>f.map(p=>[p[0],-p[1],.35])),face=d.f.map(f=>f.map(p=>[p[0],-p[1],.35]));
  const all=[];hands.forEach(h=>h.forEach(f=>all.push(...f)));face.forEach(f=>all.push(...f));pose.forEach(f=>all.push(...f.slice(1)));
  const lo=[0,1,2].map(i=>Math.min(...all.map(p=>p[i]))),hi=[0,1,2].map(i=>Math.max(...all.map(p=>p[i])));
  const c=lo.map((v,i)=>(v+hi[i])/2),r=Math.max(hi[0]-lo[0],hi[1]-lo[1])/2;
  return {raw:d,hands,pose,face,c,r,floor:lo[1]-.12}};
const at=(arr,t)=>{const a=Math.floor(t),b=Math.min(29,a+1),u=t-a;return arr[a].map((p,i)=>{const q=arr[b][i];return [p[0]+(q[0]-p[0])*u,p[1]+(q[1]-p[1])*u,p[2]+(q[2]-p[2])*u]})};
const P=p=>{const x=p[0]-S.c[0],y=p[1]-S.c[1],z=p[2]-S.c[2];
  const cy=Math.cos(yaw),sy=Math.sin(yaw),x1=x*cy+z*sy,z1=-x*sy+z*cy,cp=Math.cos(pitch),sp=Math.sin(pitch),y2=y*cp-z1*sp,z2=y*sp+z1*cp;
  const sc=Math.min(W,H)*.47/S.r,f=4.2/(4.2+z2);return [W/2+x1*sc*f,H*.5-y2*sc*f,f]};
const SAND=[238,221,205],OR=[255,122,51];
const mix=(a,b,t)=>a.map((v,i)=>Math.round(v+(b[i]-v)*t));
const jcol=j=>{const t=j===0?0:(((j-1)%4)+1)/4;return mix(SAND,OR,Math.pow(t,1.3))};
const line=(c,a,b,w,col)=>{c.strokeStyle=col;c.lineWidth=w;c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke()};
const dot=(c,p,r,col)=>{c.fillStyle=col;c.beginPath();c.arc(p[0],p[1],r,0,6.2832);c.fill()};
const skel=(c,Hs,al,w)=>{const Q=Hs.map(P);c.lineCap='round';
  for(const [a,b] of BN)line(c,Q[a],Q[b],w*(Q[a][2]+Q[b][2])/2,`rgba(238,221,205,${al})`);
  Q.forEach((q,j)=>{const k=jcol(j);dot(c,q,(TIPS.includes(j)?4.2:3)*q[2]*(w/2),`rgba(${k},${al})`)});return Q};
const glow=(p,r,a)=>{const gr=g.createRadialGradient(p[0],p[1],0,p[0],p[1],r);gr.addColorStop(0,`hsl(20 100% 60% / ${a})`);gr.addColorStop(1,'hsl(20 100% 60% / 0)');g.fillStyle=gr;g.fillRect(p[0]-r,p[1]-r,r*2,r*2)};
const render=()=>{if(!S||!W)return;g.clearRect(0,0,W,H);
  /* floor grid, for a sense of depth */
  g.lineWidth=1;for(let i=-4;i<=4;i++){const a=P([S.c[0]+i*S.r*.32,S.floor,S.c[2]-S.r*1.3]),b=P([S.c[0]+i*S.r*.32,S.floor,S.c[2]+S.r*1.3]);line(g,a,b,1,'rgba(238,221,205,.06)');
    const c=P([S.c[0]-S.r*1.3,S.floor,S.c[2]+i*S.r*.32]),d=P([S.c[0]+S.r*1.3,S.floor,S.c[2]+i*S.r*.32]);line(g,c,d,1,'rgba(238,221,205,.06)')}
  const t=fr;
  /* every frame at once, faded as one group */
  if(lyG.checked){lg.setTransform(g.getTransform());lg.clearRect(0,0,W,H);for(let k=0;k<30;k+=2)S.hands.forEach(h=>skel(lg,h[k],1,1.1));g.globalAlpha=.22;g.drawImage(L,0,0,W,H);g.globalAlpha=1}
  /* face + shoulders */
  if(lyB.checked){const F=at(S.face,t).map(P),Ps=at(S.pose,t).map(P);F.forEach(q=>dot(g,q,2.4*q[2],'rgba(255,154,85,.7)'));
    g.setLineDash([3,5]);line(g,Ps[1],Ps[2],1.2,'rgba(238,221,205,.35)');line(g,Ps[1],Ps[3],1.2,'rgba(238,221,205,.35)');line(g,Ps[2],Ps[4],1.2,'rgba(238,221,205,.35)');g.setLineDash([]);
    [1,2,3,4].forEach(i=>dot(g,Ps[i],3.2*Ps[i][2],'rgba(238,221,205,.5)'))}
  /* fingertip paths through time */
  if(lyT.checked){g.lineCap='round';S.hands.forEach(h=>{for(const j of [...TIPS,0]){let prev=null;for(let k=0;k<=t+1e-6;k+=.25){const q=P(at(h,Math.min(k,29))[j]);if(prev){const a=Math.pow(k/Math.max(t,1),1.6);line(g,prev,q,(j?2.2:1.4)*q[2],`hsl(20 100% ${55+a*12}% / ${(.08+a*.8).toFixed(3)})`)}prev=q}}})}
  /* the current pose */
  S.hands.forEach(h=>{const Q=skel(g,at(h,t),1,2.2);TIPS.forEach(j=>glow(Q[j],16*Q[j][2],.45))});
  /* readouts: the real numbers behind this frame */
  const fi=Math.round(t),raw=S.raw.h[0][fi];
  xyz.textContent=`x ${raw[0][0].toFixed(3)} · y ${raw[0][1].toFixed(3)} · z ${raw[0][2].toFixed(3)}`;
  num.innerHTML=raw.map((p,j)=>`<b>${String(j).padStart(2,'0')}</b> ${p.map(v=>(v<0?'−':'')+Math.abs(v).toFixed(3)).join(' ')}`).join('   ');
  const n=String(fi+1).padStart(2,'0');out.textContent=n+'/30';if(+rng.value!==fi+1)rng.value=fi+1;drawP(fi)};
const size=()=>{[W,H]=fitCanvas(cv,g);L.width=cv.width;L.height=cv.height;dirty=true};
const setSign=k=>{S=prep(k);curK=k;loadP(k);fr=playing?0:29;document.querySelectorAll('.seg button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.s===k)));dirty=true};
const setPlay=p=>{playing=p;pb.querySelector('path').setAttribute('d',p?'M6 4h3v12H6zM11 4h3v12h-3z':'M6 4l10 6-10 6z');pb.setAttribute('aria-label',p?(window.ichT?.('a_pause')||'Pause'):(window.ichT?.('a_play')||'Play'))};
document.querySelectorAll('.seg button').forEach(b=>b.addEventListener('click',()=>setSign(b.dataset.s)));
pb.addEventListener('click',()=>{if(!playing&&fr>=29)fr=0;setPlay(!playing)});
rng.addEventListener('input',()=>{setPlay(false);fr=+rng.value-1;dirty=true});
[lyT,lyB,lyG].forEach(c=>c.addEventListener('change',()=>dirty=true));
let drag=null;
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY,yaw,pitch];cv.setPointerCapture(e.pointerId);idle=performance.now()});
cv.addEventListener('pointermove',e=>{if(!drag)return;yaw=drag[2]+(e.clientX-drag[0])*.008;pitch=Math.max(-.6,Math.min(.9,drag[3]+(e.clientY-drag[1])*.006));idle=performance.now();dirty=true});
cv.addEventListener('pointerup',()=>drag=null);cv.addEventListener('pointercancel',()=>drag=null);
cv.addEventListener('keydown',e=>{const k={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.08],ArrowDown:[0,.08]}[e.key];if(!k)return;e.preventDefault();yaw+=k[0];pitch=Math.max(-.6,Math.min(.9,pitch+k[1]));idle=performance.now();dirty=true});
new ResizeObserver(size).observe(cv);
new IntersectionObserver(e=>{vis=e[0].isIntersecting}).observe(cv);
setSign('asslema');setPlay(playing);size();if(still){fr=29;dirty=true}
let last=0;const loop=t=>{requestAnimationFrame(loop);const dt=Math.min(50,t-last||16);last=t;if(!vis)return;
  if(playing){if(hold>0){hold-=dt;if(hold<=0)fr=0}else{fr+=dt/1000*15;if(fr>=29){fr=29;hold=1200}}dirty=true}
  if(!still&&!drag&&t-idle>2500){const goal=-.45+.55*Math.sin(t/4200);yaw+=(goal-yaw)*Math.min(1,dt*.0012);dirty=true}
  if(dirty){dirty=false;render()}};requestAnimationFrame(loop);
}
