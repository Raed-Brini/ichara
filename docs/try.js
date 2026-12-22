'use strict';
/* Ichara in the browser. Copyright (C) 2026 Raed Brini, GNU AGPL-3.0.
   Same steps as the Python programs: mirrored camera -> MediaPipe Holistic -> 333 numbers -> 30 frames -> GRU. */
const Ichara = (() => {
  const LIB = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0', 
    /* the same tracker file; Google's copy is used when the page is opened straight from disk, where browsers block local reads */
    TRACKER = location.protocol === 'file:' ? 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task' : 'holistic_landmarker.task',
    FACE = [1, 152, 70, 107, 336, 300, 61, 291], POSE = [0, 11, 12, 13, 14];
  const flat = (l, idx) => { const o = []; (idx || l.map((_, i) => i)).forEach(i => { const p = l[i]; p ? o.push(p.x, p.y, p.z) : o.push(0, 0, 0); }); return o; };
  const one = l => (l && l.length ? (Array.isArray(l[0]) ? l[0] : l) : null);

  /* feature_utils.FeatureExtractor, line for line */
  class Extractor {
    constructor() { this.L = Array(63).fill(0); this.R = Array(63).fill(0); this.P = Array(15).fill(0); this.prev = null; this.anchor = [0, 0, 0]; this.scale = .5; }
    push(res) {
      const pose = one(res.poseLandmarks), lh = one(res.leftHandLandmarks), rh = one(res.rightHandLandmarks), face = one(res.faceLandmarks), ok = pose && pose.length > 14;
      if (ok) this.P = flat(pose, POSE); if (lh) this.L = flat(lh); if (rh) this.R = flat(rh);
      const F = face ? flat(face, FACE) : Array(24).fill(0);
      if (ok) {
        const l = pose[11], r = pose[12], n = pose[0], v = p => p.visibility ?? 1;
        if (v(l) > .5 && v(r) > .5) { const d = Math.hypot(l.x - r.x, l.y - r.y, l.z - r.z); this.anchor = [(l.x + r.x) / 2, (l.y + r.y) / 2, (l.z + r.z) / 2]; this.scale = d > .01 ? d : 1; }
        else if (v(n) > .5) { this.anchor = [n.x, n.y, n.z]; this.scale = .5; }
      }
      const c = [...this.L, ...this.R, ...F, ...this.P].map((x, i) => (x - this.anchor[i % 3]) / this.scale);
      const vel = this.prev ? c.map((x, i) => x - this.prev[i]) : Array(165).fill(0); this.prev = c;
      return Float32Array.from([lh ? 1 : 0, rh ? 1 : 0, ok ? 1 : 0, ...c, ...vel]);
    }
  }

  /* the GRU: 2 layers of 128, then 64, then 3 */
  let W = null;
  async function model() {
    if (W) return W;
    if (!window.ICHARA_MODEL) await new Promise((ok, no) => { const s = document.createElement('script'); s.src = 'model.js'; s.onload = ok; s.onerror = () => no(new Error('model.js did not load')); document.head.append(s); });
    const raw = atob(window.ICHARA_MODEL), by = new Uint8Array(raw.length); for (let i = 0; i < raw.length; i++) by[i] = raw.charCodeAt(i);
    const u = new Uint16Array(by.buffer), f = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) { const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; f[i] = e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * (m / 1024); }
    let o = 0; const t = n => f.subarray(o, o += n);
    return W = { g: [[333, t(384 * 333), t(384 * 128), t(384), t(384)], [128, t(384 * 128), t(384 * 128), t(384), t(384)]], a: t(64 * 128), ab: t(64), b: t(3 * 64), bb: t(3) };
  }
  const mul = (w, x, n, rows) => { const o = new Float32Array(rows); for (let i = 0; i < rows; i++) { let s = 0; const k = i * n; for (let j = 0; j < n; j++) s += w[k + j] * x[j]; o[i] = s; } return o; };
  const sig = x => 1 / (1 + Math.exp(-x));
  function read(seq) {
    let xs = seq;
    for (const [n, wi, wh, bi, bh] of W.g) {
      let h = new Float32Array(128);
      xs = xs.map(x => { const a = mul(wi, x, n, 384), b = mul(wh, h, 128, 384), y = new Float32Array(128); for (let i = 0; i < 128; i++) { const r = sig(a[i] + bi[i] + b[i] + bh[i]), z = sig(a[i + 128] + bi[i + 128] + b[i + 128] + bh[i + 128]), q = Math.tanh(a[i + 256] + bi[i + 256] + r * (b[i + 256] + bh[i + 256])); y[i] = (1 - z) * q + z * h[i]; } h = y; return y; });
    }
    const p = mul(W.a, xs[29], 128, 64).map((v, i) => Math.max(0, v + W.ab[i])), l = mul(W.b, p, 64, 3).map((v, i) => v + W.bb[i]), m = Math.max(...l), e = [...l].map(v => Math.exp(v - m)), s = e[0] + e[1] + e[2];
    return e.map(v => v / s);                                       // [hamdoullah, asslema, cava]
  }

  let det = null;
  async function bytes(url, tell) {
    const r = await fetch(url); if (!r.ok) throw new Error('network ' + r.status);
    const total = +r.headers.get('content-length') || 13683609, rd = r.body.getReader(), parts = []; let n = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; tell(Math.min(99, Math.round(n / total * 100))); }
    const o = new Uint8Array(n); let p = 0; parts.forEach(x => { o.set(x, p); p += x.length; }); return o;
  }
  async function detector(tell = () => {}) {                        // on the processor, like the Python tools; some graphics drivers hang
    if (det) return det;
    const [{ FilesetResolver, HolisticLandmarker }, modelAssetBuffer] = await Promise.all([import(LIB + '/vision_bundle.mjs'), bytes(TRACKER, tell)]);
    const files = await FilesetResolver.forVisionTasks(LIB + '/wasm');
    return det = await HolisticLandmarker.createFromOptions(files, { baseOptions: { modelAssetBuffer, delegate: 'CPU' }, runningMode: 'IMAGE', minFaceDetectionConfidence: .5, minFacePresenceConfidence: .5, minHandLandmarksConfidence: .5 });
  }

  /* The browser build keeps searching where the hand last was and can stay lost. One blank picture makes it look again. */
  const blank = document.createElement('canvas'); blank.width = 640; blank.height = 480; let misses = 0;
  const reset = () => { blank.getContext('2d').fillRect(0, 0, 640, 480); det.detect(blank); misses = 0; };
  function track(img) {
    let r = det.detect(img); const hand = x => one(x.leftHandLandmarks) || one(x.rightHandLandmarks);
    if (hand(r)) misses = 0; else if (one(r.poseLandmarks) && ++misses % 4 === 2) { const n = misses; reset(); misses = n; r = det.detect(img); if (hand(r)) misses = 0; }
    return r;
  }

  /* what must be true before a reading means anything */
  function problem(seq) {
    if (seq.filter(f => f[2]).length < 25) return 'nobody';
    if (seq.filter(f => f[0] || f[1]).length < 8) return 'lost';
    let best = 0;
    [[3, 0], [66, 1]].forEach(([a, s]) => { const t = seq.filter(f => f[s]); if (t.length < 3) return; for (let j = 0; j < 21; j++) for (let k = 0; k < 2; k++) { const v = t.map(f => f[a + j * 3 + k]); best = Math.max(best, Math.max(...v) - Math.min(...v)); } });
    return best < .2 ? 'statue' : null;
  }
  return { Extractor, model, read, detector, track, reset, problem, one };
})();

/* ------------------------------------------------------------------ the page */
(() => {
  const KEYS = ['hamdoullah', 'asslema', 'cava'], AR = { hamdoullah: 'الحمد لله', asslema: 'عسلامة', cava: 'لاباس' };
  const PACE = 165;                                                 // ms per frame: the speed the recording tool runs at
  const mirror = $('#mirror'), guide = $('#guide'), gg = guide.getContext('2d'), status = $('#status'), rec = $('#recbtn'), off = $('#offbtn'), sayb = $('#saybtn'), cam = $('#cam'), count = $('#count'), verdict = $('#verdict');
  const video = document.createElement('video'); video.playsInline = true; video.muted = true;
  const feed = document.createElement('canvas'); feed.width = 640; feed.height = 480; const fg = feed.getContext('2d', { willReadFrequently: false });
  const over = document.createElement('canvas'); over.className = 'over'; mirror.after(over); const og = over.getContext('2d');
  let key = 'asslema', state = 'idle', stream = null, result = null, msg = '', why = '', pct = 0, gf = 14, GW = 0, GH = 0, OW = 0, OH = 0, run = 0, focus = 'recbtn';

  /* the visitor, engraved: a line screen whose lines swell with darkness */
  const gl = mirror.getContext('webgl', { antialias: false, preserveDrawingBuffer: true }); let U = null;
  if (gl) {
    const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; }, p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, 'attribute vec2 a;varying vec2 v;void main(){v=vec2(a.x*.5+.5,.5-a.y*.5);gl_Position=vec4(a,0.,1.);}'));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, `precision mediump float;varying vec2 v;uniform sampler2D t;uniform vec2 r;uniform float d;
      float L(vec2 p){return dot(texture2D(t,p).rgb,vec3(.3,.59,.11));}
      void main(){vec2 q=1.4/vec2(640.,480.);float g=(L(v)*2.+L(v+vec2(q.x,0.))+L(v-vec2(q.x,0.))+L(v+vec2(0.,q.y))+L(v-vec2(0.,q.y)))/6.;
      vec2 w=9./vec2(640.,480.);float b=(L(v+w)+L(v-w)+L(v+vec2(w.x,-w.y))+L(v+vec2(-w.x,w.y)))/4.;
      float tone=clamp((g-.07)/.68+(g-b)*1.5,0.,1.);tone=pow(tone,.8);
      vec2 px=v*r/d;float per=5.;float y=(px.y+g*8.+sin(px.x/60.)*2.6)/per;float tri=abs(fract(y)-.5)*2.;float aa=1.5/(per*d);
      float ink=smoothstep(-aa,aa,(1.-tone)*1.06-tri-.03);float y2=(px.x*.5+px.y*.86)/per;float tri2=abs(fract(y2)-.5)*2.;
      ink=max(ink,smoothstep(-aa,aa,(.3-tone)*2.-tri2));vec2 e=vec2(L(v+vec2(q.x,0.))-L(v-vec2(q.x,0.)),L(v+vec2(0.,q.y))-L(v-vec2(0.,q.y)));
      ink=max(ink,smoothstep(.13,.26,length(e)));gl_FragColor=vec4(mix(vec3(.98,.98,.953),vec3(.106,.122,.078),ink),1.);}`));
    gl.linkProgram(p); gl.useProgram(p);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); const a = gl.getAttribLocation(p, 'a'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]].forEach(([k, v]) => gl.texParameteri(gl.TEXTURE_2D, k, v));
    U = { r: gl.getUniformLocation(p, 'r'), d: gl.getUniformLocation(p, 'd') };
  }
  const m2 = gl ? null : mirror.getContext('2d');
  function sizes() {
    const d = Math.min(devicePixelRatio || 1, 2); mirror.width = Math.round(mirror.clientWidth * d) || 1; mirror.height = Math.round(mirror.clientHeight * d) || 1;
    [OW, OH] = fit(over, og); [GW, GH] = fit(guide, gg); drawGuide();
  }
  function grab() {                                                 // centre-crop to 4:3 and mirror, as cv2.flip(frame, 1) did
    const w = video.videoWidth, h = video.videoHeight; if (!w) return false;
    const cw = Math.min(w, h * 4 / 3), ch = cw * 3 / 4; fg.setTransform(-1, 0, 0, 1, 640, 0); fg.drawImage(video, (w - cw) / 2, (h - ch) / 2, cw, ch, 0, 0, 640, 480); fg.setTransform(1, 0, 0, 1, 0, 0); return true;
  }
  function drawMirror() {
    if (gl) { gl.viewport(0, 0, mirror.width, mirror.height); gl.uniform2f(U.r, mirror.width, mirror.height); gl.uniform1f(U.d, Math.min(devicePixelRatio || 1, 2)); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, feed); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    else { m2.filter = 'grayscale(1) contrast(1.4)'; m2.drawImage(feed, 0, 0, mirror.width, mirror.height); }
  }
  function drawPoints(res) {
    og.clearRect(0, 0, OW, OH); if (!res) return;
    og.strokeStyle = og.fillStyle = POM; og.lineWidth = 2.5;
    [res.leftHandLandmarks, res.rightHandLandmarks].map(Ichara.one).filter(Boolean).forEach(h => { const P = h.map(p => [p.x * OW, p.y * OH]); og.beginPath(); BONES.forEach(([a, b]) => { og.moveTo(...P[a]); og.lineTo(...P[b]); }); og.stroke(); P.forEach(p => { og.beginPath(); og.arc(p[0], p[1], 4, 0, 7); og.fill(); }); });
  }

  /* the figure to copy */
  const store = {};
  function plates(k) { if (store[k]) return; store[k] = Array.from({ length: 30 }, (_, i) => { const im = new Image(); im.onload = () => { if (k === key && i === gf) drawGuide(); }; im.src = `media/${k}/${String(i).padStart(2, '0')}.webp`; return im; }); }
  function drawGuide() {
    if (!GW || !store[key]) return; const im = store[key][Math.min(gf, 29)]; if (!im.naturalWidth) return;
    const J = JOINTS[key], s = Math.min(GW / J.w, GH / J.h) * .97; gg.clearRect(0, 0, GW, GH); gg.drawImage(im, (GW - J.w * s) / 2, GH - J.h * s, J.w * s, J.h * s);
  }
  let demo = 0; const showDemo = () => { clearInterval(demo); if (still) { gf = 20; drawGuide(); return; } gf = 0; demo = setInterval(() => { if (state === 'rec' || state === 'count') return; gf = (gf + 1) % 40; if (gf < 30) drawGuide(); }, PACE); };
  function choose(k) { key = k; $$('#tpick button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.s === k))); plates(k); gf = still ? 20 : 0; result = null; paint(); drawGuide(); }

  /* states: idle, load, ready, count, rec, think, done */
  function paint() {
    const live = !['idle', 'load'].includes(state);
    $('#cover').hidden = state !== 'idle'; rec.hidden = !live || state === 'count' || state === 'rec' || state === 'think'; off.hidden = rec.hidden; sayb.hidden = !(result && state === 'done');
    rec.textContent = ui(state === 'done' || msg in { lost: 1, nobody: 1, statue: 1 } ? 'again' : 'go'); off.textContent = ui('off'); sayb.textContent = ui('say');
    status.textContent = msg ? ui(msg) + (msg === 'failed' || msg === 'offline' ? ` (${why})` : '') : state === 'load' ? `${ui('load')} ${pct}%` : state === 'ready' ? ui('fits') : state === 'count' ? ui('get') : state === 'rec' ? ui('rec') : state === 'think' ? ui('think') : '';
    const show = !!result && state === 'done'; verdict.hidden = !show; guide.style.visibility = $('#tip').style.visibility = show ? 'hidden' : '';
    if (show) {
      const o = [...result.p.keys()].sort((a, b) => result.p[b] - result.p[a]); $('#vread').textContent = ui('read'); $('#won').textContent = AR[KEYS[o[0]]]; $('#vsheet').textContent = ui('sheet');
      const dl = $('#odds'); dl.textContent = ''; o.forEach(i => { const d = document.createElement('div'), t = document.createElement('dt'), n = document.createElement('dd'), v = Math.round(result.p[i] * 100); d.style.setProperty('--v', v); t.textContent = AR[KEYS[i]]; t.lang = 'ar'; n.textContent = v + '%'; d.append(t, n); dl.append(d); });
      const y = $('#yours').getContext('2d'), im = y.createImageData(333, 30); result.seq.forEach((f, r) => f.forEach((v, c) => { const q = c < 3 ? v : Math.max(-1, Math.min(1, v / (c < 168 ? 2.2 : .35))), k = (r * 333 + c) * 4; im.data.set(q >= 0 ? [27, 31, 20] : [122, 138, 40], k); im.data[k + 3] = 255 * Math.abs(q) ** .7; })); y.putImageData(im, 0, 0);
    }
    if (document.activeElement === document.body && !rec.hidden && focus) { rec.focus({ preventScroll: true }); focus = ''; }
  }
  const set = (s, m = '') => { state = s; msg = m; paint(); };
  const wait = ms => new Promise(r => setTimeout(r, ms));
  function look() { if (!grab()) return null; try { return Ichara.track(feed); } catch (e) { return null; } }
  function view(id) { if (id !== run) return; if (stream && !document.hidden && video.readyState > 1) { if (grab()) drawMirror(); } requestAnimationFrame(() => view(id)); }
  async function idleTrack(id) { while (id === run) { if ((state === 'ready' || state === 'done') && !document.hidden) drawPoints(look()); await wait(state === 'ready' ? 90 : 250); } }

  async function open() {
    focus = 'recbtn'; set('load');
    try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false }); video.srcObject = stream; await video.play(); }
    catch (e) { close(); set('idle', 'denied'); return; }
    const id = ++run; view(id);
    try { await Promise.all([Ichara.detector(n => { pct = n; if (state === 'load') status.textContent = `${ui('load')} ${n}%`; }), Ichara.model()]); } catch (e) { console.error(e); close(); why = String(e && e.message || e).slice(0, 160); set('idle', navigator.onLine === false || /import|fetch|network|load/i.test(why) ? 'offline' : 'failed'); return; }
    if (id !== run) return; look(); set('ready'); idleTrack(id);
  }
  function close() { run++; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; video.srcObject = null; result = null; count.textContent = ''; og.clearRect(0, 0, OW, OH); if (gl) { gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); } }
  function speak() { if (!result || !window.speechSynthesis) return; const k = KEYS[result.p.indexOf(Math.max(...result.p))], vs = speechSynthesis.getVoices(), ar = vs.find(v => v.lang.startsWith('ar')), u = new SpeechSynthesisUtterance(ar ? AR[k] : { asslema: 'asslema', cava: 'labesse', hamdoullah: 'el hamdoulilah' }[k]); if (ar) u.voice = ar; u.lang = ar ? ar.lang : 'fr-FR'; u.rate = .9; speechSynthesis.cancel(); speechSynthesis.speak(u); }
  async function record() {
    const id = run; result = null; focus = 'recbtn'; gf = 0; set('count'); drawGuide();
    for (const n of [3, 2, 1]) { count.textContent = n; for (let k = 0; k < 6; k++) { drawPoints(look()); await wait(110); if (id !== run) return; } }
    count.textContent = ''; try { Ichara.reset(); } catch (e) {} set('rec'); const ex = new Ichara.Extractor(), seq = [], fr = document.querySelector('.you'); let next = performance.now();
    for (let i = 0; i < 30; i++) { const r = look(); if (r) { seq.push(ex.push(r)); drawPoints(r); } gf = i; drawGuide(); fr.style.setProperty('--done', (i + 1) / 30); next += PACE; await wait(Math.max(4, next - performance.now())); if (id !== run) return; }
    fr.style.setProperty('--done', 0); set('think'); await wait(30);
    const bad = seq.length < 30 ? 'nobody' : Ichara.problem(seq); if (bad) { set('ready', bad); return; }
    result = { p: Ichara.read(seq), seq }; set('done'); speak();
  }
  cam.addEventListener('click', open); rec.addEventListener('click', record); sayb.addEventListener('click', speak); off.addEventListener('click', () => { close(); set('idle'); cam.focus(); });
  $$('#tpick button').forEach(b => b.addEventListener('click', () => { if (state !== 'count' && state !== 'rec') { choose(b.dataset.s); if (state === 'done') set('ready'); showDemo(); } }));
  addEventListener('pagehide', close);
  new ResizeObserver(sizes).observe(mirror); new ResizeObserver(sizes).observe(guide);
  new IntersectionObserver(e => { if (e[0].isIntersecting) { plates(key); if (!demo) showDemo(); } else { clearInterval(demo); demo = 0; } }, { rootMargin: '300px' }).observe($('#try'));
  onLang.push(paint); paint();
})();
