'use strict';
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const INK = '#1B1F14', POM = '#A8324A', OLIVE = '#59661F';
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const fit = (c, g) => { const d = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight; c.width = Math.max(1, Math.round(w * d)); c.height = Math.max(1, Math.round(h * d)); g.setTransform(d, 0, 0, d, 0, 0); return [w, h]; };

/* ---------------- language ---------------- */
let lang = 'en';
const EN = {}, els = $$('[data-t]'), attrs = $$('[data-ta]');
els.forEach(e => EN[e.dataset.t] = e.textContent);
attrs.forEach(e => EN[e.dataset.ta] = e.getAttribute('aria-label'));
const t = k => (TR[lang] && TR[lang][k]) || EN[k], ui = k => UI[lang][k];
const onLang = [];
function setLang(l, save) {
  lang = UI[l] ? l : 'en';
  const h = document.documentElement; h.lang = lang; h.dir = lang === 'ar' ? 'rtl' : 'ltr';
  document.title = ui('title');
  els.forEach(e => e.textContent = t(e.dataset.t));
  attrs.forEach(e => e.setAttribute('aria-label', t(e.dataset.ta)));
  $$('.lang button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.l === lang)));
  onLang.forEach(f => f());
  if (save) try { localStorage.setItem('ichara-lang', lang); } catch (e) {}
}
$$('.lang button').forEach(b => b.addEventListener('click', () => setLang(b.dataset.l, true)));

/* ---------------- the turning control: play, 30 ticks, frame number ---------------- */
function turner(box, onFrame, { points } = {}) {
  let f = 0, timer = 0;
  const btn = document.createElement('button'), rng = document.createElement('input'), out = document.createElement('output');
  btn.type = 'button'; rng.type = 'range'; rng.min = 1; rng.max = 30; rng.step = 1;
  box.append(btn, rng, out);
  let chk = null, lab = null;
  if (points) { const l = document.createElement('label'); chk = document.createElement('input'); chk.type = 'checkbox'; chk.checked = true; lab = document.createElement('span'); l.append(chk, lab); box.append(l); chk.addEventListener('change', () => onFrame(f, chk.checked)); }
  const words = () => { btn.textContent = ui(timer ? 'pause' : 'play'); rng.setAttribute('aria-label', ui('scrub')); out.textContent = `${ui('frame')} ${f + 1} ${ui('of')} 30`; rng.setAttribute('aria-valuetext', out.textContent); if (lab) lab.textContent = ui('pts'); };
  const go = n => { f = Math.max(0, Math.min(29, n)); rng.value = f + 1; words(); onFrame(f, chk ? chk.checked : true); };
  const stop = () => { clearInterval(timer); timer = 0; words(); };
  const play = () => { if (f >= 29) go(0); timer = setInterval(() => { if (f >= 29) stop(); else go(f + 1); }, 75); words(); };
  btn.addEventListener('click', () => timer ? stop() : play());
  rng.addEventListener('input', () => { if (timer) stop(); go(+rng.value - 1); });
  onLang.push(words);
  return { go, play, stop, get f() { return f; }, get playing() { return !!timer; } };
}

/* ---------------- Raed's voice; recorded, because most computers have no Arabic voice ---------------- */
const voices = {};
const voice = k => voices[k] = voices[k] || Object.assign(new Audio(`media/voice/${k}.wav`), { preload: 'auto' });
const say = k => { Object.values(voices).forEach(v => v.pause()); const a = voice(k); a.currentTime = 0; a.play().catch(() => {}); };
$$('.hear').forEach(b => { b.addEventListener('pointerenter', () => voice(b.dataset.voice)); b.addEventListener('click', () => say(b.dataset.voice)); });

/* ---------------- engraved figures ---------------- */
$$('.flip').forEach((fig, n) => {
  const key = fig.dataset.sign, J = JOINTS[key], cv = $('.plate', fig), g = cv.getContext('2d'), imgs = Array(30).fill(null);
  let W = 0, H = 0, f = 0, pts = true;
  const load = i => { if (imgs[i]) return; const im = imgs[i] = new Image(); im.decoding = 'async'; im.onload = () => { if (i === f) draw(); }; let left = 3; const src = `media/${key}/${String(i).padStart(2, '0')}.webp`; im.onerror = () => { if (left--) setTimeout(() => { im.src = src; }, 400); }; im.src = src; };
  function draw() {
    if (!W) return;
    let im = imgs[f]; if (!im || !im.naturalWidth) { im = imgs.find(x => x && x.naturalWidth); if (!im) return; }
    const s = Math.min(W / J.w, H / J.h), w = J.w * s, h = J.h * s, x = (W - w) / 2, y = H - h;
    g.clearRect(0, 0, W, H); g.drawImage(im, x, y, w, h);
    if (!pts || im !== imgs[f]) return;
    const P = J.f[f].map(p => [x + p[0] * w, y + p[1] * h]), r = Math.max(2.4, w / 190);
    g.strokeStyle = POM; g.lineWidth = r * .55; g.beginPath(); BONES.forEach(([a, b]) => { g.moveTo(...P[a]); g.lineTo(...P[b]); }); g.stroke();
    g.fillStyle = POM; P.forEach(p => { g.beginPath(); g.arc(p[0], p[1], r, 0, 7); g.fill(); });
  }
  const T = turner($('.turn', fig), (i, p) => { f = i; pts = p; load(i); draw(); }, { points: true });
  new ResizeObserver(() => { [W, H] = fit(cv, g); draw(); }).observe(cv);
  const rest = { asslema: 25, cava: 15, hamdoullah: 14 }[key];
  T.go(rest);
  const all = () => { for (let i = 0; i < 30; i++) load(i); };
  /* the first entry turns once by itself, to show that the page can be turned */
  if (n === 0) { all(); if (!still) { T.go(0); let tries = 0; const wait = setInterval(() => { if (imgs.every(i => i.naturalWidth) || ++tries > 60) { clearInterval(wait); if (!T.playing && T.f === 0) T.play(); } }, 100); } }
  else new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { o.disconnect(); all(); } }, { rootMargin: '600px' }).observe(fig);
  let d = null;
  cv.addEventListener('pointerdown', e => { d = [e.clientX, T.f]; T.stop(); cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => { if (d) T.go(d[1] + Math.round((e.clientX - d[0]) / Math.max(8, W / 45))); });
  ['pointerup', 'pointercancel'].forEach(k => cv.addEventListener(k, () => d = null));
});

/* ---------------- blank pages ---------------- */
const picked = new Set(), extra = [];                      // indexes into WORDS, plus the visitor's own words
const LI = { en: 0, fr: 1, ar: 2 };
const word = i => WORDS[i][2], gloss = i => lang === 'ar' ? '' : WORDS[i][LI[lang]];      // Arabic is always the headword
const label = i => gloss(i) ? `${word(i)} (${gloss(i)})` : word(i);
const base = c => c.normalize('NFD').replace(/[\u0300-\u036f\u0653-\u0655]/g, '').replace(/[أإآ]/, 'ا').replace('œ', 'o').toLocaleUpperCase();
function pages() {
  const col = new Intl.Collator('ar', { sensitivity: 'base' }), ids = WORDS.map((_, i) => i).sort((a, b) => col.compare(word(a), word(b)));
  const box = $('#cols'); box.textContent = ''; let last = '', grp;
  ids.forEach(i => {
    const L = base(word(i)[0]);
    if (L !== last) { last = L; grp = document.createElement('div'); grp.className = 'grp'; const h = document.createElement('h3'); h.textContent = L; grp.append(h); box.append(grp); }
    const b = document.createElement('button'), w = document.createElement('b'), s = document.createElement('i');
    b.type = 'button'; b.className = 'wd'; b.dataset.i = i; w.textContent = word(i); w.lang = 'ar'; b.append(w); if (gloss(i)) { const g = document.createElement('small'); g.textContent = gloss(i); g.dir = 'ltr'; b.append(g); } b.append(s); grp.append(b);
  });
  marks();
}
function marks() {
  $$('.wd').forEach(b => { const on = picked.has(+b.dataset.i); b.setAttribute('aria-pressed', String(on)); b.lastChild.textContent = ui(on ? 'mine' : 'can'); b.setAttribute('aria-label', `${gloss(+b.dataset.i) || word(+b.dataset.i)}: ${ui('empty')}. ${ui('can')}`); });
  const list = [...[...picked].map(label), ...extra], n = list.length, tray = $('#tray');
  tray.hidden = !n || joinSeen; $('#traytxt').textContent = n ? (n === 1 ? ui('one') : ui('many').replace('{n}', n)) : ''; $('#traylist').textContent = list.join(lang === 'ar' ? '، ' : ', ');
  const m = $('#mine'); m.textContent = '';
  if (!n) m.textContent = ui('none');
  [...picked].forEach(i => chip(m, label(i), () => picked.delete(i))); extra.forEach((w, k) => chip(m, w, () => extra.splice(k, 1)));
}
function chip(m, w, rm) { const b = document.createElement('button'); b.type = 'button'; b.textContent = w; b.setAttribute('aria-label', `${ui('rm')} ${w}`); b.addEventListener('click', () => { rm(); marks(); ($('#mine button') || $('#f-name')).focus(); }); m.append(b); }
let joinSeen = false;
$('#cols').addEventListener('click', e => { const b = e.target.closest('.wd'); if (!b) return; const i = +b.dataset.i; picked.has(i) ? picked.delete(i) : picked.add(i); marks(); });
$('#own').addEventListener('submit', e => { e.preventDefault(); const i = $('#ownw'), w = i.value.trim(); if (!w) { i.focus(); return; } if (!extra.includes(w)) extra.push(w); i.value = ''; marks(); });
new IntersectionObserver(e => { joinSeen = e[0].isIntersecting; marks(); }).observe($('#join'));
onLang.push(pages);

/* ---------------- the numbers: 30 x 333 sheet and turning skeleton ---------------- */
{
  const mc = $('#mat'), mg = mc.getContext('2d'), sc = $('#skel'), sg = sc.getContext('2d'), off = document.createElement('canvas'), og = off.getContext('2d');
  off.width = 333; off.height = 30;
  let key = 'asslema', f = 25, MW = 0, MH = 0, W = 0, H = 0, yaw = -.22, pitch = .08, S;
  /* first panel: the engraved figure at the same moment */
  const fc = $('#seenfig'), fg = fc.getContext('2d'), shots = {}; let FW = 0, FH = 0, near = false;
  const shot = (k, i) => { const id = k + i; if (!shots[id]) { const im = shots[id] = new Image(), src = `media/${k}/${String(i).padStart(2, '0')}.webp`; let left = 6; im.onload = () => { if (k === key) figure(); }; im.onerror = () => { if (left--) setTimeout(() => { im.src = src; }, 700 * (6 - left)); }; im.src = src; } return shots[id]; };
  function figure() {
    if (!FW || !near) return; let im = shot(key, f); for (let d = 1; d < 30 && !im.naturalWidth; d++) im = [f - d, f + d].map(i => shots[key + i]).find(x => x && x.naturalWidth) || im; if (!im.naturalWidth) return;
    const J = JOINTS[key], s = Math.min(FW / J.w, FH / J.h); fg.clearRect(0, 0, FW, FH); fg.drawImage(im, (FW - J.w * s) / 2, FH - J.h * s, J.w * s, J.h * s);
  }
  const warm = () => { const k = key, im = shot(k, f), all = () => { for (let i = 0; i < 30; i++) shot(k, i); }; im.naturalWidth ? all() : im.addEventListener('load', all, { once: true }); };      // the one on screen first
  /* third panel: a few of the numbers, in words */
  const num = (v, d = 1) => { const n = Math.abs(v) < .5 / 10 ** d ? 0 : v; return n.toLocaleString(lang === 'fr' ? 'fr' : 'en', { minimumFractionDigits: d, maximumFractionDigits: d }); };
  function read() {
    if (!S) return; const h = SIGNS[key].h[0], on = S.on[0][f], x = Math.abs(h[f][9][0]), y = -h[f][9][1], face = SIGNS[key].f[f].map(p => -p[1]), top = Math.max(...face), chin = Math.min(...face);
    const v = f ? Math.hypot(h[f][9][0] - h[f - 1][9][0], h[f][9][1] - h[f - 1][9][1]) : 0, lv = y > top + .2 ? 0 : y > chin ? 1 : y > .12 ? 2 : y > -.35 ? 3 : 4;
    const rows = !S.on[0].slice(0, f + 1).includes(true) ? [[ui('yet'), ''], ['–', ''], ['–', ''], ['–', '']] : on ? [[ui('yes'), ''], [ui('hi')[lv], num(y)], [ui('si')[x > .45 ? 1 : 0], num(x)], [ui('mo')[v < .03 ? 0 : v < .1 ? 1 : 2], num(v, 2)]] : [[ui('no'), ''], [ui('same'), num(y)], [ui('same'), num(x)], [ui('unk'), '']];
    const dl = $('#read'); dl.classList.toggle('off', !on); dl.textContent = '';
    rows.forEach(([w, n], i) => { const d = document.createElement('div'), q = document.createElement('dt'), r = document.createElement('dd'), b = document.createElement('b'); q.textContent = ui('rd')[i]; r.textContent = w; b.textContent = n; b.dir = 'ltr'; d.append(q, r, b); dl.append(d); });
  }
  function pick(k) {
    key = k; const b = atob(MATRIX[k]), im = og.createImageData(333, 30);
    for (let i = 0; i < 9990; i++) { const v = (b.charCodeAt(i) - 128) / 127, a = Math.pow(Math.min(1, Math.abs(v)), .7); im.data.set(v >= 0 ? [27, 31, 20] : [122, 138, 40], i * 4); im.data[i * 4 + 3] = Math.round(a * 255); }
    og.putImageData(im, 0, 0);
    S = null; const flag = (i, s) => b.charCodeAt(i * 333 + s) > 200; const d = SIGNS[k], all = []; const conv = (p, z) => [p[0], -p[1], z];
    S = { h: d.h.map(h => h.map(fr => fr.map(p => conv(p, (p[2] - fr[0][2]) * .8)))), p: d.p.map(fr => fr.map(p => conv(p, .35))), f: d.f.map(fr => fr.map(p => conv(p, .35))) };
    S.on = d.h.map((_, s) => Array.from({ length: 30 }, (_, i) => flag(i, s))); S.h[0].forEach(x => all.push(...x)); S.f.forEach(x => all.push(...x)); S.p.forEach(x => all.push(...x.slice(1)));
    const lo = [0, 1].map(i => Math.min(...all.map(p => p[i]))), hi = [0, 1].map(i => Math.max(...all.map(p => p[i])));
    S.c = [0, (lo[1] + hi[1]) / 2, .17]; S.r = [Math.max(-lo[0], hi[0]), (hi[1] - lo[1]) / 2];      // the shoulders' middle is 0, so the body stands in the centre
    $$('.pick button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.s === k))); if (near) warm(); paint();
  }
  function paint() {
    figure(); read();
    if (MW) {
      mg.clearRect(0, 0, MW, MH); mg.imageSmoothingEnabled = false; mg.drawImage(off, 0, 0, MW, MH);
      const rh = MH / 30; mg.strokeStyle = POM; mg.lineWidth = 3; mg.strokeRect(1.5, Math.max(1.5, f * rh - 1), MW - 3, Math.min(rh + 2, MH - 3));
    }
    if (!W || !S) return;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), k = Math.min(W * .44 / S.r[0], H * .45 / S.r[1]);
    const P = p => { const x = p[0] - S.c[0], y = p[1] - S.c[1], z = p[2] - S.c[2], a = x * cy + z * sy, b = -x * sy + z * cy, c = y * cp - b * sp, q = 5 / (5 + y * sp + b * cp); return [W / 2 + a * k * q, H / 2 - c * k * q, q]; };
    const L = (a, b, w, c) => { sg.strokeStyle = c; sg.lineWidth = w; sg.beginPath(); sg.moveTo(a[0], a[1]); sg.lineTo(b[0], b[1]); sg.stroke(); }, D = (a, r, c) => { sg.fillStyle = c; sg.beginPath(); sg.arc(a[0], a[1], r * a[2], 0, 7); sg.fill(); };
    sg.clearRect(0, 0, W, H); sg.lineCap = 'round';
    const B = S.p[f].map(P); [[1, 2], [1, 3], [2, 4]].forEach(([a, b]) => L(B[a], B[b], 2, INK)); [1, 2, 3, 4].forEach(i => D(B[i], 5, INK));
    S.f[f].map(P).forEach(q => D(q, 3.6, INK));
    const Q = S.h[0][f].map(P), F = S.f[f].map(P); sg.globalAlpha = S.on[0][f] ? 1 : S.on[0].slice(0, f).includes(true) ? .28 : 0; BONES.forEach(([a, b]) => L(Q[a], Q[b], 2, POM)); Q.forEach(q => D(q, 3.8, POM));
    /* names beside the dots */
    const lb = ui('lb'), say = (s, x, y, al, c) => { sg.textAlign = al; sg.fillStyle = c; sg.fillText(s, x, y); }; sg.font = `500 ${W < 240 ? 13 : 15}px Alexandria, sans-serif`; sg.textBaseline = 'middle'; sg.direction = lang === 'ar' ? 'rtl' : 'ltr';
    const right = Q[9][0] > W / 2, hx = Q.map(q => q[0]), hy = Q.map(q => q[1]); say(lb[3], (Math.min(...hx) + Math.max(...hx)) / 2, Math.max(12, Math.min(...hy) - 16), 'center', POM); sg.globalAlpha = 1;
    const fx = F.map(q => q[0]), fy = F.map(q => q[1]), my = (Math.min(...fy) + Math.max(...fy)) / 2; right ? say(lb[0], Math.min(...fx) - 14, my, 'right', INK) : say(lb[0], Math.max(...fx) + 14, my, 'left', INK);
    say(lb[1], (B[1][0] + B[2][0]) / 2, (B[1][1] + B[2][1]) / 2 + 20, 'center', INK); if (W < 240) return; const e = B[3][1] > B[4][1] ? B[3] : B[4], out = e[0] > W / 2; say(lb[2], e[0] + (out ? -14 : 14), e[1], out ? 'right' : 'left', INK);
  }
  const T = turner($('#matturn'), i => { f = i; paint(); });
  new ResizeObserver(() => { [MW, MH] = fit(mc, mg); paint(); }).observe(mc);
  new ResizeObserver(() => { [W, H] = fit(sc, sg); paint(); }).observe(sc);
  new ResizeObserver(() => { [FW, FH] = fit(fc, fg); figure(); }).observe(fc);
  new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { o.disconnect(); near = true; figure(); warm(); } }, { rootMargin: '500px' }).observe(fc);
  onLang.push(() => paint()); document.fonts.load('500 15px Alexandria', 'hand اليد').then(() => paint(), () => {});
  T.go(25); pick('asslema');
  $$('.pick button').forEach(b => b.addEventListener('click', () => pick(b.dataset.s)));
  const row = e => { const r = mc.getBoundingClientRect(); T.stop(); T.go(Math.floor((e.clientY - r.top) / r.height * 30)); };
  mc.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') row(e); }); mc.addEventListener('pointerdown', row);
  let d = null;
  sc.addEventListener('pointerdown', e => { d = [e.clientX, e.clientY, yaw, pitch]; sc.setPointerCapture(e.pointerId); });
  sc.addEventListener('pointermove', e => { if (!d) return; yaw = d[2] + (e.clientX - d[0]) * .009; pitch = Math.max(-.7, Math.min(.9, d[3] + (e.clientY - d[1]) * .006)); paint(); });
  ['pointerup', 'pointercancel'].forEach(k => sc.addEventListener(k, () => d = null));
  sc.addEventListener('keydown', e => { const k = { ArrowLeft: [-.14, 0], ArrowRight: [.14, 0], ArrowUp: [0, -.09], ArrowDown: [0, .09] }[e.key]; if (!k) return; e.preventDefault(); yaw += k[0]; pitch = Math.max(-.7, Math.min(.9, pitch + k[1])); paint(); });
}

/* ---------------- contact ---------------- */
{
  const TO = 'commandantbrini@gmail.com', f = $('#f'), name = $('#f-name'), mail = $('#f-email'), sent = $('#sent');
  const bad = { name: false, email: false };
  const show = () => { [['name', name], ['email', mail]].forEach(([k, el]) => { $('#e-' + k).textContent = bad[k] ? ui('e_' + k) : ''; bad[k] ? el.setAttribute('aria-invalid', 'true') : el.removeAttribute('aria-invalid'); }); };
  const check = () => { bad.name = !name.value.trim(); bad.email = !/^\S+@\S+\.\S{2,}$/.test(mail.value.trim()); show(); };
  [name, mail].forEach(el => el.addEventListener('input', () => { if (bad.name || bad.email) check(); }));
  let body = '';
  const after = () => {
    if (!body) return; sent.textContent = '';
    const p = document.createElement('p'), a = document.createElement('a'), pre = document.createElement('pre'), b = document.createElement('button');
    a.href = 'mailto:' + TO; a.textContent = TO; p.append(ui('done') + ' ', a, '.'); pre.textContent = body; b.type = 'button'; b.className = 'btn line'; b.textContent = ui('copy');
    b.addEventListener('click', async () => { try { await navigator.clipboard.writeText(body); b.textContent = ui('copied'); } catch (e) { getSelection().selectAllChildren(pre); } });
    sent.append(p, pre, b);
  };
  f.addEventListener('submit', e => {
    e.preventDefault(); check(); if (bad.name) return name.focus(); if (bad.email) return mail.focus();
    const words = [...[...picked].map(label), ...extra].join(', '), msg = $('#f-msg').value.trim(), role = $('#f-role').selectedOptions[0].textContent;
    body = [`${ui('l_name')}: ${name.value.trim()}`, `${ui('l_email')}: ${mail.value.trim()}`, `${ui('l_role')}: ${role}`, words && `${ui('l_words')}: ${words}`, msg && '\n' + msg].filter(Boolean).join('\n');
    after(); const go = document.createElement('a'); go.id = 'mailgo'; go.hidden = true; go.href = `mailto:${TO}?subject=${encodeURIComponent(ui('subj'))}&body=${encodeURIComponent(body.replace(/\n/g, '\r\n'))}`; document.body.append(go); go.click(); go.remove();
  });
  onLang.push(() => { show(); after(); });
}

/* ---------------- where am I ---------------- */
{
  const links = $$('.head nav a'), secs = links.map(a => $(a.getAttribute('href'))); let now = -2;
  const mark = () => { const y = innerHeight * .35; let k = -1; secs.forEach((s, i) => { if (s.getBoundingClientRect().top < y) k = i; }); if ($('#join').getBoundingClientRect().top < y) k = -1; if (k === now) return; now = k; links.forEach((a, i) => i === k ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')); const nav = $('.head nav'); if (k >= 0 && nav.scrollWidth > nav.clientWidth) { const n = nav.getBoundingClientRect(), a = links[k].getBoundingClientRect(); nav.scrollBy({ left: a.left + a.width / 2 - n.left - n.width / 2, behavior: still ? 'auto' : 'smooth' }); } };
  addEventListener('scroll', mark, { passive: true }); mark();
}

let first = new URLSearchParams(location.search).get('lang'); if (!first) try { first = localStorage.getItem('ichara-lang'); } catch (e) {}
setLang(first || 'en');
