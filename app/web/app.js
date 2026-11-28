import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const LABELS = ['ignore', 'front', 'back', 'left', 'right', 'top', 'bottom'];
const LABEL_TEXT = { ignore: 'Ignore', front: 'Front', back: 'Back', left: 'Left', right: 'Right', top: 'Top', bottom: 'Bottom' };
// shown in the dropdown: says which way the object must face in that view
const LABEL_LONG = {
  ignore: 'Ignore', front: 'Front', back: 'Back',
  right: 'Right side  (faces →)', left: 'Left side  (faces ←)',
  top: 'Top  (front ↓)', bottom: 'Bottom  (front ↑)',
};

const state = {
  images: [],         // {id, name, w, h, el}
  views: [],          // {uid, imageId, x, y, w, h, label, rot, flip, sens, thumb}
  active: null,       // image id
  selected: null,     // view uid
  build: null,        // last build response
  uid: 1,
};

// ---------------------------------------------------------------- utilities
function toast(msg, err = false) {
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast show' + (err ? ' err' : '');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.className = 'toast'), err ? 6000 : 3000);
}
function status(msg, err = false) {
  $('status').textContent = msg || '';
  $('status').className = 'status' + (err ? ' err' : '');
}
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).error || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res;
}
function busy(on, text) {
  $('busy').hidden = !on;
  if (text) $('busyText').textContent = text;
  for (const id of ['blockoutBtn', 'rebuildBtn', 'exportBtn', 'importBtn']) $(id).disabled = on || (id !== 'blockoutBtn' && id !== 'importBtn' && !state.build);
}
function updateSteps() {
  const has = state.images.length > 0;
  const labeled = state.views.some((v) => v.label !== 'ignore');
  const built = !!state.build;
  const s = [has, labeled, built, false];
  const active = !has ? 0 : !labeled ? 1 : !built ? 2 : 3;
  ['step1', 'step2', 'step3', 'step4'].forEach((id, i) => {
    $(id).className = 'step' + (i === active ? ' active' : s[i] ? ' done' : '');
  });
  $('viewCount').textContent = state.views.length ? `(${state.views.filter(v => v.label !== 'ignore').length} labelled / ${state.views.length})` : '';
}

// ---------------------------------------------------------------- import
$('importBtn').onclick = () => $('fileInput').click();
$('fileInput').onchange = (e) => { importFiles([...e.target.files]); e.target.value = ''; };
const wrap = $('sheetWrap');
wrap.addEventListener('dragover', (e) => { e.preventDefault(); wrap.classList.add('drag'); });
wrap.addEventListener('dragleave', () => wrap.classList.remove('drag'));
wrap.addEventListener('drop', (e) => {
  e.preventDefault(); wrap.classList.remove('drag');
  importFiles([...e.dataTransfer.files].filter((f) => f.type.startsWith('image/') || /\.(bmp|tiff?|webp)$/i.test(f.name)));
});

async function importFiles(files) {
  if (!files.length) return;
  const fd = new FormData();
  files.forEach((f) => fd.append('files', f, f.name));
  status(`Importing ${files.length} image(s) and detecting views…`);
  try {
    const res = await fetch('/api/import', { method: 'POST', body: fd });
    if (!res.ok) throw new Error((await res.json()).error);
    const list = await res.json();
    for (const r of list) {
      if (r.error) { toast(`${r.name}: ${r.error}`, true); continue; }
      const el = new Image();
      el.src = `/api/image?id=${r.id}`;
      await el.decode().catch(() => {});
      state.images.push({ id: r.id, name: r.name, w: r.w, h: r.h, el });
      addDetected(r.id, r.views, list.length === 1 && r.views.length === 1);
      state.active = r.id;
    }
    status(`Imported. ${state.views.length} view(s) detected – now assign directions.`);
  } catch (e) {
    status('Import failed: ' + e.message, true);
  }
  renderTabs(); renderViews(); drawSheet(); updateSteps();
}

function addDetected(imageId, rects, guessFront) {
  for (const r of rects) {
    const v = { uid: state.uid++, imageId, x: r.x, y: r.y, w: r.w, h: r.h, label: 'ignore', rot: 0, flip: false, sens: 0.5 };
    state.views.push(v);
  }
  // a lone photo is almost certainly a front view
  const mine = state.views.filter((v) => v.imageId === imageId);
  if (guessFront && mine.length === 1 && state.images.length === 1) mine[0].label = 'front';
}

// ---------------------------------------------------------------- tabs
function renderTabs() {
  const tabs = $('imageTabs');
  tabs.innerHTML = '';
  for (const im of state.images) {
    const t = document.createElement('div');
    t.className = 'tab' + (im.id === state.active ? ' active' : '');
    t.title = im.name;
    t.innerHTML = `<span></span><span class="x" title="Remove image">✕</span>`;
    t.firstChild.textContent = `${im.name} (${state.views.filter((v) => v.imageId === im.id).length})`;
    t.onclick = (e) => {
      if (e.target.classList.contains('x')) { removeImage(im.id); return; }
      state.active = im.id; renderTabs(); drawSheet();
    };
    tabs.appendChild(t);
  }
  $('sheetEmpty').style.display = state.images.length ? 'none' : '';
}
function removeImage(id) {
  state.images = state.images.filter((i) => i.id !== id);
  state.views = state.views.filter((v) => v.imageId !== id);
  if (state.active === id) state.active = state.images[0]?.id || null;
  renderTabs(); renderViews(); drawSheet(); updateSteps();
}

$('redetectBtn').onclick = async () => {
  if (!state.active) return;
  try {
    const res = await api('/api/detect', { id: state.active, sensitivity: +$('detectSens').value });
    const rects = await res.json();
    // keep user-labelled views, replace the rest
    const keep = state.views.filter((v) => v.imageId !== state.active || v.label !== 'ignore');
    state.views = keep;
    const fresh = rects.filter((r) => !keep.some((k) => k.imageId === state.active && iou(k, r) > 0.5));
    addDetected(state.active, fresh, false);
    status(`${rects.length} view(s) detected.`);
  } catch (e) { status(e.message, true); }
  renderTabs(); renderViews(); drawSheet(); updateSteps();
};
function iou(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return i / (a.w * a.h + b.w * b.h - i);
}

// ---------------------------------------------------------------- sheet canvas
const canvas = $('sheetCanvas');
const ctx = canvas.getContext('2d');
let fit = { s: 1, ox: 0, oy: 0 };
let drag = null;

function activeImage() { return state.images.find((i) => i.id === state.active); }
function drawSheet() {
  const dpr = window.devicePixelRatio || 1;
  const W = wrap.clientWidth, H = wrap.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const im = activeImage();
  if (!im) return;
  const s = Math.min((W - 20) / im.w, (H - 20) / im.h);
  fit = { s, ox: (W - im.w * s) / 2, oy: (H - im.h * s) / 2 };
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(im.el, fit.ox, fit.oy, im.w * s, im.h * s);
  const views = state.views.filter((v) => v.imageId === im.id);
  for (const v of views) {
    const n = state.views.indexOf(v) + 1;
    const x = fit.ox + v.x * s, y = fit.oy + v.y * s, w = v.w * s, h = v.h * s;
    const sel = v.uid === state.selected;
    const lab = v.label !== 'ignore';
    ctx.lineWidth = sel ? 3 : 2;
    ctx.setLineDash(lab || sel ? [] : [5, 4]);
    ctx.strokeStyle = sel ? '#ffd84c' : lab ? '#36c48f' : 'rgba(160,170,190,.8)';
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    const tag = `${n}${lab ? ' · ' + LABEL_TEXT[v.label] : ''}`;
    ctx.font = '600 12px Segoe UI, system-ui, sans-serif';
    const tw = ctx.measureText(tag).width + 10;
    ctx.fillStyle = sel ? '#ffd84c' : lab ? '#36c48f' : 'rgba(60,66,80,.9)';
    ctx.fillRect(x, y, tw, 18);
    ctx.fillStyle = sel || lab ? '#111' : '#fff';
    ctx.fillText(tag, x + 5, y + 13);
  }
  if (drag && drag.mode === 'new') {
    ctx.strokeStyle = '#4c8dff'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
    const r = normRect(drag);
    ctx.strokeRect(fit.ox + r.x * s, fit.oy + r.y * s, r.w * s, r.h * s);
    ctx.setLineDash([]);
  }
}
function toImg(e) {
  const b = canvas.getBoundingClientRect();
  return { x: (e.clientX - b.left - fit.ox) / fit.s, y: (e.clientY - b.top - fit.oy) / fit.s };
}
function normRect(d) {
  const im = activeImage();
  const x0 = Math.max(0, Math.min(d.x0, d.x1)), y0 = Math.max(0, Math.min(d.y0, d.y1));
  const x1 = Math.min(im.w, Math.max(d.x0, d.x1)), y1 = Math.min(im.h, Math.max(d.y0, d.y1));
  return { x: Math.round(x0), y: Math.round(y0), w: Math.round(x1 - x0), h: Math.round(y1 - y0) };
}
canvas.addEventListener('mousedown', (e) => {
  const im = activeImage();
  if (!im) return;
  const p = toImg(e);
  // smallest box under the cursor wins
  const hits = state.views.filter((v) => v.imageId === im.id && p.x >= v.x && p.y >= v.y && p.x <= v.x + v.w && p.y <= v.y + v.h)
    .sort((a, b) => a.w * a.h - b.w * b.h);
  if (hits.length && !e.shiftKey) {
    selectView(hits[0].uid, true);
    drag = { mode: 'move', v: hits[0], sx: p.x, sy: p.y, ox: hits[0].x, oy: hits[0].y, moved: false };
  } else {
    drag = { mode: 'new', x0: p.x, y0: p.y, x1: p.x, y1: p.y };
  }
});
window.addEventListener('mousemove', (e) => {
  if (!drag) return;
  const p = toImg(e);
  const im = activeImage();
  if (drag.mode === 'new') { drag.x1 = p.x; drag.y1 = p.y; }
  else {
    const dx = p.x - drag.sx, dy = p.y - drag.sy;
    if (Math.abs(dx) + Math.abs(dy) > 3 / fit.s) drag.moved = true;
    if (drag.moved) {
      drag.v.x = Math.round(Math.max(0, Math.min(im.w - drag.v.w, drag.ox + dx)));
      drag.v.y = Math.round(Math.max(0, Math.min(im.h - drag.v.h, drag.oy + dy)));
    }
  }
  drawSheet();
});
window.addEventListener('mouseup', () => {
  if (!drag) return;
  if (drag.mode === 'new') {
    const r = normRect(drag);
    if (r.w > 8 && r.h > 8) {
      const v = { uid: state.uid++, imageId: state.active, ...r, label: 'ignore', rot: 0, flip: false, sens: 0.5 };
      state.views.push(v);
      selectView(v.uid, true);
      renderTabs();
      updateSteps();
    }
  } else if (drag.moved) {
    refreshThumb(drag.v);
    prepare(drag.v);
  }
  drag = null;
  drawSheet();
});
window.addEventListener('keydown', (e) => {
  if ((e.key === 'Delete' || e.key === 'Backspace') && state.selected && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) {
    deleteView(state.selected);
  }
});
new ResizeObserver(() => drawSheet()).observe(wrap);

function deleteView(uid) {
  state.views = state.views.filter((v) => v.uid !== uid);
  if (state.selected === uid) state.selected = null;
  renderTabs(); renderViews(); drawSheet(); updateSteps();
}
function selectView(uid, scroll) {
  state.selected = uid;
  const v = state.views.find((x) => x.uid === uid);
  if (v && v.imageId !== state.active) { state.active = v.imageId; renderTabs(); }
  document.querySelectorAll('.vcard').forEach((c) => c.classList.toggle('sel', +c.dataset.uid === uid));
  if (scroll) document.querySelector(`.vcard[data-uid="${uid}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  drawSheet();
}

// ---------------------------------------------------------------- view list
function renderViews() {
  const list = $('viewList');
  list.innerHTML = '';
  const showIgnored = $('showIgnored').checked;
  state.views.forEach((v, i) => {
    if (!showIgnored && v.label === 'ignore' && v.uid !== state.selected) return;
    const img = state.images.find((m) => m.id === v.imageId);
    const card = document.createElement('div');
    card.className = 'vcard' + (v.uid === state.selected ? ' sel' : '') + (v.label === 'ignore' ? ' ignored' : '');
    card.dataset.uid = v.uid;
    card.innerHTML = `
      <div class="thumb"><img alt=""></div>
      <div class="fields">
        <div class="top"><span class="num">${i + 1}</span>
          <span class="lbl"><select>${LABELS.map((l) => `<option value="${l}">${LABEL_LONG[l]}</option>`).join('')}</select></span>
          <button class="del ghost" title="Remove this view">✕</button></div>
        <div class="sub">
          <label>Rotate <select class="rot"><option value="0">0°</option><option value="90">90°</option><option value="180">180°</option><option value="270">270°</option></select></label>
          <label><input type="checkbox" class="flip"> Mirror</label>
        </div>
        <div class="sub"><label title="Silhouette sensitivity for this view">Mask <input type="range" class="sens" min="0" max="1" step="0.05"></label></div>
        <div class="src"></div>
      </div>`;
    const sel = card.querySelector('.lbl select');
    sel.value = v.label;
    sel.classList.toggle('labeled', v.label !== 'ignore');
    sel.onchange = () => {
      v.label = sel.value;
      sel.classList.toggle('labeled', v.label !== 'ignore');
      card.classList.toggle('ignored', v.label === 'ignore');
      if (v.label !== 'ignore') { refreshThumb(v); prepare(v); }
      drawSheet(); updateSteps();
    };
    card.querySelector('.rot').value = String(v.rot);
    card.querySelector('.rot').onchange = (e) => { v.rot = +e.target.value; refreshThumb(v); prepare(v); };
    card.querySelector('.flip').checked = v.flip;
    card.querySelector('.flip').onchange = (e) => { v.flip = e.target.checked; refreshThumb(v); prepare(v); };
    card.querySelector('.sens').value = v.sens;
    card.querySelector('.sens').onchange = (e) => { v.sens = +e.target.value; refreshThumb(v); };
    card.querySelector('.del').onclick = (e) => { e.stopPropagation(); deleteView(v.uid); };
    card.querySelector('.src').textContent = `${img ? img.name : ''} · ${v.w}×${v.h}px`;
    card.onclick = (e) => { if (!/SELECT|INPUT|BUTTON|OPTION/.test(e.target.tagName)) selectView(v.uid, false); };
    list.appendChild(card);
    v.thumbImg = card.querySelector('.thumb img');
    if (v.thumb) v.thumbImg.src = v.thumb; else refreshThumb(v);
  });
}
$('showIgnored').onchange = renderViews;

// start depth analysis in the background as soon as a view is labelled
function viewPayload(v) {
  return { imageId: v.imageId, x: v.x, y: v.y, w: v.w, h: v.h, label: v.label, rot: v.rot, flip: v.flip, sensitivity: v.sens };
}
function prepare(v) {
  if (v.label === 'ignore' || !$('optDepth').checked) return;
  fetch('/api/prepare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(viewPayload(v)) }).catch(() => {});
}

async function refreshThumb(v) {
  try {
    const res = await api('/api/silhouette', { imageId: v.imageId, x: v.x, y: v.y, w: v.w, h: v.h, rot: v.rot, flip: v.flip, sensitivity: v.sens });
    const url = URL.createObjectURL(await res.blob());
    if (v.thumb) URL.revokeObjectURL(v.thumb);
    v.thumb = url;
    const card = document.querySelector(`.vcard[data-uid="${v.uid}"] .thumb img`);
    if (card) card.src = url;
    const src = document.querySelector(`.vcard[data-uid="${v.uid}"] .src`);
    const img = state.images.find((m) => m.id === v.imageId);
    if (src) src.textContent = `${img ? img.name : ''} · ${v.w}×${v.h}px`;
  } catch (_) { /* image removed */ }
}

// ---------------------------------------------------------------- 3D viewer
const viewport = $('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
viewport.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xdde6ff, 0x30281f, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 1.9); key.position.set(2, 3, 4); scene.add(key);
const rim = new THREE.DirectionalLight(0x9fb8ff, 0.8); rim.position.set(-3, 1, -3); scene.add(rim);
const grid = new THREE.GridHelper(4, 40, 0x3c4352, 0x2a2f3a);
scene.add(grid);
let modelGroup = null;

function resizeViewer() {
  const w = viewport.clientWidth, h = viewport.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resizeViewer).observe(viewport);
resizeViewer();
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();

function resetCamera() {
  camera.position.set(0.95, 0.55, 1.9);
  controls.target.set(0, 0, 0);
  controls.update();
}
resetCamera();
$('resetCam').onclick = resetCamera;

async function showModel(build) {
  const buf = await (await api(`/api/mesh?id=${build.id}`)).arrayBuffer();
  const n = new Uint32Array(buf, 0, 1)[0];
  const pos = new Float32Array(buf, 4, n * 3);
  const nrm = new Float32Array(buf, 4 + n * 12, n * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  geo.computeBoundingBox();
  if (modelGroup) {
    scene.remove(modelGroup);
    modelGroup.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
  }
  modelGroup = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: 0xc3c8d2, roughness: 0.62, metalness: 0.0,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'model';
  const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo),
    new THREE.LineBasicMaterial({ color: 0x4c8dff, transparent: true, opacity: 0.45 }));
  wire.name = 'wire';
  modelGroup.add(mesh, wire);
  const bb = geo.boundingBox;
  modelGroup.position.y = -bb.min.y - 0.5;
  grid.position.y = -0.5;
  scene.add(modelGroup);
  applyToggles();
  $('modelEmpty').style.display = 'none';
  controls.target.set(0, (bb.max.y - bb.min.y) / 2 - 0.5, 0);
  controls.update();
}
function applyToggles() {
  if (!modelGroup) return;
  const mesh = modelGroup.getObjectByName('model');
  mesh.material.flatShading = $('tglFlat').checked;
  mesh.material.needsUpdate = true;
  modelGroup.getObjectByName('wire').visible = $('tglWire').checked;
}
$('tglFlat').onchange = applyToggles;
$('tglWire').onchange = applyToggles;

// ---------------------------------------------------------------- build / export
const STYLE_NAME = { hard: 'hard-surface', rounded: 'rounded', organic: 'organic' };
async function build(maxTriangles) {
  const views = state.views.filter((v) => v.label !== 'ignore').map(viewPayload);
  if (!views.length) { toast('Label at least one view (Front, Side, Top…) first.', true); return; }
  busy(true, maxTriangles ? `Building with ≤ ${maxTriangles.toLocaleString()} polygons…` : 'Building blockout…');
  status('');
  // show server-side progress (depth analysis, carving, simplification)
  const poll = setInterval(async () => {
    try {
      const p = await (await fetch('/api/progress')).json();
      if (p.stage) $('busyText').textContent = p.stage + (p.frac > 0 && p.frac < 1 ? ` (${Math.round(p.frac * 100)}%)` : '') + '…';
    } catch (_) {}
  }, 300);
  try {
    const res = await api('/api/build', {
      views, maxTriangles, style: $('optStyle').value, useDepth: $('optDepth').checked,
      detail: +$('optDetail').value, depthScale: +$('optThick').value, name: $('modelName').value,
    });
    const b = await res.json();
    state.build = b;
    await showModel(b);
    $('stats').textContent = `${b.triangles.toLocaleString()} triangles · ${b.vertices.toLocaleString()} vertices\n` +
      (maxTriangles ? `limit ${maxTriangles.toLocaleString()} of a ${b.sourceTris.toLocaleString()}-triangle\ndetail surface` : 'blockout') +
      `\n${STYLE_NAME[b.style] || b.style} · ${b.views} view(s) · ${(b.ms / 1000).toFixed(1)} s`;
    status(maxTriangles ? `Rebuilt: ${b.triangles.toLocaleString()} triangles (limit ${maxTriangles.toLocaleString()}). Raise the limit for finer detail and rounder curves.`
      : `Blockout built with ${b.triangles} triangles. Set a polygon limit and rebuild to model the detail.`);
    if (b.style && $('optStyle').value === 'auto') $('optStyle').options[0].textContent = `Auto (${STYLE_NAME[b.style] || b.style})`;
  } catch (e) {
    status('Build failed: ' + e.message, true);
    toast(e.message, true);
  } finally {
    clearInterval(poll);
    busy(false);
    updateSteps();
  }
}
$('blockoutBtn').onclick = () => build(0);
$('rebuildBtn').onclick = () => {
  const n = Math.round(+$('maxPolys').value);
  if (!(n >= 12)) { toast('Enter a polygon limit of at least 12.', true); return; }
  build(n);
};
$('maxPolys').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('rebuildBtn').click(); });

$('exportBtn').onclick = async () => {
  if (!state.build) return;
  const q = new URLSearchParams({ id: state.build.id, size: $('exportSize').value, name: $('modelName').value });
  try {
    const res = await api(`/api/export?${q}`);
    if ((res.headers.get('Content-Type') || '').includes('json')) {
      const r = await res.json();
      if (r.cancelled) return;
      status(`Saved ${r.path}`);
      toast('FBX exported');
    } else {
      const blob = await res.blob();
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = ($('modelName').value.trim() || 'Model').replace(/[^\w\- ]/g, '').replace(/ /g, '_') + '.fbx';
      document.body.appendChild(a); a.click(); a.remove();
      status('FBX downloaded.');
    }
  } catch (e) { status('Export failed: ' + e.message, true); }
};

// Quit button only matters when running in a normal browser
if (!(window.chrome && window.chrome.webview)) {
  $('quitBtn').hidden = false;
  $('quitBtn').onclick = async () => {
    await fetch('/api/quit').catch(() => {});
    document.body.innerHTML = '<div style="padding:40px;font-size:16px">3D Model Builder has closed. You can close this tab.</div>';
  };
}
updateSteps();
busy(false);
