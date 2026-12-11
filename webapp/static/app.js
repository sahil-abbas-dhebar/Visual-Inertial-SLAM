/* VI-SLAM Studio front end (vanilla JS, no external libraries). */
const $ = (id) => document.getElementById(id);
const PAL = { vislam: '#257de0', vio_no_markers: '#f47230', filter: '#00b894', imu_only: '#ec4647', visual_only: '#6a4ce2' };
const LABEL = {
  vislam: 'VI-SLAM + ArUco (batch, proposed)', filter: 'Causal filter (IMU + ArUco)',
  vio_no_markers: 'Inertial(+VO) odometry, no ArUco after init', imu_only: 'IMU-only dead reckoning',
  visual_only: 'Visual-only (VO + ArUco, no IMU)', single_frame_relocalization: 'Single-frame relocalisation (no IMU)',
  vislam_open_loop: 'VI-SLAM, revisit factors removed (open loop)',
};
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
let DATASETS = [], R = null, CUR = null;

/* ---------------- tabs ---------------- */
document.querySelectorAll('#nav button').forEach((b) => b.onclick = () => {
  document.querySelectorAll('#nav button').forEach((x) => x.classList.toggle('active', x === b));
  document.querySelectorAll('section.tab').forEach((s) => s.classList.toggle('active', s.id === 'tab-' + b.dataset.tab));
  if (b.dataset.tab === 'replay') resizeCanvases();
  if (b.dataset.tab === 'bench') loadBench();
  if (b.dataset.tab === 'acquire') loadDatasets();
});

/* ---------------- datasets ---------------- */
async function loadDatasets(selectName) {
  DATASETS = await (await fetch('/api/datasets')).json();
  const sel = $('dsSelect');
  const prev = selectName || sel.value || (DATASETS.find((d) => d.processed) || DATASETS[0] || {}).name;
  sel.innerHTML = DATASETS.map((d) => `<option value="${d.name}">${d.name}${d.processed ? '' : ' (not processed)'}</option>`).join('');
  if (prev) sel.value = prev;
  $('rlDs').innerHTML = sel.innerHTML;
  const maps = await (await fetch('/api/maps')).json();
  $('rlMap').innerHTML = maps.map((m) => `<option>${m}</option>`).join('');
  $('lvMap').innerHTML = '<option value="">no map</option>' + maps.map((m) => `<option>${m}</option>`).join('');
  renderSensorTable();
  return sel.value;
}
function sensorRow(d) {
  const pill = (ok, t) => `<span class="pill ${ok ? 'ok' : 'bad'}">${t}</span>`;
  const imu = d.imu && d.imu.ok ? `${d.imu.rate_hz} Hz · ${d.imu.duration_s} s` : '—';
  const cam = d.camera && d.camera.ok ? `${d.camera.width}×${d.camera.height} @ ${d.camera.fps} · ${d.camera.duration_s} s` : '—';
  return `<tr><td><b>${d.name}</b><div class="small muted">${d.title || ''}</div></td>
    <td>${pill(d.camera && d.camera.ok, 'camera')} <span class="small">${cam}</span></td>
    <td>${pill(d.imu && d.imu.ok, 'IMU')} <span class="small">${imu}</span></td>
    <td>${pill(d.calibration && d.calibration.ok, 'calibration')}</td>
    <td>${d.processed ? '<span class="pill blue">processed</span>' : '<span class="pill">raw</span>'} ${d.has_map ? '<span class="pill ok">map</span>' : ''}</td></tr>`;
}
function renderSensorTable() {
  $('sensorTable').innerHTML = `<table><tr><th>dataset</th><th>camera</th><th>IMU</th><th>calibration</th><th>state</th></tr>${DATASETS.map(sensorRow).join('')}</table>`;
  const d = DATASETS.find((x) => x.name === $('dsSelect').value);
  if (d) {
    $('prDs').textContent = d.name;
    $('prSensor').innerHTML = `<table>${sensorRow(d)}</table>` + (d.sync ? `<p class="small muted">IMU duration − video duration = ${d.sync.imu_minus_video_duration_s} s</p>` : '');
  }
}
$('dsSelect').onchange = () => { renderSensorTable(); loadResults($('dsSelect').value); };

/* ---------------- results ---------------- */
async function loadResults(name) {
  CUR = name;
  const r = await fetch('/api/results/' + name);
  if (!r.ok) {
    R = null;
    $('rpTitle').textContent = name + ' — not processed yet';
    $('rpLead').textContent = 'Open the Process tab and run the pipeline for this dataset.';
    $('vid').removeAttribute('src'); draw(); return;
  }
  R = await r.json();
  prepare();
  $('rpTitle').textContent = R.title || name;
  $('vid').src = `/results/${name}/${R.video.annotated}`;
  $('rpLead').textContent = `${R.keyframes.t.length} keyframes · ${Object.keys(R.markers).length} markers mapped · ${R.observations.length} ArUco observations · path ${fmt(R.metrics.vislam.path_length_m)} m.`;
  fitView(); renderMarkerTable(); renderDiag(); draw(); drawTimeline();
}

/* derived arrays */
let P = {};
function prepare() {
  const kf = R.keyframes;
  P.t = kf.t; P.n = kf.t.length;
  P.p = R.trajectories.vislam;
  P.cum = [0];
  for (let k = 1; k < P.n; k++) P.cum.push(P.cum[k - 1] + Math.hypot(P.p[k][0] - P.p[k - 1][0], P.p[k][1] - P.p[k - 1][1], P.p[k][2] - P.p[k - 1][2]));
  P.visByK = {};
  R.observations.forEach((o) => { (P.visByK[o.k] = P.visByK[o.k] || []).push(o); });
  P.lastObsT = []; let last = null;
  for (let k = 0; k < P.n; k++) { if (P.visByK[k]) last = P.t[k]; P.lastObsT.push(last); }
  P.markers = Object.entries(R.markers).map(([id, m]) => {
    const T = m.T_W_M;
    return { id: +id, c: [T[0][3], T[1][3], T[2][3]], x: [T[0][0], T[1][0], T[2][0]], y: [T[0][1], T[1][1], T[2][1]], n: [T[0][2], T[1][2], T[2][2]], cov: m.cov_pos, obs: m.observations, anchor: m.anchor };
  });
}
function kAt(t) {
  if (!R) return 0;
  let lo = 0, hi = P.n - 1;
  if (t <= P.t[0]) return 0;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (P.t[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}

/* ---------------- map canvas ---------------- */
const cv = $('map'), ctx = cv.getContext('2d');
let VIEW = { cx: 0, cy: 0, s: 100, mode: 'top', az: -0.6, el: 0.55 };
function resizeCanvases() {
  for (const c of [cv, $('timeline')]) {
    const r = c.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1;
    c.width = Math.max(1, r.width * dpr); c.height = Math.max(1, r.height * dpr);
  }
  draw(); drawTimeline();
}
window.addEventListener('resize', resizeCanvases);
function fitView() {
  if (!R) return;
  const pts = P.p.concat(P.markers.map((m) => m.c));
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  pts.forEach((p) => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
  const W = cv.width, H = cv.height, pad = 0.9;
  VIEW.cx = (x0 + x1) / 2; VIEW.cy = (y0 + y1) / 2;
  VIEW.s = Math.min(W / (x1 - x0 + pad * 2), H / (y1 - y0 + pad * 2));
}
function W2S(p) {
  const W = cv.width, H = cv.height;
  if (VIEW.mode === 'top') return [W / 2 + (p[0] - VIEW.cx) * VIEW.s, H / 2 - (p[1] - VIEW.cy) * VIEW.s];
  const x = p[0] - VIEW.cx, y = p[1] - VIEW.cy, z = p[2];
  const ca = Math.cos(VIEW.az), sa = Math.sin(VIEW.az);
  const x1 = x * ca - y * sa, y1 = x * sa + y * ca;
  const sy = -(z * Math.cos(VIEW.el) + y1 * Math.sin(VIEW.el));
  return [W / 2 + x1 * VIEW.s, H / 2 + sy * VIEW.s];
}
let drag = null;
cv.addEventListener('mousedown', (e) => { drag = { x: e.clientX, y: e.clientY, v: { ...VIEW } }; cv.style.cursor = 'grabbing'; });
window.addEventListener('mouseup', () => { drag = null; cv.style.cursor = 'grab'; });
window.addEventListener('mousemove', (e) => {
  if (!drag) return;
  const dpr = window.devicePixelRatio || 1, dx = (e.clientX - drag.x) * dpr, dy = (e.clientY - drag.y) * dpr;
  if (VIEW.mode === 'top') { VIEW.cx = drag.v.cx - dx / VIEW.s; VIEW.cy = drag.v.cy + dy / VIEW.s; }
  else { VIEW.az = drag.v.az + dx * 0.005; VIEW.el = Math.max(0.05, Math.min(1.5, drag.v.el + dy * 0.005)); }
  draw();
});
cv.addEventListener('wheel', (e) => { e.preventDefault(); VIEW.s *= Math.exp(-e.deltaY * 0.0015); draw(); }, { passive: false });
document.querySelectorAll('#viewSeg button').forEach((b) => b.onclick = () => {
  document.querySelectorAll('#viewSeg button').forEach((x) => x.classList.toggle('on', x === b));
  VIEW.mode = b.dataset.v; $('mapHint').textContent = VIEW.mode === 'top' ? 'drag to pan · wheel to zoom' : 'drag to orbit · wheel to zoom';
  draw();
});
['cbEll', 'cbFull', 'cbBase', 'cbRays'].forEach((id) => $(id).onchange = draw);
document.querySelectorAll('#speedSeg button').forEach((b) => b.onclick = () => {
  document.querySelectorAll('#speedSeg button').forEach((x) => x.classList.toggle('on', x === b));
  $('vid').playbackRate = +b.dataset.s;
});

function line(pts, color, w, dash) {
  if (pts.length < 2) return;
  ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
  pts.forEach((p, i) => { const s = W2S(p); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); });
  ctx.stroke(); ctx.setLineDash([]);
}
function drawGrid() {
  const W = cv.width, H = cv.height, dpr = window.devicePixelRatio || 1;
  ctx.strokeStyle = '#eceef1'; ctx.lineWidth = 1;
  if (VIEW.mode === 'top') {
    const step = VIEW.s > 140 ? 0.5 : 1;
    const x0 = VIEW.cx - W / 2 / VIEW.s, x1 = VIEW.cx + W / 2 / VIEW.s, y0 = VIEW.cy - H / 2 / VIEW.s, y1 = VIEW.cy + H / 2 / VIEW.s;
    ctx.fillStyle = '#9aa1ab'; ctx.font = `${10 * dpr}px Inter, sans-serif`;
    for (let x = Math.ceil(x0 / step) * step; x < x1; x += step) { const s = W2S([x, 0]); ctx.beginPath(); ctx.moveTo(s[0], 0); ctx.lineTo(s[0], H); ctx.stroke(); ctx.fillText(x.toFixed(1), s[0] + 3, H - 6); }
    for (let y = Math.ceil(y0 / step) * step; y < y1; y += step) { const s = W2S([0, y]); ctx.beginPath(); ctx.moveTo(0, s[1]); ctx.lineTo(W, s[1]); ctx.stroke(); ctx.fillText(y.toFixed(1), 4, s[1] - 3); }
    // scale bar
    const s0 = W2S([VIEW.cx, VIEW.cy]);
    ctx.strokeStyle = '#191919'; ctx.lineWidth = 2 * dpr; ctx.beginPath(); ctx.moveTo(W - 20 * dpr - VIEW.s, 18 * dpr); ctx.lineTo(W - 20 * dpr, 18 * dpr); ctx.stroke();
    ctx.fillStyle = '#191919'; ctx.fillText('1 m', W - 20 * dpr - VIEW.s / 2 - 8 * dpr, 32 * dpr);
  } else {
    for (let g = -4; g <= 4; g += 0.5) {
      line([[VIEW.cx + g, VIEW.cy - 4, -1.4], [VIEW.cx + g, VIEW.cy + 4, -1.4]], '#eceef1', 1);
      line([[VIEW.cx - 4, VIEW.cy + g, -1.4], [VIEW.cx + 4, VIEW.cy + g, -1.4]], '#eceef1', 1);
    }
    const o = [VIEW.cx - 4, VIEW.cy - 4, -1.4];
    line([o, [o[0] + 0.6, o[1], o[2]]], '#ec4647', 2); line([o, [o[0], o[1] + 0.6, o[2]]], '#008a17', 2); line([o, [o[0], o[1], o[2] + 0.6]], '#257de0', 2);
  }
}
function drawMarkers(k) {
  const dpr = window.devicePixelRatio || 1;
  const vis = new Set((P.visByK[k] || []).map((o) => o.id));
  P.markers.forEach((m) => {
    const L = 0.16 * 1.6;
    const on = vis.has(m.id);
    if (VIEW.mode === 'top') {
      if ($('cbEll').checked && m.cov) {
        const a = m.cov[0][0], b = m.cov[0][1], d = m.cov[1][1];
        const tr = (a + d) / 2, det = Math.sqrt(Math.max(((a - d) / 2) ** 2 + b * b, 0));
        const l1 = tr + det, l2 = Math.max(tr - det, 1e-10), ang = Math.atan2(l1 - a, b || 1e-12);
        const c = W2S(m.c);
        ctx.beginPath(); ctx.strokeStyle = '#f47230'; ctx.lineWidth = 1.2 * dpr; ctx.setLineDash([4 * dpr, 3 * dpr]);
        ctx.ellipse(c[0], c[1], 2 * Math.sqrt(l1) * VIEW.s, 2 * Math.sqrt(l2) * VIEW.s, -ang, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
      }
      const a = [m.c[0] - m.x[0] * L, m.c[1] - m.x[1] * L, m.c[2]], b = [m.c[0] + m.x[0] * L, m.c[1] + m.x[1] * L, m.c[2]];
      line([a, b], on ? '#008a17' : '#191919', (on ? 6 : 4.5) * dpr);
      line([m.c, [m.c[0] + m.n[0] * 0.3, m.c[1] + m.n[1] * 0.3, m.c[2]]], '#191919', 1.2 * dpr);
    } else {
      const corners = [[-1, 1], [1, 1], [1, -1], [-1, -1], [-1, 1]].map(([u, v]) => [0, 1, 2].map((j) => m.c[j] + m.x[j] * u * L + m.y[j] * v * L));
      line(corners, on ? '#008a17' : '#191919', 2 * dpr);
      line([m.c, [m.c[0] + m.n[0] * 0.3, m.c[1] + m.n[1] * 0.3, m.c[2] + m.n[2] * 0.3]], '#191919', 1 * dpr);
    }
    const s = W2S([m.c[0] - m.n[0] * 0.25, m.c[1] - m.n[1] * 0.25, m.c[2] + (VIEW.mode === '3d' ? 0.25 : 0)]);
    ctx.font = `700 ${12 * dpr}px Inter, sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(255,255,255,.85)'; ctx.fillRect(s[0] - 14 * dpr, s[1] - 9 * dpr, 28 * dpr, 18 * dpr);
    ctx.fillStyle = on ? '#008a17' : '#191919'; ctx.fillText('M' + m.id, s[0], s[1]);
    ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
  });
}
function draw() {
  const W = cv.width, H = cv.height, dpr = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, W, H);
  if (!R) { ctx.fillStyle = '#8a919b'; ctx.font = `${14 * dpr}px Inter`; ctx.fillText('No processed results for this dataset.', 20 * dpr, 30 * dpr); return; }
  drawGrid();
  const k = kAt($('vid').currentTime || 0);
  if ($('cbBase').checked) {
    Object.entries(R.trajectories).forEach(([n, p]) => { if (n !== 'vislam') line(p.slice(0, k + 1), PAL[n] || '#999', 1.4 * dpr); });
  }
  if ($('cbFull').checked) line(P.p, '#c9d6e6', 1.5 * dpr);
  // travelled path, coloured by mode
  const st = R.keyframes.status;
  for (let i = 1; i <= k; i++) line([P.p[i - 1], P.p[i]], st[i] === 1 ? '#257de0' : '#f47230', 2.6 * dpr);
  drawMarkers(k);
  // sight lines
  const pc = P.p[k];
  if ($('cbRays').checked) (P.visByK[k] || []).forEach((o) => { const m = P.markers.find((x) => x.id === o.id); if (m) line([pc, m.c], 'rgba(0,138,23,.55)', 1.2 * dpr, [5 * dpr, 4 * dpr]); });
  // camera glyph
  const Rk = R.keyframes.R[k];
  const z = [Rk[2], Rk[5], Rk[8]], x = [Rk[0], Rk[3], Rk[6]], y = [Rk[1], Rk[4], Rk[7]];
  const f = 0.28, w = 0.13, h = 0.2;
  const C = (u, v) => [pc[0] + z[0] * f + x[0] * u + y[0] * v, pc[1] + z[1] * f + x[1] * u + y[1] * v, pc[2] + z[2] * f + x[2] * u + y[2] * v];
  const c1 = C(-w, -h), c2 = C(w, -h), c3 = C(w, h), c4 = C(-w, h);
  ctx.fillStyle = 'rgba(37,125,224,.18)';
  const sp = [pc, c1, c2, c3, c4].map(W2S);
  ctx.beginPath(); ctx.moveTo(sp[0][0], sp[0][1]); [1, 2, 3, 4, 1].forEach((i) => ctx.lineTo(sp[i][0], sp[i][1])); ctx.fill();
  [[pc, c1], [pc, c2], [pc, c3], [pc, c4], [c1, c2], [c2, c3], [c3, c4], [c4, c1]].forEach((s) => line(s, '#1a5fb0', 1.4 * dpr));
  const s0 = W2S(pc); ctx.beginPath(); ctx.fillStyle = '#1a5fb0'; ctx.arc(s0[0], s0[1], 4.5 * dpr, 0, 7); ctx.fill();
  // start
  const ss = W2S(P.p[R.keyframes.status.indexOf(1)]); ctx.fillStyle = '#191919'; ctx.fillRect(ss[0] - 4 * dpr, ss[1] - 4 * dpr, 8 * dpr, 8 * dpr);
  updateSide(k);
}
function updateSide(k) {
  const t = P.t[k], st = R.keyframes.status[k];
  const vis = P.visByK[k] || [];
  const gap = P.lastObsT[k] === null ? null : t - P.lastObsT[k];
  $('mode').className = 'mode ' + (st === 1 ? 'anch' : 'prop');
  $('mode').textContent = st === 1 ? '● MARKER-ANCHORED (ArUco factor active)' : (st === 2 ? '○ BEFORE FIRST MARKER' : '◐ VIO PROPAGATION — no marker visible');
  $('stT').textContent = fmt(t, 2) + ' s';
  $('stK').textContent = `${k} / ${P.n - 1}`;
  $('stP').textContent = P.p[k].map((v) => fmt(v, 2)).join(', ');
  $('stYaw').textContent = fmt(R.keyframes.yaw_deg[k], 1);
  $('stSig').textContent = fmt(R.keyframes.pos_sigma_m[k], 3);
  $('stVis').textContent = vis.length ? vis.map((o) => `M${o.id} (${fmt(o.dist, 2)} m)`).join(', ') : 'none';
  $('stGap').textContent = gap === null ? '–' : fmt(gap, 1) + ' s';
  $('stDist').textContent = fmt(P.cum[k], 2) + ' m';
  drawTimeline(k);
}
function renderMarkerTable() {
  $('markerTable').innerHTML = `<table><tr><th>ID</th><th class="num">x</th><th class="num">y</th><th class="num">z</th><th class="num">2σ</th></tr>` +
    P.markers.map((m) => `<tr title="${m.obs} keyframe observations"><td><b>M${m.id}</b>${m.anchor ? '★' : ''}</td><td class="num">${fmt(m.c[0])}</td><td class="num">${fmt(m.c[1])}</td><td class="num">${fmt(m.c[2])}</td><td class="num">${m.cov ? fmt(2 * Math.sqrt(m.cov[0][0] + m.cov[1][1]), 2) : '—'}</td></tr>`).join('') +
    '</table><div class="small muted" style="margin-top:6px">metres, world frame W (z up). ★ = anchor marker defining W. 2σ = horizontal position uncertainty.</div>';
  $('mapLegend').innerHTML = `<span><span class="swatch" style="background:#257de0"></span>marker-anchored</span><span><span class="swatch" style="background:#f47230"></span>VIO propagation (marker loss)</span><span><span class="swatch" style="background:#008a17"></span>currently observed marker</span><span><span class="swatch" style="background:#f47230;height:1px;border-top:1px dashed #f47230"></span>2σ marker uncertainty</span>` +
    ($('cbBase').checked ? Object.keys(R.trajectories).filter((n) => n !== 'vislam').map((n) => `<span><span class="swatch" style="background:${PAL[n]}"></span>${LABEL[n]}</span>`).join('') : '');
}
$('cbBase').addEventListener('change', () => R && renderMarkerTable());

/* ---------------- timeline ---------------- */
const tl = $('timeline'), tctx = tl.getContext('2d');
function drawTimeline(k) {
  const W = tl.width, H = tl.height, dpr = window.devicePixelRatio || 1;
  tctx.clearRect(0, 0, W, H);
  if (!R) return;
  if (k === undefined) k = kAt($('vid').currentTime || 0);
  const T = P.t[P.n - 1], left = 46 * dpr, right = 10 * dpr, top = 8 * dpr, bottom = 22 * dpr;
  const X = (t) => left + (t / T) * (W - left - right);
  const ids = P.markers.map((m) => m.id).sort((a, b) => a - b);
  const rowH = (H - top - bottom) / ids.length;
  const st = R.keyframes.status;
  tctx.fillStyle = 'rgba(244,114,48,.12)';
  for (let i = 0; i < P.n - 1; i++) if (st[i] !== 1) tctx.fillRect(X(P.t[i]), top, X(P.t[i + 1]) - X(P.t[i]) + 0.5, H - top - bottom);
  tctx.font = `${10 * dpr}px Inter, sans-serif`;
  ids.forEach((id, r) => {
    tctx.fillStyle = '#5f6670'; tctx.fillText('M' + id, 6 * dpr, top + rowH * (r + 0.7));
    tctx.fillStyle = '#257de0';
    R.observations.forEach((o) => { if (o.id === id) tctx.fillRect(X(P.t[o.k]) - 1 * dpr, top + rowH * r + rowH * 0.2, 2 * dpr, rowH * 0.6); });
  });
  tctx.fillStyle = '#8a919b';
  for (let s = 0; s <= T; s += 5) { tctx.fillText(s + ' s', X(s) - 6 * dpr, H - 6 * dpr); }
  tctx.strokeStyle = '#191919'; tctx.lineWidth = 2 * dpr;
  tctx.beginPath(); tctx.moveTo(X(P.t[k]), 2 * dpr); tctx.lineTo(X(P.t[k]), H - bottom + 4 * dpr); tctx.stroke();
}
tl.addEventListener('click', (e) => {
  if (!R) return;
  const r = tl.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const left = 46, right = 10, T = P.t[P.n - 1];
  const t = ((e.clientX - r.left) - left) / (r.width - left - right) * T;
  $('vid').currentTime = Math.max(0, Math.min(T, t)); draw();
});
function loop() { if (R && !$('vid').paused) draw(); requestAnimationFrame(loop); }
$('vid').addEventListener('seeked', draw); $('vid').addEventListener('timeupdate', () => { if ($('vid').paused) draw(); });
requestAnimationFrame(loop);

/* ---------------- diagnostics ---------------- */
function kpi(v, l, s) { return `<div class="card kpi"><span class="v">${v}</span><span class="l">${l}</span>${s ? `<span class="s">${s}</span>` : ''}</div>`; }
function renderDiag() {
  const m = R.metrics, s = R.solver, c = R.calibration, f = R.frontend;
  const st = m.vislam.structure || {};
  $('dgLead').textContent = `Dataset ${R.dataset}: ${f.aruco.frames} video frames, ${f.aruco.observations} ArUco detections, IMU ${fmt(c.imu_rate_hz, 0)} Hz. Total processing ${fmt(R.runtime_total_s, 1)} s.`;
  $('dgKpis').innerHTML = [
    kpi(Object.keys(R.markers).length, 'markers in map', `anchor M${Object.entries(R.markers).find(([, v]) => v.anchor)?.[0] ?? '?'}`),
    kpi(fmt(m.vislam.path_length_m, 2) + ' m', 'trajectory length', `${R.keyframes.t.length} keyframes @ ${fmt(f.vo.keyframe_rate_hz, 0)} Hz`),
    kpi(fmt(m.vislam.reprojection ? m.vislam.reprojection.rmse_px : null, 2) + ' px', 'map reprojection RMSE', `PnP alone: ${fmt(f.aruco.median_reproj_px, 2)} px median`),
    kpi(fmt(st.mean_orthogonality_dev_deg, 1) + '°', 'wall orthogonality deviation', 'consistency check, not imposed'),
    kpi(fmt(c.time_offset_s * 1000, 0) + ' ms', 'camera–IMU time offset', 'joint-cost estimate'),
    kpi(fmt(s.runtime_s, 2) + ' s', 'batch optimisation', `${s.iterations} LM iterations · ${s.n_params} parameters`),
    kpi(fmt(f.aruco.processing_fps, 0) + ' fps', 'ArUco + PnP throughput', `${fmt(f.aruco.processing_s, 1)} s for the video`),
    kpi(R.visibility.gaps.length, 'marker-loss segments', `longest ${fmt(Math.max(...R.visibility.gaps.map((g) => g.duration_s)), 1)} s`),
  ].join('');
  const names = Object.keys(m);
  let best = names.reduce((a, b) => m[a].vs_marker_reference.pos_rmse_m < m[b].vs_marker_reference.pos_rmse_m ? a : b);
  $('dgBase').innerHTML = `<table><tr><th>method</th><th class="num">pos RMSE (m)</th><th class="num">final error (m)</th><th class="num">heading RMSE (°)</th><th class="num">orthogonality (°)</th></tr>` +
    names.map((n) => `<tr class="${n === best ? 'best' : ''}"><td><span class="swatch" style="background:${PAL[n]}"></span>${LABEL[n] || n}</td><td class="num">${fmt(m[n].vs_marker_reference.pos_rmse_m, 3)}</td><td class="num">${fmt(m[n].vs_marker_reference.pos_final_m, 3)}</td><td class="num">${fmt(m[n].vs_marker_reference.rot_rmse_deg, 1)}</td><td class="num">${m[n].structure ? fmt(m[n].structure.mean_orthogonality_dev_deg, 1) : '–'}</td></tr>`).join('') + '</table>';
  if (R.outage) {
    const S = R.outage.summary;
    $('dgOut').innerHTML = `<table><tr><th>outage</th><th class="num">n</th><th class="num">IMU propagation</th><th class="num">gyro + const. vel.</th><th class="num">hold pose</th><th class="num">batch smoothing</th></tr>` +
      Object.entries(S).map(([d, v]) => `<tr><td>${d} s</td><td class="num">${v.n}</td><td class="num">${fmt(100 * v.imu_pos_rmse_m, 1)} cm</td><td class="num">${fmt(100 * v.cv_pos_rmse_m, 1)} cm</td><td class="num">${fmt(100 * v.static_pos_rmse_m, 1)} cm</td><td class="num"><b>${fmt(100 * v.smooth_mid_pos_rmse_m, 1)} cm</b></td></tr>`).join('') +
      '</table><p class="small muted">Marker factors are removed inside a visibility interval; the prediction is compared with the pose implied by the (withheld) ArUco detection. Causal methods are scored at the end of the outage, batch smoothing in the middle.</p>';
  } else $('dgOut').innerHTML = '<p class="muted">Not run for this dataset.</p>';
  const ri = s.residual_rms_init, rf = s.residual_rms_final;
  $('dgRes').innerHTML = `<table><tr><th>factor</th><th class="num">initial (filter)</th><th class="num">optimised</th></tr>` +
    Object.keys(rf).map((k) => `<tr><td>${k}</td><td class="num">${fmt(ri[k], 3)}</td><td class="num">${fmt(rf[k], 3)}</td></tr>`).join('') +
    `</table><p class="small muted">Values are whitened (divided by the assumed σ), so ≈1 means the residuals match the noise model. Converged: ${s.success} (${s.message}).</p>`;
  const bg = s.gyro_bias_rad_s.map((v) => fmt(v, 4)).join(', '), ba = s.acc_bias_m_s2.map((v) => fmt(v, 3)).join(', ');
  $('dgCal').innerHTML = `<table>
    <tr><td>Intrinsics</td><td>${c.intrinsics.calibration_resolution.join('×')} checkerboard (${c.intrinsics.views} views, RMS ${fmt(c.intrinsics.rms_reprojection_px, 2)} px) scaled to ${c.intrinsics.video_resolution.join('×')}</td></tr>
    <tr><td>Time offset</td><td>${fmt(c.time_offset_s * 1000, 0)} ms (joint cost). VO–gyro correlation estimate ${fmt(c.time_offset_estimated_s * 1000, 0)} ms (r = ${fmt(c.time_offset_corr, 2)})</td></tr>
    <tr><td>R<sub>BC</sub></td><td>${c.R_B_C_source}; data hand-eye fit differs by ${fmt(c.R_B_C_estimate_info.deviation_from_nominal_deg, 1)}° (${c.R_B_C_estimate_info.edges_used} VO edges)</td></tr>
    <tr><td>Gyro bias (rad/s)</td><td>${bg}</td></tr><tr><td>Lin.-acc bias (m/s²)</td><td>${ba}</td></tr>
    <tr><td>IMU</td><td>${fmt(c.imu_rate_hz, 0)} Hz (${c.imu_source})</td></tr></table>`;
  const cap = { 'floorplan.png': 'Map + trajectory', 'baselines.png': 'Baselines', 'outage.png': 'Marker-outage experiment', 'map3d.png': '3D view', 'timeline.png': 'Landmark timeline', 'time_offset.png': 'VO–gyro correlation', 'time_offset_cost.png': 'Joint-cost time offset', 'reference_error.png': 'Reference error' };
  $('dgFigs').innerHTML = R.plots.map((p) => `<div><div class="small muted">${cap[p] || p}</div><img class="fig" src="/results/${CUR}/plots/${p}?v=${Date.now()}"></div>`).join('');
}

/* ---------------- processing jobs ---------------- */
async function runJob(body, logEl, stateEl, onDone) {
  const r = await (await fetch('/api/process', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
  stateEl.className = 'pill warn'; stateEl.textContent = 'running';
  const poll = async () => {
    const j = await (await fetch('/api/jobs/' + r.job)).json();
    logEl.textContent = j.log.join('\n'); logEl.scrollTop = 1e9;
    if (j.status === 'running') { stateEl.textContent = `running ${j.elapsed_s} s`; setTimeout(poll, 1000); }
    else { stateEl.className = 'pill ' + (j.status === 'done' ? 'ok' : 'bad'); stateEl.textContent = j.status; onDone && onDone(j); }
  };
  poll();
}
$('prRun').onclick = () => runJob({ dataset: $('dsSelect').value, outage: $('prOut').checked, sigma_bg: parseFloat($('prBg').value) || null }, $('prLog'), $('prState'),
  async (j) => { if (j.status === 'done') { await loadDatasets(j.dataset); loadResults(j.dataset); } });
$('rlRun').onclick = () => runJob({ dataset: $('rlDs').value, relocalize_map: $('rlMap').value, outage: false }, $('rlLog'), $('rlState'), async (j) => {
  if (j.status !== 'done') return;
  const r = await (await fetch('/api/results/' + j.result)).json();
  const x = r.relocalization || {};
  $('rlRes').innerHTML = `<div class="grid g4">${kpi(fmt(100 * x.fraction_localized, 0) + ' %', 'keyframes with a marker fix')}${kpi(fmt(x.time_to_first_relocalization_s, 2) + ' s', 'time to first relocalisation')}${kpi((x.known_ids_seen || []).map((i) => 'M' + i).join(' ') || '–', 'known markers seen')}${kpi((x.unknown_ids_seen || []).map((i) => 'M' + i).join(' ') || 'none', 'markers not in map')}</div>
    <p class="small"><a href="#" onclick="document.querySelector('[data-tab=replay]').click(); loadDatasets('${j.dataset}'); loadResults('${j.result}'); return false;">Open the relocalised trajectory in the replay view →</a></p>
    <img class="fig" src="/results/${j.result}/plots/floorplan.png?v=${Date.now()}" style="max-width:700px">`;
});

/* ---------------- acquisition ---------------- */
$('upBtn').onclick = async () => {
  const fd = new FormData();
  [...$('upFiles').files].forEach((f) => fd.append('files', f));
  fd.append('name', $('upName').value);
  $('upMsg').textContent = 'Uploading…';
  const j = await (await fetch('/api/upload', { method: 'POST', body: fd })).json();
  $('upMsg').innerHTML = `Created dataset <b>${j.dataset}</b> with ${j.saved.length} file(s). Select it and run <i>Process</i>.`;
  loadDatasets(j.dataset);
};
let lvTimer = null;
$('lvStart').onclick = async () => {
  await fetch('/api/live/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera: 0, map: $('lvMap').value || null }) });
  $('lvImg').style.display = 'block'; $('lvImg').src = '/api/live/stream?' + Date.now();
  clearInterval(lvTimer);
  lvTimer = setInterval(async () => {
    const s = await (await fetch('/api/live/state')).json();
    if (s.error) { $('lvState').innerHTML = `<span class="pill bad">${s.error}</span>`; return; }
    $('lvState').innerHTML = `${s.running ? '<span class="pill ok">running</span>' : '<span class="pill">stopped</span>'} ${fmt(s.fps, 1)} fps · ` +
      ((s.markers || []).map((m) => `M${m.id} ${fmt(m.dist_m, 2)} m`).join(', ') || 'no marker') +
      (s.pose_in_map ? ` · camera in map (${s.pose_in_map.xyz.map((v) => fmt(v, 2)).join(', ')}) via ${s.pose_in_map.ids.map((i) => 'M' + i).join('+')}` : '') + (s.recording ? ' · <b style="color:#ec4647">● REC</b>' : '');
  }, 500);
};
$('lvStop').onclick = async () => { await fetch('/api/live/stop', { method: 'POST' }); clearInterval(lvTimer); $('lvState').textContent = 'Camera stopped.'; };
let lvRec = false;
$('lvRec').onclick = async () => {
  lvRec = !lvRec;
  const j = await (await fetch('/api/live/record', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ on: lvRec }) })).json();
  $('lvRec').textContent = lvRec ? '■ Stop recording' : '● Record';
  if (!lvRec && j.dataset) { $('upMsg').innerHTML = `Webcam recording saved as dataset <b>${j.dataset}</b>.`; loadDatasets(); }
};
fetch('/api/info').then((r) => r.json()).then((i) => { $('capUrl').textContent = `https://${i.lan_ip}:${i.port || 5000}/capture`; });

/* ---------------- benchmark ---------------- */
let BENCH = null;
async function loadBench() {
  if (BENCH) return;
  BENCH = await (await fetch('/api/benchmark')).json();
  const sim = BENCH.simulation || {};
  const ms = (o, k, d = 3) => o && o[k] ? `${fmt(o[k].mean, d)} <span class="muted small">± ${fmt(o[k].std, d)}</span>` : '–';
  const titles = { E1_simple: 'E1 · Simple path (L-shaped)', E2_marker_loss: 'E2 · Marker-loss path', E3_closed_loop: 'E3 · Closed loop with revisit', E4_repeat_run: 'E4 · Repeat run: relocalisation in the saved E3 map', E5_difficult: 'E5 · Difficult: 2 px noise, 50 % drop-out, 4 sparse markers, 1.6× speed' };
  let html = '';
  ['E1_simple', 'E2_marker_loss', 'E3_closed_loop', 'E4_repeat_run', 'E5_difficult'].forEach((e) => {
    const x = sim[e]; if (!x) return;
    const rows = Object.entries(x.methods).concat(Object.entries(x.open_loop_ablation || {}));
    const extra = [];
    if (x.detection_rate) extra.push(`marker detection rate ${fmt(100 * x.detection_rate.mean, 0)} %`);
    if (x.longest_marker_free_s) extra.push(`longest marker-free segment ${fmt(x.longest_marker_free_s, 1)} s`);
    if (x.time_to_first_relocalization_s) extra.push(`time to first relocalisation ${fmt(x.time_to_first_relocalization_s.mean, 2)} s`);
    if (x.failures !== undefined) extra.push(`failures ${x.failures}/${x.runs}`);
    html += `<div class="card" style="margin-top:14px"><h3>${titles[e]}</h3><table><tr><th>method</th><th class="num">ATE RMSE (m)</th><th class="num">drift / distance (%)</th><th class="num">rotation RMSE (°)</th><th class="num">marker pos. RMSE (m)</th><th class="num">loop-closure residual (m)</th></tr>` +
      rows.map(([n, v]) => `<tr class="${n === 'vislam' ? 'best' : ''}"><td>${PAL[n] ? `<span class="swatch" style="background:${PAL[n]}"></span>` : ''}${LABEL[n] || n}</td><td class="num">${ms(v, 'ate_rmse_m')}</td><td class="num">${ms(v, 'drift_per_m_pct', 1)}</td><td class="num">${ms(v, 'rot_rmse_deg', 1)}</td><td class="num">${ms(v, 'marker_pos_rmse_m')}</td><td class="num">${ms(v, 'loop_closure_residual_m')}</td></tr>`).join('') +
      `</table><p class="small muted">${extra.join(' · ')}</p></div>`;
  });
  if (BENCH.robustness) {
    const rb = BENCH.robustness.tests;
    html += `<div class="card" style="margin-top:14px"><h3>Real images · detection under difficult conditions (${BENCH.robustness.frames_tested} room frames)</h3><table><tr><th>condition</th>${[1, 2, 3, 4, 5].map((i) => `<th class="num">level ${i}</th>`).join('')}</tr>` +
      Object.entries(rb).map(([k, v]) => `<tr><td>${k.replace('_', ' ')}</td>${v.map((r) => `<td class="num">${fmt(100 * r.detection_rate, 0)} % <span class="muted small">(${r.level})</span></td>`).join('')}</tr>`).join('') + '</table></div>';
  }
  if (BENCH.screen_tests) {
    html += `<div class="card" style="margin-top:14px"><h3>Real images · ID recognition test (markers on a laptop screen)</h3><table><tr><th>video</th><th class="num">frames</th><th class="num">recognised</th><th class="num">false IDs rejected</th><th>ID sequence</th><th class="num">ID switch gap</th></tr>` +
      Object.entries(BENCH.screen_tests).map(([k, v]) => `<tr><td>${k}</td><td class="num">${v.frames}</td><td class="num">${fmt(100 * v.recognition_rate, 1)} %</td><td class="num">${v.false_positive_detections_rejected}</td><td>${v.id_sequence.join(' → ')}</td><td class="num">${fmt(v.median_id_switch_gap_s * 1000, 0)} ms</td></tr>`).join('') + '</table></div>';
  }
  if (BENCH.sensitivity) {
    html += `<div class="card" style="margin-top:14px"><h3>Real data · sensitivity of the map to modelling choices</h3><table><tr><th>case</th><th class="num">map change RMS (m)</th><th class="num">max (m)</th><th class="num">orthogonality (°)</th><th class="num">gyro bias y (rad/s)</th></tr>` +
      BENCH.sensitivity.map((r) => `<tr><td>${r.case}</td><td class="num">${fmt(r.map_change_rms_m, 3)}</td><td class="num">${fmt(r.map_change_max_m, 3)}</td><td class="num">${fmt(r.orthogonality_dev_deg, 1)}</td><td class="num">${fmt(r.gyro_bias_y, 4)}</td></tr>`).join('') + '</table></div>';
  }
  $('bnTables').innerHTML = html;
  const figs = ['E1_simple', 'E2_marker_loss', 'E2_error_vs_time', 'E3_closed_loop', 'E3_open_loop', 'E4_repeat_run', 'E5_difficult'];
  $('bnFigs').innerHTML = figs.map((f) => `<div><div class="small muted">${f.replace(/_/g, ' ')}</div><img class="fig" src="/results/simulation/plots/${f}.png" onerror="this.parentElement.remove()"></div>`).join('') +
    `<div><div class="small muted">detector robustness (real frames)</div><img class="fig" src="/results/detector/robustness.png" onerror="this.parentElement.remove()"></div>`;
}

/* ---------------- requirements ---------------- */
const REQ = [
  ['Acquisition of a moving camera sequence', 'Phone-browser capture page or import of a user-provided video recording'],
  ['Acquisition of IMU measurements', 'Phone-browser sensor events or user-provided phyphox gyroscope and accelerometer CSV files'],
  ['Timestamping & synchronisation', 'Browser capture uses a common browser clock; imported recordings use an estimated camera–IMU offset'],
  ['Camera calibration', 'Checkerboard intrinsics are loaded from an NPZ file and scaled only when the image aspect ratio is preserved'],
  ['Detection & unique identification of ArUco markers', 'DICT_4X4_50 detection with configurable marker IDs and rejected out-of-map IDs'],
  ['Marker pose relative to the camera', 'IPPE-square PnP estimates marker pose from known-size marker corners'],
  ['Continuous platform trajectory', 'Batch visual–inertial estimation combines visual motion and IMU preintegration across keyframes'],
  ['Construction / loading of a marker map', 'Marker poses are estimated as landmarks and saved in a versioned map with integrity digest'],
  ['Trajectory displayed relative to the marker map', 'Map & replay provides top-down and 3D views when processed results are available'],
  ['Repeated marker observation for correction / loop closure / relocalisation', 'Repeated observations constrain shared landmarks; loop closure requires an actual revisit in the supplied data'],
  ['Comparison against at least one baseline', 'The evaluation module includes inertial, visual-only and causal-filter baselines'],
  ['Quantitative experimental evaluation', 'Synthetic ground-truth benchmarks are included; real-data evaluation is available after adding a recording'],
  ['UI: start/stop acquisition', 'Phone capture page and live webcam controls'],
  ['UI: inspect camera & sensor status', 'Acquire tab displays available dataset, camera and sensor information'],
  ['UI: save / load a dataset', 'Import files or ZIP archives; datasets are stored as folders with a manifest'],
  ['UI: initiate processing', 'Process tab starts the offline pipeline and displays its log'],
  ['UI: view detected markers', 'Annotated video and live webcam overlay when a camera source is available'],
  ['UI: view trajectory and map', 'Map & replay visualises a processed trajectory and landmark map'],
  ['UI: performance / diagnostic information', 'Diagnostics tab displays metrics and plots when result files are available'],
];
$('reqTable').innerHTML = '<tr><th></th><th>requirement</th><th>evidence in this submission</th></tr>' + REQ.map(([a, b]) => `<tr><td><span class="pill ok">✓</span></td><td><b>${a}</b></td><td class="muted">${b}</td></tr>`).join('');

/* ---------------- boot ---------------- */
(async () => {
  resizeCanvases();
  const name = await loadDatasets();
  if (name) loadResults(name);
})();
