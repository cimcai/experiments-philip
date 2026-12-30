// Live Passive-Grid + Ant-Only 3x3 Minimal Neural CA visualization (12 channels, 262 weights, K=4).
import { AntsEnv, BODY_PARTS, W_ARENA, H_ARENA } from './ants_env.js';
import { MinimalAntRunner } from './ants_ca_runner.js';

const $ = id => document.getElementById(id);
const canvas = $('c');
const ctx = canvas.getContext('2d');
const banner = $('statusBanner');

const getFile = async (url, kind) => {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(`Failed to fetch ${url}: ${r.status}`);
  return kind === 'json' ? r.json() : new Float32Array(await r.arrayBuffer());
};

const [meta, wbuf, scene] = await Promise.all([
  getFile('./model.json', 'json'),
  getFile('./weights.bin', 'bin'),
  getFile('./scene.bin', 'bin'),
]);

$('netBadge').textContent = `C=${meta.C} · ${meta.nonzeros}w · K=${meta.P.K}`;

const runner = new MinimalAntRunner(meta, wbuf, scene);
const env = new AntsEnv({ seed: 42, cfg: { antCount: 157 } });
runner.syncStaticEnv(env);

const pheroCanvas = document.createElement('canvas');
pheroCanvas.width = meta.NX;
pheroCanvas.height = meta.NY;
const pheroCtx = pheroCanvas.getContext('2d');
const pheroImg = pheroCtx.createImageData(meta.NX, meta.NY);

const STATE_COLORS = ['#4a9eff', '#ff4040', '#40dd40', '#ff8c00'];
const STATE_NAMES = ['Wander', 'Push', 'Scout', 'Stress'];

let scale = 1;
function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  scale = Math.min((window.innerWidth - 16) / W_ARENA, (window.innerHeight - 16) / H_ARENA);
  const cssW = Math.round(W_ARENA * scale);
  const cssH = Math.round(H_ARENA * scale);
  canvas.style.width = cssW + 'px';
  canvas.style.height = cssH + 'px';
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(scale * dpr, 0, 0, scale * dpr, 0, 0);
}
window.addEventListener('resize', resize);
resize();

let playing = new URLSearchParams(window.location.search).get('autoplay') === '1';
const btnPlay = $('btnPlay');
function syncPlayBtn() {
  btnPlay.textContent = playing ? '⏸ Pause' : '▶ Play';
  btnPlay.classList.toggle('btn-play-glow', !playing);
}
syncPlayBtn();
let speedMul = 1;
let fieldMode = 'PHERO';
let showVectors = true;
let fps = 0, lastFpsTime = performance.now(), fpsFrames = 0;

$('sAnts').oninput = function () {
  $('vAnts').textContent = this.value;
  env.setAntCount(+this.value);
};
$('sForce').oninput = function () {
  env.cfg.pushForce = +this.value / 100;
  $('vForce').textContent = env.cfg.pushForce.toFixed(2);
};
$('sSpeed').oninput = function () {
  speedMul = +this.value;
  $('vSpeed').textContent = this.value + 'x';
};
$('selField').onchange = function () { fieldMode = this.value; };
$('cbWall').onchange = function () {
  env.wallEnabled = this.checked;
  runner._wallsSig = '';
};
$('cbVecs').onchange = function () { showVectors = this.checked; };
btnPlay.onclick = function () {
  playing = !playing;
  syncPlayBtn();
};
$('btnReset').onclick = function () {
  env.reset(null, Math.floor(Math.random() * 100000));
  runner.restart();
  runner.syncStaticEnv(env);
};

// Collapsible Settings popover (starts minimized)
const btnSettings = $('btnSettings');
const controlsPanel = $('controls');
function setSettingsOpen(open) {
  controlsPanel.classList.toggle('open', open);
  btnSettings.classList.toggle('open', open);
  btnSettings.setAttribute('aria-expanded', String(open));
  btnSettings.textContent = open ? '✕ Settings' : '⚙ Settings';
}
btnSettings.onclick = (e) => {
  e.stopPropagation();
  setSettingsOpen(!controlsPanel.classList.contains('open'));
};
controlsPanel.addEventListener('mousedown', (e) => e.stopPropagation());
window.addEventListener('mousedown', (e) => {
  if (controlsPanel.classList.contains('open') && !e.target.closest('#settingsWrap')) {
    setSettingsOpen(false);
  }
});

let drag = null;
function canvasPos(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) / scale, (e.clientY - r.top) / scale];
}

canvas.addEventListener('mousedown', e => {
  const [mx, my] = canvasPos(e);
  if (Math.hypot(mx - env.nest.x, my - env.nest.y) <= env.nest.r + 4) {
    drag = { type: 'nest', lastX: mx, lastY: my };
    canvas.style.cursor = 'grabbing';
    return;
  }
  if (env.distToBody(mx, my) <= 0) {
    drag = { type: 'body', lastX: mx, lastY: my };
    canvas.style.cursor = 'grabbing';
    return;
  }
  let bestAnt = null, bestDist = 15;
  for (const ant of env.ants) {
    const d = Math.hypot(ant.x - mx, ant.y - my);
    if (d < bestDist) { bestDist = d; bestAnt = ant; }
  }
  if (bestAnt) {
    drag = { type: 'ant', ant: bestAnt, lastX: mx, lastY: my };
    bestAnt.state = 0;
    canvas.style.cursor = 'grabbing';
  }
});

canvas.addEventListener('mousemove', e => {
  if (!drag) return;
  const [mx, my] = canvasPos(e);
  if (drag.type === 'nest') {
    env.nest.x = Math.max(env.nest.r + 6, Math.min(W_ARENA - env.nest.r - 6, mx));
    env.nest.y = Math.max(env.nest.r + 6, Math.min(H_ARENA - env.nest.r - 6, my));
    env.solved = false;
  } else if (drag.type === 'ant') {
    drag.ant.x = mx; drag.ant.y = my;
    drag.ant.vx = (mx - drag.lastX) * 0.5;
    drag.ant.vy = (my - drag.lastY) * 0.5;
  } else if (drag.type === 'body') {
    env.addForce((mx - drag.lastX) * 3.0, (my - drag.lastY) * 3.0, drag.lastX, drag.lastY);
  }
  drag.lastX = mx;
  drag.lastY = my;
});

window.addEventListener('mouseup', () => { drag = null; canvas.style.cursor = ''; });

function renderPhero() {
  if (fieldMode === 'NONE') return;
  const data = pheroImg.data;
  const NN = meta.NY * meta.NX;
  const AT = runner.plane('AT');

  if (fieldMode === 'PHERO') {
    const SD = runner.plane('SD');
    const DB = runner.has('DB') ? runner.plane('DB') : null;
    const ST = runner.plane('ST');
    const RF = runner.plane('RF');
    for (let i = 0; i < NN; i++) {
      const pi = i << 2;
      const tv = SD[i] < meta.P.SMAX - 1 ? Math.max(0, Math.min(185, ((1 - SD[i] / 62) * 190) | 0)) : 0;
      const pv = DB && DB[i] < meta.P.DBMAX - 0.5 ? Math.max(0, Math.min(210, ((1 - DB[i] / meta.P.DBMAX) * 210) | 0)) : 0;
      const onB = AT[i] > 0.5;
      const st = onB ? Math.min(1, ST[i] / meta.P.st_spike) : 0;
      const rf = onB ? Math.min(1, RF[i]) : 0;
      data[pi] = Math.min(240, ((pv * 0.15 + st * 180 + rf * 230) | 0));
      data[pi + 1] = Math.max(tv, (rf * 165) | 0);
      data[pi + 2] = Math.max(pv, onB ? 110 : 0);
      data[pi + 3] = Math.min(165, (Math.max(tv, pv, onB ? 115 + st * 60 + rf * 85 : 0) * 0.78) | 0);
    }
  } else if (fieldMode === 'COM') {
    const RX = runner.plane('RX'), RY = runner.plane('RY');
    for (let i = 0; i < NN; i++) {
      const pi = i << 2;
      if (AT[i] < 0.5) { data[pi + 3] = 0; continue; }
      const m = Math.min(1, Math.hypot(RX[i], RY[i]) / 4.0);
      const a = Math.atan2(RY[i], RX[i]);
      data[pi] = ((0.5 + 0.5 * Math.cos(a)) * 220) | 0;
      data[pi + 1] = ((0.5 + 0.5 * Math.cos(a - 2.094)) * 220) | 0;
      data[pi + 2] = ((0.5 + 0.5 * Math.cos(a + 2.094)) * 220) | 0;
      data[pi + 3] = (90 + m * 120) | 0;
    }
  } else if (fieldMode === 'FORCE') {
    const FX = runner.plane('FX'), FY = runner.plane('FY');
    for (let i = 0; i < NN; i++) {
      const pi = i << 2;
      const m = Math.min(1, Math.hypot(FX[i], FY[i]));
      if (m < 0.02) { data[pi + 3] = 0; continue; }
      const a = Math.atan2(FY[i], FX[i]);
      data[pi] = ((0.5 + 0.5 * Math.cos(a)) * m * 220) | 0;
      data[pi + 1] = ((0.5 + 0.5 * Math.cos(a - 2.094)) * m * 220) | 0;
      data[pi + 2] = ((0.5 + 0.5 * Math.cos(a + 2.094)) * m * 220) | 0;
      data[pi + 3] = (m * 165) | 0;
    }
  } else if (fieldMode === 'SPIKE') {
    const ST = runner.plane('ST'), RF = runner.plane('RF');
    for (let i = 0; i < NN; i++) {
      const pi = i << 2;
      if (AT[i] < 0.5) { data[pi + 3] = 0; continue; }
      const st = Math.min(1, ST[i] / meta.P.st_spike);
      const rf = Math.min(1, RF[i]);
      data[pi] = (70 + st * 180 + rf * 180) | 0;
      data[pi + 1] = (40 + rf * 190) | 0;
      data[pi + 2] = (50 + (1 - st) * 90) | 0;
      data[pi + 3] = (110 + Math.max(st, rf) * 120) | 0;
    }
  }

  pheroCtx.putImageData(pheroImg, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(pheroCanvas, meta.ORIGIN_X, meta.ORIGIN_Y, meta.NX * meta.SPX, meta.NY * meta.SPX);
  ctx.restore();
}

function renderWallsAndNest() {
  if (env.wallEnabled) {
    ctx.fillStyle = '#444';
    for (const w of env.walls) ctx.fillRect(w.x, w.y, w.w, w.h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    for (let i = 0; i < env.walls.length; i += 2) {
      const wx = env.walls[i].x, ww = env.walls[i].w;
      const gapTop = env.walls[i].y + env.walls[i].h;
      const gapBot = env.walls[i + 1].y;
      ctx.moveTo(wx, gapTop); ctx.lineTo(wx + ww, gapTop);
      ctx.moveTo(wx, gapBot); ctx.lineTo(wx + ww, gapBot);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.beginPath();
  ctx.arc(env.nest.x, env.nest.y, env.nest.r, 0, Math.PI * 2);
  ctx.strokeStyle = env.solved ? 'rgba(110, 240, 164, 0.85)' : 'rgba(255, 255, 255, 0.35)';
  ctx.lineWidth = env.solved ? 2.5 : 1.5;
  ctx.stroke();
  ctx.fillStyle = env.solved ? 'rgba(110, 240, 164, 0.14)' : 'rgba(255, 255, 255, 0.06)';
  ctx.fill();
  ctx.fillStyle = env.solved ? 'rgba(110, 240, 164, 0.9)' : 'rgba(255, 255, 255, 0.4)';
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('nest', env.nest.x, env.nest.y);
}

function renderBody() {
  ctx.save();
  ctx.translate(env.body.x, env.body.y);
  ctx.rotate(env.body.angle);
  ctx.fillStyle = '#cc3333';
  for (const p of BODY_PARTS) ctx.fillRect(p.cx - p.hw, p.cy - p.hh, p.hw * 2, p.hh * 2);
  ctx.restore();
}

function renderAnts() {
  const r = env.cfg.antSize;
  for (let s = 0; s < 4; s++) {
    ctx.beginPath();
    ctx.fillStyle = STATE_COLORS[s];
    for (const ant of env.ants) {
      if (ant.state !== s) continue;
      ctx.moveTo(ant.x + r, ant.y);
      ctx.arc(ant.x, ant.y, r, 0, Math.PI * 2);
    }
    ctx.fill();
  }
  if (showVectors) {
    const vecLen = 8;
    ctx.lineWidth = 1.2;
    for (const s of [1, 3]) {
      ctx.strokeStyle = STATE_COLORS[s];
      ctx.beginPath();
      for (const ant of env.ants) {
        if (ant.state !== s) continue;
        ctx.moveTo(ant.x, ant.y);
        ctx.lineTo(ant.x + ant.pushDx * vecLen, ant.y + ant.pushDy * vecLen);
      }
      ctx.stroke();
    }
  }
}

function renderLegend() {
  const x = W_ARENA - 12, lineH = 16, dotR = 4;
  const y0 = H_ARENA - STATE_NAMES.length * lineH - 10;
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i < STATE_NAMES.length; i++) {
    const cy = y0 + i * lineH + lineH / 2;
    ctx.fillStyle = STATE_COLORS[i];
    ctx.beginPath();
    ctx.arc(x, cy, dotR, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
    ctx.fillText(STATE_NAMES[i], x - dotR - 6, cy);
  }
}

function renderInfo() {
  fpsFrames++;
  const now = performance.now();
  if (now - lastFpsTime > 450) {
    fps = Math.round((fpsFrames / (now - lastFpsTime)) * 1000);
    lastFpsTime = now;
    fpsFrames = 0;
  }
  const AT = runner.plane('AT'), ST = runner.plane('ST'), RF = runner.plane('RF');
  let stMax = 0, rfMax = 0;
  for (let i = 0; i < AT.length; i++) if (AT[i] > 0.5) {
    if (ST[i] > stMax) stMax = ST[i];
    if (RF[i] > rfMax) rfMax = RF[i];
  }
  const regime = env.solved && stMax < 1 ? 'AT NEST (CALM)' : rfMax > meta.P.rf_split ? 'ESCAPE SPIKE' : stMax >= 8 ? 'WALL HOOK' : 'SCENT GLIDE';

  const w1 = env.passedWall1 ? '✓' : '·';
  const w2 = env.passedWall2 ? '✓' : '·';
  if (env.solved) {
    banner.textContent = `DELIVERED (${env.moves}m) · W1:${w1} W2:${w2} · ${regime}`;
    banner.className = 'solved';
  } else {
    banner.textContent = `Move ${env.moves} · W1:${w1} W2:${w2} · ${regime}`;
    banner.className = '';
  }
}

function frame() {
  if (playing) {
    for (let i = 0; i < speedMul; i++) runner.stepMove(env);
  } else if (drag && drag.type === 'body') {
    env.updateBody();
  }

  ctx.fillStyle = '#111';
  ctx.fillRect(0, 0, W_ARENA, H_ARENA);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W_ARENA - 1, H_ARENA - 1);

  renderPhero();
  renderWallsAndNest();
  renderBody();
  renderAnts();
  renderLegend();
  renderInfo();
  requestAnimationFrame(frame);
}

requestAnimationFrame(frame);
