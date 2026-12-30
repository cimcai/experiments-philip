// Passive-Grid + Ant-Only 3x3 Neural CA runner supporting minimal channel layouts (with DB recruitment).
// Strictly enforces the passive-grid contract:
//   - Empty cells NEVER execute the neural network and NEVER diffuse across walls.
//   - ca.stepCells() runs EXCLUSIVELY on ant-occupied cells.

import { CA } from './ca.js';

export class MinimalAntRunner {
  constructor(meta, wbuf, scene) {
    this.ca = new CA(meta, wbuf);
    this.meta = meta;
    this.scene = scene;
    this.NY = meta.NY;
    this.NX = meta.NX;
    this.NN = this.NY * this.NX;
    this.K = meta.P.K ?? 4;
    this.K_FREE = meta.P.K_FREE ?? 2;
    this.s = meta.SPX;
    this.ox = meta.ORIGIN_X;
    this.oy = meta.ORIGIN_Y;
    this.SMAX = meta.P.SMAX;
    this.DBMAX = meta.P.DBMAX;
    this.state = Float32Array.from(scene);
    this._wallsSig = '';
    this._nestSig = '';
    this._seen = new Uint8Array(this.NN);
    this._attCells = new Int32Array(this.NN);
    this._freeCells = new Int32Array(this.NN);
    this.lastActiveAttached = 0;
    this.lastActiveFree = 0;
    this.clearWhenEmpty = meta.clearWhenEmpty || [];
    this.resetToSmaxWhenEmpty = meta.resetToSmaxWhenEmpty || [];
    this.painChannel = meta.painChannel || 'ST';
    this.painOffset = meta.painOffset ?? 0.0;
    this.painScale = meta.painScale ?? 0.05;
  }

  has(name) {
    return this.ca.CH[name] !== undefined;
  }

  restart() {
    this.state.set(this.scene);
    this._wallsSig = '';
    this._nestSig = '';
    this.lastActiveAttached = 0;
    this.lastActiveFree = 0;
  }

  plane(name) {
    return this.ca.plane(this.state, this.ca.CH[name]);
  }

  cellIndex(wx, wy) {
    const ix = Math.max(0, Math.min(this.NX - 1, Math.floor((wx - this.ox) / this.s)));
    const iy = Math.max(0, Math.min(this.NY - 1, Math.floor((wy - this.oy) / this.s)));
    return iy * this.NX + ix;
  }

  syncStaticEnv(env) {
    const { NY, NX, s, ox, oy } = this;
    const SD = this.plane('SD');
    const DB = this.has('DB') ? this.plane('DB') : null;

    const nSig = `${env.nest.x.toFixed(1)},${env.nest.y.toFixed(1)},${env.nest.r}`;
    if (nSig !== this._nestSig) {
      this._nestSig = nSig;
      const nx = env.nest.x, ny = env.nest.y, nr2 = env.nest.r * env.nest.r;
      for (let iy = 0; iy < NY; iy++) {
        const dy = oy + (iy + 0.5) * s - ny;
        const row = iy * NX;
        for (let ix = 0; ix < NX; ix++) {
          const dx = ox + (ix + 0.5) * s - nx;
          if (dx * dx + dy * dy <= nr2) SD[row + ix] = 0.0;
        }
      }
    }

    const walls = env.activeWalls();
    const wSig = walls.map(w => `${w.x.toFixed(1)},${w.y.toFixed(1)},${w.w},${w.h.toFixed(1)}`).join(';');
    if (wSig !== this._wallsSig) {
      this._wallsSig = wSig;
      const cellArea = s * s;
      for (let iy = 0; iy < NY; iy++) {
        const y0 = oy + iy * s, y1 = y0 + s;
        const row = iy * NX;
        for (let ix = 0; ix < NX; ix++) {
          const k = row + ix;
          const x0 = ox + ix * s, x1 = x0 + s;
          if (x1 <= 0 || x0 >= env.W || y1 <= 0 || y0 >= env.H) {
            SD[k] = this.SMAX;
            if (DB) DB[k] = this.DBMAX;
            continue;
          }
          let area = 0;
          for (let i = 0; i < walls.length; i++) {
            const w = walls[i];
            const oxw = Math.min(x1, w.x + w.w) - Math.max(x0, w.x);
            const oyw = Math.min(y1, w.y + w.h) - Math.max(y0, w.y);
            if (oxw > 0 && oyw > 0) area += oxw * oyw;
          }
          if (area / cellArea > 0.35) {
            SD[k] = this.SMAX;
            if (DB) DB[k] = this.DBMAX;
          }
        }
      }
    }
  }

  onAntStep = (ant) => {
    const k = this.cellIndex(ant.x, ant.y);
    if (k === ant.lastCell) return;
    const prev = ant.lastCell;
    ant.lastCell = k;
    if (prev >= 0) {
      const py = (prev / this.NX) | 0, px = prev - py * this.NX;
      const cy = (k / this.NX) | 0, cx = k - cy * this.NX;
      const hop = Math.hypot(cx - px, cy - py);
      ant.dNest = Math.min(this.SMAX, ant.dNest + hop);
      ant.dBody = Math.min(this.DBMAX, ant.dBody + hop);
    }
    const SD = this.plane('SD');
    if (ant.dNest < SD[k]) SD[k] = ant.dNest;
    else if (SD[k] < ant.dNest) ant.dNest = SD[k];
    if (this.has('DB')) {
      const DB = this.plane('DB');
      if (ant.dBody < DB[k]) DB[k] = ant.dBody;
      else if (DB[k] < ant.dBody) ant.dBody = DB[k];
    }
  };

  stepCAForAnts(env) {
    this.syncStaticEnv(env);

    const NN = this.NN;
    const AT = this.plane('AT');
    const SD = this.plane('SD');
    const DB = this.has('DB') ? this.plane('DB') : null;
    const clearPlanes = this.clearWhenEmpty.map(c => this.plane(c));
    const smaxPlanes = this.resetToSmaxWhenEmpty.map(c => this.plane(c));

    AT.fill(0);
    this._seen.fill(0);
    let nAtt = 0, nFree = 0;

    for (let i = 0; i < env.ants.length; i++) {
      const ant = env.ants[i];
      const k = this.cellIndex(ant.x, ant.y);
      if (ant.state === 1 || ant.state === 3) {
        AT[k] = 1.0;
        if (this._seen[k] === 0) {
          this._seen[k] = 1;
          this._attCells[nAtt++] = k;
        }
      }
    }

    for (let i = 0; i < env.ants.length; i++) {
      const ant = env.ants[i];
      if (ant.state === 0 || ant.state === 2) {
        const k = this.cellIndex(ant.x, ant.y);
        if (ant.dNest < SD[k]) SD[k] = ant.dNest;
        else if (SD[k] < ant.dNest) ant.dNest = SD[k];
        if (DB) {
          if (ant.dBody < DB[k]) DB[k] = ant.dBody;
          else if (DB[k] < ant.dBody) ant.dBody = DB[k];
        }
        if (this._seen[k] === 0) {
          this._seen[k] = 2;
          this._freeCells[nFree++] = k;
        }
      }
    }

    const SMAX = this.SMAX;
    const DBMAX = this.DBMAX;
    for (let k = 0; k < NN; k++) {
      if (this._seen[k] !== 1) {
        for (let p = 0; p < clearPlanes.length; p++) clearPlanes[p][k] = 0;
        for (let p = 0; p < smaxPlanes.length; p++) smaxPlanes[p][k] = SMAX;
        if (SD[k] < SMAX) {
          const ns = SD[k] + 0.0005;
          SD[k] = ns > SMAX ? SMAX : ns;
        }
        if (DB && DB[k] < DBMAX) {
          const nd = DB[k] + 0.005;
          DB[k] = nd > DBMAX ? DBMAX : nd;
        }
      }
    }

    if (nFree > 0) {
      for (let t = 0; t < this.K_FREE; t++) {
        this.ca.stepCells(this.state, this._freeCells, nFree);
      }
      for (let i = 0; i < env.ants.length; i++) {
        const ant = env.ants[i];
        if (ant.state === 0 || ant.state === 2) {
          const k = this.cellIndex(ant.x, ant.y);
          if (SD[k] < ant.dNest) ant.dNest = SD[k];
          if (DB && DB[k] < ant.dBody) ant.dBody = DB[k];
        }
      }
    }

    if (nAtt > 0) {
      for (let t = 0; t < this.K; t++) {
        this.ca.stepCells(this.state, this._attCells, nAtt);
      }
    }

    this.lastActiveAttached = nAtt;
    this.lastActiveFree = nFree;
  }

  readForce = (wx, wy) => {
    const k = this.cellIndex(wx, wy);
    return [this.plane('FX')[k], this.plane('FY')[k]];
  };

  readSmell = (wx, wy) => {
    if (this.has('SX') && this.has('SY')) {
      const k = this.cellIndex(wx, wy);
      return [this.plane('SX')[k], this.plane('SY')[k]];
    }
    const SD = this.plane('SD');
    const ix = Math.max(1, Math.min(this.NX - 2, Math.floor((wx - this.ox) / this.s)));
    const iy = Math.max(1, Math.min(this.NY - 2, Math.floor((wy - this.oy) / this.s)));
    const k = iy * this.NX + ix;
    const s0 = SD[k];
    const gx = Math.max(0, Math.min(1.5, s0 - SD[k + 1])) - Math.max(0, Math.min(1.5, s0 - SD[k - 1]));
    const gy = Math.max(0, Math.min(1.5, s0 - SD[k + this.NX])) - Math.max(0, Math.min(1.5, s0 - SD[k - this.NX]));
    return [Math.max(-1, Math.min(1, gx)), Math.max(-1, Math.min(1, gy))];
  };

  readPain = (wx, wy) => {
    const k = this.cellIndex(wx, wy);
    return Math.max(0, Math.min(1, (this.plane(this.painChannel)[k] - this.painOffset) * this.painScale));
  };

  readBodyGrad = (wx, wy) => {
    if (!this.has('DB')) return [0, 0];
    const DB = this.plane('DB');
    const ix = Math.max(1, Math.min(this.NX - 2, Math.floor((wx - this.ox) / this.s)));
    const iy = Math.max(1, Math.min(this.NY - 2, Math.floor((wy - this.oy) / this.s)));
    const k = iy * this.NX + ix;
    return [-(DB[k + 1] - DB[k - 1]) * 0.5, -(DB[k + this.NX] - DB[k - this.NX]) * 0.5];
  };

  stepMove(env) {
    this.stepCAForAnts(env);
    return env.stepMove(this.readForce, this.readBodyGrad, this.readSmell, this.readPain, this.onAntStep);
  }
}
