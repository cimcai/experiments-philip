// Rigid-body SAT impulse physics + Passive-Grid Ant Colony for Philip's EXACT ants.html setup.
//
// Key difference from active-grid Neural Ants:
//   - Free & scouting ants physically carry `dNest` and `dBody` odometry counters and lay down
//     obstacle-aware nest-distance (SD) and body-distance (DB) pheromones onto the PASSIVE grid
//     as they walk through both 55 px slits.
//   - Attached carrier ants grip around the body perimeter (`AT > 0`) and run the 3x3 local NCA
//     exclusively at their own positions to coordinate hooking, torque, and Escape Reset maneuvers.

export const W_ARENA = 720;
export const H_ARENA = 408;

// Philip's EXACT I-shape from experiments-philip/ants.html
export const BODY_PARTS = [
  { cx: 0, cy: -60.3, hw: 40, hh: 7 },
  { cx: 0, cy: 0, hw: 7, hh: 53.3 },
  { cx: 0, cy: 60.3, hw: 17.5, hh: 7 },
];

export const DEFAULT_CFG = {
  antCount: 320,        // ~125 attached carriers (connected perimeter ring) + ~195 free scouts laying pheromone
  antSpeed: 2.0,        // lively scouting speed so ants discover the 2-slit path quickly
  antSize: 2.5,
  pushForce: 0.16,
  contactDist: 8,
  bodyMass: 85,
  bodyInertia: 175000,
  bodyLinDrag: 0.93,
  bodyAngDrag: 0.91,
  gapHeight: 55,
  wallSep: 100,
  wallWidth: 12,
  wanderNoise: 0.45,
  physicsStepsPerMove: 6,
  satSubsteps: 4,
  contactSlop: 0.55,
};

export function pointInRect(px, py, r) {
  return px > r.x && px < r.x + r.w && py > r.y && py < r.y + r.h;
}

export function sdBox(px, py, cx, cy, hw, hh) {
  const dx = Math.abs(px - cx) - hw;
  const dy = Math.abs(py - cy) - hh;
  const outside = Math.sqrt(Math.max(dx, 0) ** 2 + Math.max(dy, 0) ** 2);
  return outside + Math.min(Math.max(dx, dy), 0);
}

// Exact SAT OBB-vs-AABB contact returning { pen, nx, ny, cpx, cpy } pushing OBB out of AABB, or null.
export function obbAabbContact(pcx, pcy, c, s, hw, hh, wx, wy, ww, wh) {
  const rcx = wx + ww * 0.5;
  const rcy = wy + wh * 0.5;
  const rhw = ww * 0.5;
  const rhh = wh * 0.5;
  const dx = pcx - rcx;
  const dy = pcy - rcy;
  const ac = Math.abs(c);
  const as = Math.abs(s);

  const o1 = rhw + hw * ac + hh * as - Math.abs(dx);
  if (o1 <= 0) return null;
  const o2 = rhh + hw * as + hh * ac - Math.abs(dy);
  if (o2 <= 0) return null;
  const du = dx * c + dy * s;
  const o3 = hw + rhw * ac + rhh * as - Math.abs(du);
  if (o3 <= 0) return null;
  const dv = -dx * s + dy * c;
  const o4 = hh + rhw * as + rhh * ac - Math.abs(dv);
  if (o4 <= 0) return null;

  let bestO = o1;
  let axis = 0;
  if (o2 < bestO) { bestO = o2; axis = 1; }
  if (o3 < bestO) { bestO = o3; axis = 2; }
  if (o4 < bestO) { bestO = o4; axis = 3; }

  let nx, ny, cpx, cpy;
  if (axis === 0) {
    nx = dx >= 0 ? 1 : -1;
    ny = 0;
    const su = nx * c + ny * s >= 0 ? -1 : 1;
    const sv = -nx * s + ny * c >= 0 ? -1 : 1;
    cpx = pcx + su * hw * c - sv * hh * s;
    cpy = pcy + su * hw * s + sv * hh * c;
  } else if (axis === 1) {
    nx = 0;
    ny = dy >= 0 ? 1 : -1;
    const su = nx * c + ny * s >= 0 ? -1 : 1;
    const sv = -nx * s + ny * c >= 0 ? -1 : 1;
    cpx = pcx + su * hw * c - sv * hh * s;
    cpy = pcy + su * hw * s + sv * hh * c;
  } else if (axis === 2) {
    const sgn = du >= 0 ? 1 : -1;
    nx = sgn * c;
    ny = sgn * s;
    cpx = rcx + (nx >= 0 ? rhw : -rhw);
    cpy = rcy + (ny >= 0 ? rhh : -rhh);
  } else {
    const sgn = dv >= 0 ? 1 : -1;
    nx = -sgn * s;
    ny = sgn * c;
    cpx = rcx + (nx >= 0 ? rhw : -rhw);
    cpy = rcy + (ny >= 0 ? rhh : -rhh);
  }
  return { pen: bestO, nx, ny, cpx, cpy };
}

export function makeRng(seed = 42) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class AntsEnv {
  constructor(opts = {}) {
    this.W = W_ARENA;
    this.H = H_ARENA;
    this.cfg = { ...DEFAULT_CFG, ...(opts.cfg || {}) };
    this.parts = BODY_PARTS;
    this.wallEnabled = opts.wallEnabled ?? true;
    this.rng = makeRng(opts.seed ?? 42);
    this.walls = [];
    this.nest = { x: this.W - 40, y: this.H / 2, r: 30 };
    this.ants = [];
    this.body = { x: this.W * 0.25, y: this.H * 0.5, angle: 0, vx: 0, vy: 0, angVel: 0, fx: 0, fy: 0, torque: 0 };
    this.moves = 0;
    this.maxPenetration = 0;
    this.maxJump = 0;
    this.passedWall1 = false;
    this.passedWall2 = false;
    this.solved = false;
    this.initWalls();
    this.reset(opts.start || null, opts.seed ?? 42);
  }

  initWalls() {
    const wallX = this.W * 0.55;
    const wall2X = wallX - this.cfg.wallSep;
    const wallW = this.cfg.wallWidth;
    const gapH = this.cfg.gapHeight;
    const gapTop = this.H / 2 - gapH / 2;
    const gapBot = this.H / 2 + gapH / 2;
    this.wall1X = wall2X;
    this.wall2X = wallX;
    this.walls = [
      { x: wallX, y: 0, w: wallW, h: gapTop },
      { x: wallX, y: gapBot, w: wallW, h: this.H - gapBot },
      { x: wall2X, y: 0, w: wallW, h: gapTop },
      { x: wall2X, y: gapBot, w: wallW, h: this.H - gapBot },
    ];
    this.nest = { x: this.W - 40, y: this.H / 2, r: 30 };
  }

  activeWalls() {
    return this.wallEnabled ? this.walls : [];
  }

  reset(start = null, seed = null) {
    if (seed !== null) this.rng = makeRng(seed);
    const s = start || { x: this.W * 0.25, y: this.H * 0.5, angle: 0 };
    this.body = {
      x: s.x,
      y: s.y,
      angle: s.angle ?? 0,
      vx: 0,
      vy: 0,
      angVel: 0,
      fx: 0,
      fy: 0,
      torque: 0,
    };
    this.initWalls();
    this.initAnts();
    this.moves = 0;
    this.maxPenetration = 0;
    this.maxJump = 0;
    this.passedWall1 = false;
    this.passedWall2 = false;
    this.solved = false;
  }

  localToWorld(lx, ly) {
    const c = Math.cos(this.body.angle), s = Math.sin(this.body.angle);
    return [this.body.x + lx * c - ly * s, this.body.y + lx * s + ly * c];
  }

  worldToLocal(wx, wy) {
    const dx = wx - this.body.x, dy = wy - this.body.y;
    const c = Math.cos(-this.body.angle), s = Math.sin(-this.body.angle);
    return [dx * c - dy * s, dx * s + dy * c];
  }

  distToBody(wx, wy) {
    const [lx, ly] = this.worldToLocal(wx, wy);
    let min = Infinity;
    for (const p of this.parts) min = Math.min(min, sdBox(lx, ly, p.cx, p.cy, p.hw, p.hh));
    return min;
  }

  bodyMinMaxX() {
    const c = Math.cos(this.body.angle), s = Math.sin(this.body.angle);
    const ac = Math.abs(c), as = Math.abs(s);
    let minX = Infinity, maxX = -Infinity;
    for (const p of this.parts) {
      const pcx = this.body.x + p.cx * c - p.cy * s;
      const ex = p.hw * ac + p.hh * as;
      if (pcx - ex < minX) minX = pcx - ex;
      if (pcx + ex > maxX) maxX = pcx + ex;
    }
    return [minX, maxX];
  }

  addForce(fx, fy, wx, wy) {
    this.body.fx += fx;
    this.body.fy += fy;
    const rx = wx - this.body.x, ry = wy - this.body.y;
    this.body.torque += rx * fy - ry * fx;
  }

  updateBody() {
    const m = this.cfg.bodyMass;
    const I = this.cfg.bodyInertia;
    const sub = this.cfg.satSubsteps;
    const dt = 1 / sub;
    const linDrag = Math.pow(this.cfg.bodyLinDrag, dt);
    const angDrag = Math.pow(this.cfg.bodyAngDrag, dt);
    const slop = this.cfg.contactSlop;
    const fx = this.body.fx, fy = this.body.fy, torque = this.body.torque;
    this.body.fx = this.body.fy = this.body.torque = 0;

    const walls = this.activeWalls();

    for (let k = 0; k < sub; k++) {
      const ox = this.body.x, oy = this.body.y;
      this.body.vx = (this.body.vx + (fx / m) * dt) * linDrag;
      this.body.vy = (this.body.vy + (fy / m) * dt) * linDrag;
      this.body.angVel = (this.body.angVel + (torque / I) * dt) * angDrag;

      const spd = Math.hypot(this.body.vx, this.body.vy);
      if (spd > 2.2) {
        this.body.vx *= 2.2 / spd;
        this.body.vy *= 2.2 / spd;
      }
      if (this.body.angVel > 0.028) this.body.angVel = 0.028;
      if (this.body.angVel < -0.028) this.body.angVel = -0.028;

      this.body.x += this.body.vx * dt;
      this.body.y += this.body.vy * dt;
      this.body.angle += this.body.angVel * dt;

      for (let it = 0; it < 6; it++) {
        const c = Math.cos(this.body.angle), s = Math.sin(this.body.angle);
        const ac = Math.abs(c), as = Math.abs(s);
        const contacts = [];

        for (const p of this.parts) {
          const pcx = this.body.x + p.cx * c - p.cy * s;
          const pcy = this.body.y + p.cx * s + p.cy * c;
          for (const w of walls) {
            const ct = obbAabbContact(pcx, pcy, c, s, p.hw, p.hh, w.x, w.y, w.w, w.h);
            if (ct) contacts.push(ct);
          }
          const ex = p.hw * ac + p.hh * as;
          const ey = p.hw * as + p.hh * ac;
          if (pcx - ex < 2) contacts.push({ pen: 2 - (pcx - ex), nx: 1, ny: 0, cpx: pcx - ex, cpy: pcy });
          if (pcx + ex > this.W - 2) contacts.push({ pen: pcx + ex - (this.W - 2), nx: -1, ny: 0, cpx: pcx + ex, cpy: pcy });
          if (pcy - ey < 2) contacts.push({ pen: 2 - (pcy - ey), nx: 0, ny: 1, cpx: pcx, cpy: pcy - ey });
          if (pcy + ey > this.H - 2) contacts.push({ pen: pcy + ey - (this.H - 2), nx: 0, ny: -1, cpx: pcx, cpy: pcy + ey });
        }

        if (!contacts.length) break;

        for (const ct of contacts) {
          if (ct.pen > this.maxPenetration) this.maxPenetration = ct.pen;
          const rx = ct.cpx - this.body.x, ry = ct.cpy - this.body.y;
          const rn = rx * ct.ny - ry * ct.nx;
          const invEff = 1 / m + (rn * rn) / I;

          const vpx = this.body.vx - this.body.angVel * ry;
          const vpy = this.body.vy + this.body.angVel * rx;
          const vn = vpx * ct.nx + vpy * ct.ny;
          if (vn < 0) {
            const jn = (-1.05 * vn) / invEff;
            this.body.vx += (jn / m) * ct.nx;
            this.body.vy += (jn / m) * ct.ny;
            this.body.angVel += (jn * rn) / I;
          }

          if (ct.pen > slop) {
            const corr = Math.min(ct.pen - slop, 1.5) * 0.65;
            const lam = corr / invEff;
            this.body.x += (lam / m) * ct.nx;
            this.body.y += (lam / m) * ct.ny;
            this.body.angle += (lam * rn) / I;
          }
        }
      }

      const jump = Math.hypot(this.body.x - ox, this.body.y - oy);
      if (jump > this.maxJump) this.maxJump = jump;
    }

    const [minX] = this.bodyMinMaxX();
    if (this.wallEnabled) {
      if (minX > this.wall1X + this.cfg.wallWidth) this.passedWall1 = true;
      if (minX > this.wall2X + this.cfg.wallWidth) this.passedWall2 = true;
    }
    if (this.distToBody(this.nest.x, this.nest.y) <= this.nest.r) {
      this.solved = true;
    }
  }

  // ---- Ant Colony (with mobile odometry dNest / dBody for passive-grid pheromone laying!) ------
  // States:
  //   0 = Wander / recruit (blue, scouts arena & follows -grad DB to grip body)
  //   1 = Push / carry (red, attached to body, runs 3x3 NCA at its cell & exerts (FX, FY))
  //   2 = Scout / trail-layer (green, carries nest distance wave out from nest & refreshes trail)
  //   3 = Pain / freeing-turn push (orange, attached to body while NCA PAIN > 0.45)
  createAnt() {
    const r = this.rng;
    const a = r() * Math.PI * 2;
    const spd = this.cfg.antSpeed * (0.85 + r() * 0.35);
    return {
      x: 8 + r() * (this.W - 16),
      y: 8 + r() * (this.H - 16),
      vx: Math.cos(a) * spd,
      vy: Math.sin(a) * spd,
      speed: spd,
      state: 0,
      pushDx: 0,
      pushDy: 0,
      attachLx: 0,
      attachLy: 0,
      timer: 0,
      dNest: 220.0,   // ant-carried nest distance odometry (cells)
      dBody: 18.0,    // ant-carried body distance odometry (cells)
      lastCell: -1,   // last passive-grid cell index visited
    };
  }

  spawnSafe() {
    const walls = this.activeWalls();
    for (let tries = 0; tries < 25; tries++) {
      const ant = this.createAnt();
      if (this.distToBody(ant.x, ant.y) > 12) {
        let inWall = false;
        for (const w of walls) if (pointInRect(ant.x, ant.y, w)) inWall = true;
        if (!inWall) return ant;
      }
    }
    return this.createAnt();
  }

  initAnts() {
    this.ants = [];
    for (let i = 0; i < this.cfg.antCount; i++) {
      const ant = this.spawnSafe();
      if (i < this.cfg.antCount * 0.50) {
        // Start ~50% near the body so a dense, connected perimeter ring forms immediately
        const p = this.parts[i % this.parts.length];
        const [wx, wy] = this.localToWorld(
          p.cx + (this.rng() * 2 - 1) * p.hw,
          p.cy + (this.rng() * 2 - 1) * p.hh,
        );
        ant.x = Math.max(8, Math.min(this.W - 8, wx + (this.rng() - 0.5) * 16));
        ant.y = Math.max(8, Math.min(this.H - 8, wy + (this.rng() - 0.5) * 16));
      } else if (i < this.cfg.antCount * 0.70) {
        // Start ~20% as scouts emerging from the nest (natural colony home!)
        const a = this.rng() * Math.PI * 2;
        const rad = this.rng() * this.nest.r;
        ant.x = this.nest.x + Math.cos(a) * rad;
        ant.y = this.nest.y + Math.sin(a) * rad;
        ant.dNest = 0.0;
        ant.state = 2;
      }
      this.ants.push(ant);
    }
  }

  setAntCount(target) {
    this.cfg.antCount = target;
    while (this.ants.length < target) this.ants.push(this.spawnSafe());
    while (this.ants.length > target) this.ants.pop();
  }

  snapLocalToBody(lx, ly) {
    let bestD = Infinity, bestX = lx, bestY = ly;
    const inset = 1.2;
    for (const p of this.parts) {
      const ihw = Math.max(1, p.hw - inset);
      const ihh = Math.max(1, p.hh - inset);
      const cx = Math.max(p.cx - ihw, Math.min(p.cx + ihw, lx));
      const cy = Math.max(p.cy - ihh, Math.min(p.cy + ihh, ly));
      const d = Math.hypot(lx - cx, ly - cy);
      if (d < bestD) { bestD = d; bestX = cx; bestY = cy; }
    }
    return [bestX, bestY];
  }

  antWallBounce(ant, walls) {
    for (const wall of walls) {
      if (pointInRect(ant.x, ant.y, wall)) {
        const dL = ant.x - wall.x;
        const dR = wall.x + wall.w - ant.x;
        const dT = ant.y - wall.y;
        const dB = wall.y + wall.h - ant.y;
        const mMin = Math.min(dL, dR, dT, dB);
        if (mMin === dL) { ant.x = wall.x - 1; ant.vx = -Math.abs(ant.vx); }
        else if (mMin === dR) { ant.x = wall.x + wall.w + 1; ant.vx = Math.abs(ant.vx); }
        else if (mMin === dT) { ant.y = wall.y - 1; ant.vy = -Math.abs(ant.vy); }
        else { ant.y = wall.y + wall.h + 1; ant.vy = Math.abs(ant.vy); }
      }
    }
    const m = 4;
    if (ant.x < m) { ant.x = m; ant.vx = Math.abs(ant.vx); }
    if (ant.x > this.W - m) { ant.x = this.W - m; ant.vx = -Math.abs(ant.vx); }
    if (ant.y < m) { ant.y = m; ant.vy = Math.abs(ant.vy); }
    if (ant.y > this.H - m) { ant.y = this.H - m; ant.vy = -Math.abs(ant.vy); }
  }

  stepPhysics(readForce, readBodyGrad, readSmell, readPain, onAntStep = null) {
    const r = this.rng;
    const walls = this.activeWalls();
    const cellSize = 12.0;

    let attachedCount = 0;
    for (const ant of this.ants) if (ant.state === 1 || ant.state === 3) attachedCount++;
    const effForce = this.cfg.pushForce * (95 / Math.max(20, attachedCount));

    for (const ant of this.ants) {
      // ---- STATES 1 & 3: ATTACHED CARRYING ANTS ----
      if (ant.state === 1 || ant.state === 3) {
        const [wx, wy] = this.localToWorld(ant.attachLx, ant.attachLy);
        ant.x = wx;
        ant.y = wy;
        ant.dBody = 0.0;

        const painHere = readPain(wx, wy);
        ant.state = painHere > 0.45 ? 3 : 1;

        let [fx, fy] = readForce(wx, wy);
        const mag = Math.hypot(fx, fy);
        if (mag > 1.0) { fx /= mag; fy /= mag; }
        ant.pushDx = fx;
        ant.pushDy = fy;

        this.addForce(fx * effForce, fy * effForce, wx, wy);

        ant.timer++;
        let forceDetach = false;
        for (const wall of walls) {
          if (ant.x > wall.x + 1.5 && ant.x < wall.x + wall.w - 1.5 && ant.y > wall.y + 1.5 && ant.y < wall.y + wall.h - 1.5) {
            forceDetach = true;
          }
        }
        if (ant.x < 1 || ant.x > this.W - 1 || ant.y < 1 || ant.y > this.H - 1) forceDetach = true;

        const detachChance = ant.timer > 900 ? 0.00015 : 0.00005;
        if (forceDetach || r() < detachChance) {
          ant.state = 0;
          ant.timer = -35;
          const a = r() * Math.PI * 2;
          ant.vx = Math.cos(a) * ant.speed;
          ant.vy = Math.sin(a) * ant.speed;
          if (forceDetach) {
            const dx = this.body.x - ant.x, dy = this.body.y - ant.y;
            const d = Math.hypot(dx, dy) || 1;
            ant.x += (dx / d) * 12;
            ant.y += (dy / d) * 12;
          }
        }
        continue;
      }

      // ---- STATE 2: SCOUT / TRAIL-LAYER (green, lays & refreshes obstacle-aware SD pheromone!) ----
      if (ant.state === 2) {
        ant.timer++;
        let heading = Math.atan2(ant.vy, ant.vx);
        // Half the time scouts explore outward (spreading nest distance wave); if carrying fresh body info, head to nest
        if (ant.dBody < 8.0) {
          const [sx, sy] = readSmell(ant.x, ant.y);
          if (Math.hypot(sx, sy) > 0.05) {
            const toSmell = Math.atan2(sy, sx);
            let diff = toSmell - heading;
            while (diff > Math.PI) diff -= Math.PI * 2;
            while (diff < -Math.PI) diff += Math.PI * 2;
            heading += diff * 0.25;
          }
        }
        heading += (r() - 0.5) * this.cfg.wanderNoise * 0.9;
        ant.vx = Math.cos(heading) * ant.speed;
        ant.vy = Math.sin(heading) * ant.speed;
        ant.x += ant.vx;
        ant.y += ant.vy;
        this.antWallBounce(ant, walls);

        // Odometry is updated cleanly on cell transitions inside onAntStep(ant)
        const ndx = ant.x - this.nest.x, ndy = ant.y - this.nest.y;
        if (ndx * ndx + ndy * ndy < this.nest.r * this.nest.r) {
          ant.dNest = 0.0;
          ant.timer = 0;
          const outA = Math.PI + (r() - 0.5) * 1.4;
          ant.vx = Math.cos(outA) * ant.speed;
          ant.vy = Math.sin(outA) * ant.speed;
        }
        if (onAntStep) onAntStep(ant);

        // Switch back to wander/recruit after scouting or upon encountering the body
        if (ant.timer > 240 || (ant.timer > 40 && this.distToBody(ant.x, ant.y) < this.cfg.contactDist)) {
          ant.state = 0;
          ant.timer = 0;
        }
        continue;
      }

      // ---- STATE 0: WANDER / RECRUIT (blue, lays pheromone & follows -grad DB to body) ----
      ant.timer++;
      let heading = Math.atan2(ant.vy, ant.vx);
      if (ant.timer >= 0) {
        const [gx, gy] = readBodyGrad(ant.x, ant.y);
        if (Math.hypot(gx, gy) > 0.04) {
          const targetAngle = Math.atan2(gy, gx);
          let diff = targetAngle - heading;
          while (diff > Math.PI) diff -= Math.PI * 2;
          while (diff < -Math.PI) diff += Math.PI * 2;
          heading += diff * 0.60;
        }
      }
      heading += (r() - 0.5) * this.cfg.wanderNoise;
      ant.vx = Math.cos(heading) * ant.speed;
      ant.vy = Math.sin(heading) * ant.speed;

      const dist = this.distToBody(ant.x, ant.y);
      if (ant.timer >= 0 && dist < this.cfg.contactDist) {
        ant.dBody = 0.0;
        // ~20% become scouts to keep the passive-grid nest trail fresh across both barriers
        if (r() < 0.20) {
          ant.state = 2;
          ant.timer = 0;
          continue;
        }
        const [rawLx, rawLy] = this.worldToLocal(ant.x, ant.y);
        const [lx, ly] = this.snapLocalToBody(rawLx, rawLy);
        let crowded = false;
        for (let j = 0; j < this.ants.length; j++) {
          const other = this.ants[j];
          if (other.state === 1 || other.state === 3) {
            const dlx = other.attachLx - lx, dly = other.attachLy - ly;
            if (dlx * dlx + dly * dly < 16) {
              crowded = true;
              break;
            }
          }
        }
        if (!crowded) {
          ant.state = 1;
          ant.timer = 0;
          ant.attachLx = lx;
          ant.attachLy = ly;
          const [wx, wy] = this.localToWorld(lx, ly);
          ant.x = wx;
          ant.y = wy;
          continue;
        }
        const [gx, gy] = readBodyGrad(ant.x, ant.y);
        const gm = Math.hypot(gx, gy) || 1;
        const dir = (ant.timer & 1) ? 1 : -1;
        ant.vx = (-gy / gm * dir + (r() - 0.5) * 0.4) * ant.speed;
        ant.vy = (gx / gm * dir + (r() - 0.5) * 0.4) * ant.speed;
      }

      ant.x += ant.vx;
      ant.y += ant.vy;
      this.antWallBounce(ant, walls);

      const ndx = ant.x - this.nest.x, ndy = ant.y - this.nest.y;
      if (ndx * ndx + ndy * ndy < this.nest.r * this.nest.r) {
        ant.dNest = 0.0;
        ant.state = 2;
        ant.timer = 0;
      }
      if (onAntStep) onAntStep(ant);
    }

    this.updateBody();
  }

  stepMove(readForce, readBodyGrad, readSmell, readPain, onAntStep = null, substeps = this.cfg.physicsStepsPerMove) {
    for (let k = 0; k < substeps; k++) {
      this.stepPhysics(readForce, readBodyGrad, readSmell, readPain, onAntStep);
    }
    this.moves++;
    return {
      solved: this.solved,
      passedWall1: this.passedWall1,
      passedWall2: this.passedWall2,
      maxPenetration: this.maxPenetration,
      maxJump: this.maxJump,
    };
  }
}
