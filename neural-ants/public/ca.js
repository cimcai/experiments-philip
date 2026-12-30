// Sparse ant-only float32 Neural Cellular Automaton runtime for a PASSIVE grid.
// Exact 3-layer residual ReLU architecture:
//   conv3x3 (C -> H1) + ReLU  ->  1x1 (H1 -> H2) + ReLU  ->  1x1 (H2 -> C-1), added to channels 1..C-1.
//
// Crucially: stepCells(state, cellIndices) evaluates the 3x3 network ONLY at the grid cells
// currently occupied by ants. Empty cells NEVER execute the neural network!

export class CA {
  constructor(meta, wbuf) {
    this.meta = meta;
    this.NY = meta.NY;
    this.NX = meta.NX;
    this.C = meta.C;
    this.H1 = meta.H1;
    this.H2 = meta.H2;
    this.NN = this.NY * this.NX;
    this.CH = Object.fromEntries(meta.names.map((name, idx) => [name, idx]));

    const T = {};
    for (const [nm, t] of Object.entries(meta.tensors)) {
      const size = t.shape.reduce((a, b) => a * b, 1);
      T[nm] = wbuf.subarray(t.offset, t.offset + size);
    }
    this.b1 = T.b1;
    this.b2 = T.b2;
    this.b3 = T.b3;

    // Layer 1 CSR per unit i (with precomputed planar offset dy*NX + dx for ultra-fast single-cell eval)
    const ptr1 = new Int32Array(this.H1 + 1);
    const dy1 = [], dx1 = [], ch1 = [], w1 = [];
    for (let i = 0; i < this.H1; i++) {
      ptr1[i] = w1.length;
      for (let ky = 0; ky < 3; ky++) {
        for (let kx = 0; kx < 3; kx++) {
          for (let c = 0; c < this.C; c++) {
            const w = T.W1[((ky * 3 + kx) * this.C + c) * this.H1 + i];
            if (w !== 0) {
              dy1.push(ky - 1);
              dx1.push(kx - 1);
              ch1.push(c);
              w1.push(w);
            }
          }
        }
      }
    }
    ptr1[this.H1] = w1.length;
    this.ptr1 = ptr1;
    this.dy1 = Int32Array.from(dy1);
    this.dx1 = Int32Array.from(dx1);
    this.ch1 = Int32Array.from(ch1);
    this.w1 = Float32Array.from(w1);

    // Layer 2 CSR per unit j
    const ptr2 = new Int32Array(this.H2 + 1);
    const idx2 = [], val2 = [];
    for (let j = 0; j < this.H2; j++) {
      ptr2[j] = idx2.length;
      for (let i = 0; i < this.H1; i++) {
        const w = T.W2[i * this.H2 + j];
        if (w !== 0) {
          idx2.push(i);
          val2.push(w);
        }
      }
    }
    ptr2[this.H2] = idx2.length;
    this.ptr2 = ptr2;
    this.idx2 = Int32Array.from(idx2);
    this.val2 = Float32Array.from(val2);

    // Layer 3 CSR per output channel c (writing ch c+1)
    const outC = this.C - 1;
    const ptr3 = new Int32Array(outC + 1);
    const idx3 = [], val3 = [];
    for (let c = 0; c < outC; c++) {
      ptr3[c] = idx3.length;
      for (let j = 0; j < this.H2; j++) {
        const w = T.W3[j * outC + c];
        if (w !== 0) {
          idx3.push(j);
          val3.push(w);
        }
      }
    }
    ptr3[outC] = idx3.length;
    this.ptr3 = ptr3;
    this.idx3 = Int32Array.from(idx3);
    this.val3 = Float32Array.from(val3);

    // Per-cell scratch buffers + synchronous delta buffer for active ant cells
    this.h1 = new Float32Array(this.H1);
    this.h2 = new Float32Array(this.H2);
    this._deltaBuf = new Float32Array(this.NN * outC);

    this.nonzeros =
      w1.length + idx2.length + idx3.length +
      [this.b1, this.b2, this.b3].reduce((a, b) => a + b.filter(v => v !== 0).length, 0);
  }

  plane(state, ch) {
    return state.subarray(ch * this.NN, (ch + 1) * this.NN);
  }

  // Synchronously run the exact 3x3 local Neural CA ONLY on the given list of ant-occupied cells!
  // Empty cells are NEVER read as targets and NEVER written.
  stepCells(state, cellIndices, count = cellIndices.length) {
    if (count === 0) return;
    const {
      NY, NX, C, H1, H2, NN,
      ptr1, dy1, dx1, ch1, w1, b1,
      ptr2, idx2, val2, b2,
      ptr3, idx3, val3, b3,
      h1, h2, _deltaBuf,
    } = this;
    const outC = C - 1;

    // Pass 1: evaluate 3x3 -> 1x1 -> 1x1 at each occupied ant cell, storing residual deltas
    for (let n = 0; n < count; n++) {
      const k = cellIndices[n];
      const y = (k / NX) | 0;
      const x = k - y * NX;

      // Layer 1 (3x3 local neighborhood around ant's cell + ReLU)
      for (let i = 0; i < H1; i++) {
        let acc = b1[i];
        const p0 = ptr1[i], p1 = ptr1[i + 1];
        for (let t = p0; t < p1; t++) {
          const ny = y + dy1[t];
          const nx = x + dx1[t];
          if (ny >= 0 && ny < NY && nx >= 0 && nx < NX) {
            acc += w1[t] * state[ch1[t] * NN + ny * NX + nx];
          }
        }
        h1[i] = acc > 0 ? acc : 0;
      }

      // Layer 2 (1x1 + ReLU)
      for (let j = 0; j < H2; j++) {
        let acc = b2[j];
        const p0 = ptr2[j], p1 = ptr2[j + 1];
        for (let m = p0; m < p1; m++) {
          acc += val2[m] * h1[idx2[m]];
        }
        h2[j] = acc > 0 ? acc : 0;
      }

      // Layer 3 (1x1 residual delta)
      const dOff = n * outC;
      for (let c = 0; c < outC; c++) {
        let acc = b3[c];
        const p0 = ptr3[c], p1 = ptr3[c + 1];
        for (let m = p0; m < p1; m++) {
          acc += val3[m] * h2[idx3[m]];
        }
        _deltaBuf[dOff + c] = acc;
      }
    }

    // Pass 2: synchronously commit residual updates ONLY to the ant-occupied cells
    for (let n = 0; n < count; n++) {
      const k = cellIndices[n];
      const dOff = n * outC;
      for (let c = 0; c < outC; c++) {
        state[(c + 1) * NN + k] += _deltaBuf[dOff + c];
      }
    }
  }
}
