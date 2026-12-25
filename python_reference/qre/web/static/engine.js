// Phase 31: the scenario engine in the browser. The C++ kernel (cpp/include/qre/kernel/scenario.hpp), compiled to
// WebAssembly (engine/qre.wasm, built by cpp/wasm/build.sh), recomputes a portfolio's risk from its daily returns on
// the visitor's device, fast enough to follow a slider. A plain JavaScript copy of the same algorithm is the
// fallback when WebAssembly is unavailable, and the yardstick in Experiment 36.
//
//   const eng = await QreEngine.load();                 // fetches and compiles qre.wasm once
//   const s = eng.bind(returnsFloat64, T, N);            // copies the returns in once
//   s.risk(weights, confidence, horizonDays)            // -> { var, es, vol, worst, worstDay, tailDays, contrib }
//   s.windowLoss(weights, start, end)                   // buy-and-hold loss over rows [start, end]
// Classic script: in a browser it sets window.QreEngine; in Node it is module.exports.
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ the same algorithm in JavaScript
  function select(a, n, k) {                      // k-th smallest, rearranging a (as detail::select)
    let lo = 0, hi = n - 1;
    while (lo < hi) {
      const mid = lo + ((hi - lo) >> 1);
      let t;
      if (a[mid] < a[lo]) { t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
      if (a[hi] < a[lo]) { t = a[hi]; a[hi] = a[lo]; a[lo] = t; }
      if (a[hi] < a[mid]) { t = a[hi]; a[hi] = a[mid]; a[mid] = t; }
      const pivot = a[mid];
      let i = lo, j = hi;
      while (i <= j) {
        while (a[i] < pivot) i++;
        while (pivot < a[j]) j--;
        if (i <= j) { t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
      }
      if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
  }

  function jsBind(R, T, N) {
    const losses = new Float64Array(T), scratch = new Float64Array(T);
    return {
      kind: "javascript",
      risk(w, confidence, horizon) {
        for (let t = 0, o = 0; t < T; t++, o += N) { let s = 0; for (let i = 0; i < N; i++) s += -(R[o + i] * w[i]); losses[t] = s; }
        scratch.set(losses);
        const h = (T - 1) * confidence, lo = Math.floor(h);
        const a = select(scratch, T, lo);
        let b = a;
        if (lo + 1 < T) { b = scratch[lo + 1]; for (let t = lo + 2; t < T; t++) if (scratch[t] < b) b = scratch[t]; }
        const v = a + (h - lo) * (b - a);
        const contrib = new Float64Array(N);
        let sum = 0, tail = 0, mean = 0, worst = losses[0], worstDay = 0;
        for (let t = 0; t < T; t++) {
          const l = losses[t];
          mean += l;
          if (l > worst) { worst = l; worstDay = t; }
          if (l >= v) { sum += l; tail++; const o = t * N; for (let i = 0; i < N; i++) contrib[i] += -(R[o + i] * w[i]); }
        }
        mean /= T;
        let ss = 0;
        for (let t = 0; t < T; t++) { const d = losses[t] - mean; ss += d * d; }
        const sc = Math.sqrt(horizon);
        for (let i = 0; i < N; i++) contrib[i] = contrib[i] / tail * sc;
        return { var: v * sc, es: sum / tail * sc, vol: Math.sqrt(ss / (T - 1) * 252), worst, worstDay, tailDays: tail, contrib };
      },
      windowLoss(w, start, end) {
        let s = 0;
        for (let i = 0; i < N; i++) { let g = 1; for (let t = start; t <= end; t++) g *= 1 + R[t * N + i]; s += w[i] * (g - 1); }
        return -s;
      },
    };
  }

  // ------------------------------------------------------------------ the WebAssembly module
  const STATUS = ["ok", "too few days", "confidence must be between 0 and 1", "horizon must be at least 1 day",
                  "window outside the data", "too much data for the browser engine"];

  function wasmBind(ex, R, T, N) {
    const cap = ex.qre_capacity();
    if (T * N + 2 * T + 2 * N + 8 > cap) return null;          // too large: the caller falls back to JavaScript
    const base = ex.qre_arena() / 8;
    const heap = () => new Float64Array(ex.memory.buffer);     // the memory is fixed-size, but stay safe
    heap().set(R.subarray(0, T * N), base);
    const wAt = base + T * N, outAt = wAt + N + T + T + N;
    return {
      kind: "webassembly",
      risk(w, confidence, horizon) {
        const m = heap();
        m.set(w, wAt);
        const st = ex.qre_scenario(T, N, confidence, horizon);
        if (st) throw new Error(STATUS[st] || "engine error " + st);
        const o = m.subarray(outAt, outAt + 6);
        return { var: o[0], es: o[1], vol: o[2], worst: o[3], worstDay: o[4], tailDays: o[5],
                 contrib: m.slice(outAt - N, outAt) };
      },
      windowLoss(w, start, end) {
        const m = heap();
        m.set(w, wAt);
        const st = ex.qre_window_loss(T, N, start, end);
        if (st) throw new Error(STATUS[st] || "engine error " + st);
        return m[wAt + N];
      },
    };
  }

  async function load(url) {
    let ex = null;
    try {
      if (typeof WebAssembly === "object") {
        let bytes;
        if (typeof window === "undefined") bytes = require("fs").readFileSync(url || require("path").join(__dirname, "engine", "qre.wasm"));
        else bytes = await (await fetch(url || "engine/qre.wasm")).arrayBuffer();
        ex = (await WebAssembly.instantiate(bytes, {})).instance.exports;
      }
    } catch (e) { ex = null; }
    return {
      kind: ex ? "webassembly" : "javascript",
      bind(R, T, N) { return (ex && wasmBind(ex, R, T, N)) || jsBind(R, T, N); },
      bindJS: jsBind,
    };
  }

  // the server sends float32 little-endian row-major returns in base64
  function decodeReturns(b64, rows, cols) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const f32 = new Float32Array(bytes.buffer, 0, rows * cols);
    return Float64Array.from(f32);
  }

  // Phase 37: plain statistics on a portfolio's daily returns, for the comfort slider and the watch list. Checked
  // against qre/risk/ewma.py and qre/risk/var_es.py by tests/test_ride_out.py.
  function portfolioReturns(R, T, N, w) {
    const out = new Float64Array(T);
    for (let t = 0; t < T; t++) { let x = 0; for (let j = 0; j < N; j++) x += R[t * N + j] * w[j]; out[t] = x; }
    return out;
  }
  // EWMA volatility forecasts s_0..s_n (lambda 0.94, started at the mean square), as ewma_vol_path
  function ewmaPath(r, lam = 0.94) {
    let s2 = 0;
    for (let i = 0; i < r.length; i++) s2 += r[i] * r[i];
    s2 /= r.length;
    const path = new Float64Array(r.length + 1);
    path[0] = Math.sqrt(s2);
    for (let i = 0; i < r.length; i++) { s2 = lam * s2 + (1 - lam) * r[i] * r[i]; path[i + 1] = Math.sqrt(s2); }
    return path;
  }
  // filtered historical simulation (past days rescaled to today's EWMA volatility), as fhs_var_es: VaR is the
  // linearly interpolated quantile of the losses, ES the mean of the losses at or past it
  function filteredVaR(r, c) {
    const s = ewmaPath(r), n = r.length, loss = new Float64Array(n);
    for (let t = 0; t < n; t++) loss[t] = -(r[t] / s[t]) * s[n];
    loss.sort();
    const h = (n - 1) * c, lo = Math.floor(h);
    const v = loss[lo] + (h - lo) * (loss[Math.min(lo + 1, n - 1)] - loss[lo]);
    let sum = 0, k = 0;
    for (let t = 0; t < n; t++) if (loss[t] >= v) { sum += loss[t]; k++; }
    return { var: v, es: k ? sum / k : v };
  }
  // compound annual growth and the deepest fall of the value path
  function growth(r) {
    let v = 1, peak = 1, dd = 0;
    for (let i = 0; i < r.length; i++) { v *= 1 + r[i]; if (v > peak) peak = v; else dd = Math.max(dd, 1 - v / peak); }
    return { annual: Math.pow(v, 252 / r.length) - 1, fall: dd };
  }

  const api = { load, decodeReturns, jsBind, stats: { portfolioReturns, ewmaPath, filteredVaR, growth } };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.QreEngine = api;
})(typeof window !== "undefined" ? window : this);
