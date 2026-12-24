// Experiment 36: the WebAssembly module and its JavaScript copy in Node, on cases.bin (see bench_native.cpp)
const fs = require("fs");
const E = require("../../qre/web/static/engine.js");
(async () => {
  const buf = fs.readFileSync(process.argv[2]);
  const eng = await E.load();
  const out = [];
  let off = 0;
  while (off < buf.length) {
    const T = buf.readInt32LE(off), N = buf.readInt32LE(off + 4), h = buf.readInt32LE(off + 8), reps = buf.readInt32LE(off + 12);
    const c = buf.readDoubleLE(off + 16); off += 24;
    const R = new Float64Array(buf.buffer.slice(buf.byteOffset + off, buf.byteOffset + off + 8 * T * N)); off += 8 * T * N;
    const w = new Float64Array(buf.buffer.slice(buf.byteOffset + off, buf.byteOffset + off + 8 * N)); off += 8 * N;
    const res = {};
    for (const [name, s] of [["wasm", eng.bind(R, T, N)], ["js", E.jsBind(R, T, N)]]) {
      let r = null;
      const times = [];
      for (let k = 0; k < reps; k++) { const t0 = process.hrtime.bigint(); r = s.risk(w, c, h); times.push(Number(process.hrtime.bigint() - t0) / 1000); }
      times.sort((a, b) => a - b);
      res[name] = { kind: s.kind, var: r.var, es: r.es, vol: r.vol, worst: r.worst, tail_days: r.tailDays, contrib: Array.from(r.contrib), us: times[times.length >> 1] };
    }
    out.push(res);
  }
  process.stdout.write(JSON.stringify(out));
})();
