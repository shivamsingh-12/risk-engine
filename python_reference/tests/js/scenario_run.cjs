// Phase 31: run the browser engine (WebAssembly and its JavaScript copy) on cases from stdin, for tests/test_scenario.py
const E = require("../../qre/web/static/engine.js");
let input = "";
process.stdin.on("data", (d) => (input += d));
process.stdin.on("end", async () => {
  const eng = await E.load();
  const out = [];
  for (const c of JSON.parse(input)) {
    const R = Float64Array.from(c.returns.flat());
    const res = {};
    for (const [name, s] of [["wasm", eng.bind(R, c.returns.length, c.weights.length)], ["js", E.jsBind(R, c.returns.length, c.weights.length)]]) {
      const r = s.risk(Float64Array.from(c.weights), c.confidence, c.horizon);
      res[name] = { kind: s.kind, var: r.var, es: r.es, vol: r.vol, worst: r.worst, worst_day: r.worstDay, tail_days: r.tailDays,
                    contrib: Array.from(r.contrib), window: s.windowLoss(Float64Array.from(c.weights), c.window[0], c.window[1]) };
    }
    out.push(res);
  }
  process.stdout.write(JSON.stringify(out));
});
