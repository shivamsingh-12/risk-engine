// Phase 37: the browser's plain statistics (static/engine.js, QreEngine.stats) on cases from stdin, for tests/test_ride_out.py
const E = require("../../qre/web/static/engine.js");
let input = "";
process.stdin.on("data", (d) => (input += d));
process.stdin.on("end", () => {
  const S = E.stats;
  const out = JSON.parse(input).map((c) => {
    const R = Float64Array.from(c.returns.flat()), T = c.returns.length, N = c.weights.length;
    const rp = S.portfolioReturns(R, T, N, Float64Array.from(c.weights));
    return { rp: Array.from(rp), ewma: Array.from(S.ewmaPath(rp)), fhs: S.filteredVaR(rp, c.confidence), growth: S.growth(rp) };
  });
  process.stdout.write(JSON.stringify(out));
});
