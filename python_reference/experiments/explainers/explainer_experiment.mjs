// Experiment 41 (Phase 36): do the playable explainers show the true numbers, run smoothly, work for everyone, and
// read plainly?
//
//   python -m qre.web --demo --port 8000 &
//   npm install --no-save playwright@1.63.0 axe-core@4.14.1 && npx playwright install chromium
//   node explainer_experiment.mjs http://localhost:8000
//
// 1. Fidelity. (a) The histogram explainer's line, at 90 to 99.5%, against a plain sort-and-interpolate quantile of the
//    same daily returns written independently here. (b) The futures explainer's resampled paths (2,000 in the first
//    version, 20,000 now) against 200,000, for 1 to 60 days ahead at 95 and 99%.
//    (c) The crisis replay's last value and deepest fall against the engine's stress result.
// 2. Smoothness. Frame-to-frame times while the days drop in, and the time from moving a slider to the new sentence.
// 3. Everyone. axe-core on each open explainer in light and dark; each slider moved with the keyboard alone; with
//    reduced motion, no animation (the finished picture at once).
// 4. Plain words. Flesch-Kincaid grade of every card's plain-words layer, against its formula layer.
// Results go to results/*.csv.
import { chromium } from "playwright";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

const URL0 = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "") + "/";
const HERE = new URL(".", import.meta.url).pathname;
mkdirSync(HERE + "results", { recursive: true });
const csv = (name, rows) => writeFileSync(HERE + "results/" + name, rows.map((r) => r.join(",")).join("\n") + "\n");
const AXE = readFileSync(new URL("node_modules/axe-core/axe.min.js", "file://" + process.cwd() + "/").pathname, "utf8");

const browser = await chromium.launch();
async function story(opts = {}) {
  const ctx = await browser.newContext({ viewport: { width: 1200, height: 1300 }, bypassCSP: true, ...opts });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(URL0);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  return { ctx, page, errors };
}
const quantile = (xs, q) => {                       // independent of the kernel: full sort, numpy's linear rule
  const s = [...xs].sort((a, b) => a - b), h = (s.length - 1) * q, lo = Math.floor(h), hi = Math.min(lo + 1, s.length - 1);
  return s[lo] + (h - lo) * (s[hi] - s[lo]);
};

// ------------------------------------------------------------------ 1. fidelity
const { ctx, page, errors } = await story();
const ex = await page.evaluate(async () => {
  const ex = (await (await fetch("/api/examples")).json())[0];
  const body = { holdings: ex.holdings, source: ex.source, models: "all", value: 100000 };
  const r = await (await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
  const s = await (await fetch("/api/stress", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
  const eng = await QreEngine.load();
  const ret = r.analytics.series.returns;
  const b = eng.bind(Float64Array.from(ret), ret.length, 1);
  const lines = [];
  for (let c = 0.9; c <= 0.9951; c += 0.005) lines.push({ c: +c.toFixed(3), v: b.risk(Float64Array.of(1), +c.toFixed(3), 1).var });
  return { returns: ret, lines, kind: eng.kind, scen: s.scenarios.filter((x) => x.available) };
});
const fid = [["confidence", "explainer_line", "independent_quantile", "absolute_difference"]];
let worstLine = 0;
for (const { c, v } of ex.lines) {
  const q = -quantile(ex.returns, 1 - c);
  worstLine = Math.max(worstLine, Math.abs(v - q));
  fid.push([c, v.toFixed(12), q.toFixed(12), Math.abs(v - q).toExponential(1)]);
}
csv("fidelity_histogram.csv", fid);
console.log(`1a. histogram line (${ex.kind}) against an independent quantile: largest difference ${worstLine.toExponential(1)}`);

function seeded(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }
function fanCut(returns, n, h, c, seed) {
  const rnd = seeded(seed), ends = new Float64Array(n);
  for (let p = 0; p < n; p++) { let v = 1; for (let d = 0; d < h; d++) v *= 1 + returns[Math.floor(rnd() * returns.length)]; ends[p] = v; }
  ends.sort();
  return 1 - ends[Math.floor((1 - c) * n)];
}
const fan = [["days_ahead", "confidence", "loss_200000_paths", "error_2000_paths", "seed_spread_2000", "error_20000_paths", "seed_spread_20000"]];
for (const h of [1, 5, 20, 60]) {
  for (const c of [0.95, 0.99]) {
    const big = fanCut(ex.returns, 200000, h, c, 7);
    const row = [h, c, big.toFixed(5)];
    for (const n of [2000, 20000]) {
      const mine = fanCut(ex.returns, n, h, c, 36);
      const seeds = Array.from({ length: 20 }, (_, k) => fanCut(ex.returns, n, h, c, 100 + k));
      const m = seeds.reduce((a, x) => a + x, 0) / seeds.length;
      const sd = Math.sqrt(seeds.reduce((a, x) => a + (x - m) ** 2, 0) / (seeds.length - 1));
      row.push(Math.abs(mine / big - 1).toFixed(3), (sd / big).toFixed(3));
    }
    fan.push(row);
  }
}
csv("fidelity_fan.csv", fan);
console.log("1b. futures vs 200,000 paths (2,000 / 20,000):", fan.slice(1).map((r) => `${r[0]}d@${r[1]} ${(100 * r[3]).toFixed(1)}%/${(100 * r[5]).toFixed(1)}%`).join(", "));

const cr = [["scenario", "days", "replay_last_value_minus_1", "engine_total_return", "replay_deepest_fall", "engine_max_drawdown"]];
let worstCrisis = 0;
for (const s of ex.scen) {
  let peak = -Infinity, dd = 0;
  for (const v of s.value) { peak = Math.max(peak, v); dd = Math.max(dd, 1 - v / peak); }
  const end = s.value[s.value.length - 1] - 1;
  worstCrisis = Math.max(worstCrisis, Math.abs(end - s.total_return), Math.abs(dd - s.max_drawdown));
  cr.push([`"${s.name}"`, s.value.length, end.toFixed(12), s.total_return.toFixed(12), dd.toFixed(12), s.max_drawdown.toFixed(12)]);
}
csv("fidelity_crisis.csv", cr);
console.log(`1c. crisis replay vs engine: largest difference ${worstCrisis.toExponential(1)} over ${ex.scen.length} crises`);

// ------------------------------------------------------------------ 2. smoothness
await page.getByRole("button", { name: "▸ Play with it" }).click();
const frames = await page.evaluate(async () => {
  const t = [];
  let last = performance.now();
  await new Promise((res) => {
    const tick = (now) => { t.push(now - last); last = now; if (!/Dropping in/.test(document.querySelector(".play").textContent) && t.length > 5) res(); else requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });
  return t.slice(1);
});
frames.sort((a, b) => a - b);
const slider = await page.evaluate(async () => {
  const input = document.querySelector(".play input[type=range]"), text = document.querySelector(".play p[aria-live]");
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
  const times = [];
  for (let k = 0; k < 40; k++) {
    const before = text.textContent, t0 = performance.now();
    setter.call(input, String(0.9 + 0.005 * ((k * 7) % 20)));
    input.dispatchEvent(new Event("input", { bubbles: true }));
    await new Promise((r) => requestAnimationFrame(() => r()));
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  return { median: times[20], p95: times[38] };
});
await page.getByRole("tab", { name: "When it's worse than that" }).click();
const fanOpen = await page.evaluate(async () => {
  const btn = [...document.querySelectorAll("button.playbtn")][0];
  const t0 = performance.now();
  btn.click();
  await new Promise((r) => { const f = () => (document.querySelector(".play polyline") ? r() : requestAnimationFrame(f)); f(); });
  return performance.now() - t0;
});
csv("smoothness.csv", [["frames", "frame_median_ms", "frame_p95_ms", "frame_max_ms", "slider_to_frame_median_ms", "slider_to_frame_p95_ms",
  "futures_open_ms_20000_paths"],
  [frames.length, frames[frames.length >> 1].toFixed(1), frames[Math.floor(frames.length * 0.95)].toFixed(1), frames[frames.length - 1].toFixed(1),
   slider.median.toFixed(1), slider.p95.toFixed(1), fanOpen.toFixed(0)]]);
console.log(`   futures explainer opens in ${fanOpen.toFixed(0)} ms (20,000 paths)`);
console.log(`2. ${frames.length} frames: median ${frames[frames.length >> 1].toFixed(1)} ms, 95th ${frames[Math.floor(frames.length * 0.95)].toFixed(1)} ms; slider → frame ${slider.median.toFixed(1)} ms`);
await ctx.close();

// ------------------------------------------------------------------ 3. everyone
const acc = [["explainer", "theme", "axe_violations", "keyboard_changes_value", "reduced_motion_finished_at_once"]];
const CARDS = [["Your bad day", "histogram"], ["When it's worse than that", "futures"], ["If a past crisis happened again", "crisis"]];
for (const scheme of ["light", "dark"]) {
  const s = await story({ colorScheme: scheme, reducedMotion: "reduce" });
  for (const [tab, name] of CARDS) {
    if (tab !== "Your bad day") await s.page.getByRole("tab", { name: tab }).click();
    await s.page.getByRole("button", { name: "▸ Play with it" }).click();
    const finished = await s.page.evaluate(() => !/Dropping in/.test(document.querySelector(".play").textContent));
    await s.page.addScriptTag({ content: AXE });
    const v = await s.page.evaluate(async () => (await axe.run(document.querySelector(".play"))).violations.map((x) => x.id));
    const input = s.page.locator(".play input[type=range]");
    const before = await s.page.locator(".play p[aria-live]").innerText();
    await input.focus();
    await s.page.keyboard.press(name === "crisis" ? "Home" : "ArrowLeft");
    await s.page.keyboard.press(name === "crisis" ? "ArrowRight" : "ArrowLeft");
    const after = await s.page.locator(".play p[aria-live]").innerText();
    acc.push([name, scheme, v.length ? `"${v.join(" ")}"` : 0, before !== after, finished]);
    await s.page.getByRole("button", { name: "Hide" }).click();
  }
  if (s.errors.length) console.log("page errors:", s.errors);
  await s.ctx.close();
}
csv("everyone.csv", acc);
console.log("3.", acc.slice(1).map((r) => `${r[0]}/${r[1]}: axe ${r[2]}, keys ${r[3]}, still ${r[4]}`).join("; "));

// ------------------------------------------------------------------ 4. plain words
const s4 = await story();
await s4.page.getByRole("button", { name: "Settings" }).click();
await s4.page.getByRole("radio", { name: /Everything/ }).click();
await s4.page.getByRole("button", { name: "Close" }).click();
const layers = [];
const total = await s4.page.locator(".dots button, [role=tab]").count();
for (let k = 0; k < total; k++) {
  const tabs = s4.page.getByRole("tab");
  if (k >= await tabs.count()) break;
  await tabs.nth(k).click();
  const how = s4.page.locator("section.how");
  if (!(await how.count())) continue;
  const title = await s4.page.locator(".card h2").innerText();
  const plain = await how.locator("p").first().innerText();
  let formula = "";
  if (await s4.page.getByRole("radio", { name: "The formula" }).count()) {
    await s4.page.getByRole("radio", { name: "The formula" }).click();
    formula = await how.locator("pre").innerText();
    await s4.page.getByRole("radio", { name: "In plain words" }).click();
  }
  layers.push({ title, plain, formula });
}
await s4.ctx.close();
function syllables(w) {
  w = w.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return 0;
  if (w.length <= 3) return 1;
  w = w.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").replace(/^y/, "");
  const m = w.match(/[aeiouy]{1,2}/g);
  return Math.max(1, m ? m.length : 1);
}
function grade(text) {
  const sentences = Math.max(1, (text.match(/[.!?](\s|$)/g) || []).length + (text.match(/\n/g) || []).length);
  const words = text.split(/\s+/).filter((w) => /[A-Za-z]/.test(w));
  const syl = words.reduce((a, w) => a + syllables(w), 0);
  return 0.39 * (words.length / sentences) + 11.8 * (syl / Math.max(1, words.length)) - 15.59;
}
const read = [["card", "plain_words", "plain_grade", "formula_words", "formula_grade"]];
for (const l of layers) {
  read.push([`"${l.title.replace(/"/g, "")}"`, l.plain.split(/\s+/).length, grade(l.plain).toFixed(1),
             l.formula ? l.formula.split(/\s+/).length : "", l.formula ? grade(l.formula).toFixed(1) : ""]);
}
const g = layers.map((l) => grade(l.plain));
read.push(["\"all cards\"", "", (g.reduce((a, x) => a + x, 0) / g.length).toFixed(1), "", ""]);
csv("plain_words.csv", read);
console.log(`4. plain-words grade: mean ${(g.reduce((a, x) => a + x, 0) / g.length).toFixed(1)} over ${g.length} cards`);
await browser.close();
