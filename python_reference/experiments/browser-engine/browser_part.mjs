// Experiment 36, the browser part: node browser_part.mjs URL speed '[[days, holdings], ...]'  |  URL drag '[]'
// speed: random returns of each size, timed in Chromium (WebAssembly and JavaScript; median of 11 batches of 200)
// drag:  the "Try a different mix" card; 100 slider positions, each timed from the input to the new number on screen
import { chromium } from "playwright";

const [url, mode, gridJson] = process.argv.slice(2);
const browser = await chromium.launch();
const page = await (await browser.newContext({ viewport: { width: 1200, height: 950 }, reducedMotion: "reduce" })).newPage();
await page.goto(url);
let out = {};
if (mode === "speed") {
  out = await page.evaluate(async (grid) => {
    const eng = await QreEngine.load();
    const res = {};
    let seed = 36;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5) * 0.04;
    for (const [T, N] of grid) {
      const R = new Float64Array(T * N).map(rnd);
      const w = new Float64Array(N).fill(1 / N);
      const r = {};
      for (const [name, s] of [["wasm", eng.bind(R, T, N)], ["js", QreEngine.jsBind(R, T, N)]]) {
        //the page's clock is coarsened (to 0.1 ms) against timing attacks: time 11 batches of 200 calls, keep the median
        const t = [];
        for (let b = 0; b < 11; b++) { const t0 = performance.now(); for (let k = 0; k < 200; k++) s.risk(w, 0.99, 1); t.push((performance.now() - t0) * 1000 / 200); }
        t.sort((a, b) => a - b);
        r[name] = t[5];
      }
      res[`${T}x${N}`] = r;
    }
    return res;
  }, JSON.parse(gridJson));
} else {
  const t0 = Date.now();
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: "Try a different mix" }).click();
  await page.locator(".wi-big").waitFor({ timeout: 30000 });
  const ready = Date.now() - t0;
  const wasm = await page.evaluate(async () => {
    const t0 = performance.now();
    const b = await (await fetch("engine/qre.wasm", { cache: "no-store" })).arrayBuffer();
    await WebAssembly.instantiate(b, {});
    return { bytes: b.byteLength, ms: performance.now() - t0 };
  });
  // each step: set the slider, then wait for the number on screen to change, timed inside the page
  const steps = await page.evaluate(async () => {
    const input = document.getElementById("wi-0"), big = document.querySelector(".wi-big");
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
    const times = [];
    let changed = 0;
    for (let k = 0; k < 100; k++) {
      const before = big.textContent;
      const t0 = performance.now();
      setter.call(input, String((k * 37) % 101));
      input.dispatchEvent(new Event("input", { bubbles: true }));
      await new Promise((r) => requestAnimationFrame(() => r()));
      times.push(performance.now() - t0);
      if (big.textContent !== before) changed++;
    }
    times.sort((a, b) => a - b);
    return { median_ms: times[50], p95_ms: times[95], max_ms: times[99], changed };
  });
  out = { wasm_bytes: wasm.bytes, wasm_fetch_compile_ms: +wasm.ms.toFixed(1), card_ready_ms_after_click: ready,
          drag_steps: 100, number_changed_steps: steps.changed, input_to_next_frame_median_ms: +steps.median_ms.toFixed(1),
          input_to_next_frame_p95_ms: +steps.p95_ms.toFixed(1), input_to_next_frame_max_ms: +steps.max_ms.toFixed(1) };
}
await browser.close();
process.stdout.write(JSON.stringify(out));
