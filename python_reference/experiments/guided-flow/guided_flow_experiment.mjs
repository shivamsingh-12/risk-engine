// Experiment 33 (Phase 28): does telling the results as a story show less at once, in plainer words, without
// leaving anything out?
//
//   python -m qre.web --demo --port 8000 &
//   npm install --no-save playwright@1.63.0 axe-core@4.14.1 && npx playwright install chromium
//   node guided_flow_experiment.mjs http://localhost:8000
//
// For each of the demo's five presets, on a laptop (1440 x 900) and a phone (390 x 844), it goes through the guided
// flow (preset, the default settings, every story card) and then opens the full view (the Phase 24 page, Simple
// mode) for the same result. Measured on every screen: visible words, numbers and technical terms, whether it fits
// one screen, the reading grade of its sentences, and accessibility problems (axe-core). Also: whether every dollar
// figure in the full view's plain-English summary is told somewhere in the story. Results go to results/*.csv.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import { chromium } from "playwright";

const require = createRequire(import.meta.url);
const AXE = require("fs").readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
const URL0 = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "") + "/";
const HERE = new URL(".", import.meta.url).pathname;

// the same 35 terms as Experiment 29
const TERMS = ["VaR", "Expected Shortfall", "ES", "volatility", "drawdown", "Diversification ratio", "correlation", "breach",
  "Kupiec", "Clustering p", "Basel", "Z2", "EWMA", "GARCH", "FHS-GARCH", "GARCH-t", "Filtered historical", "Parametric",
  "Conditional EVT", "beta", "proxied", "P&L", "Turnover", "Ledoit-Wolf", "persistence", "Half-life", "kurtosis", "latency",
  "tick", "Reverse stress test", "short position", "gross exposure", "10-day", "Confidence levels", "weights"];
const DEVICES = { laptop: { width: 1440, height: 900 }, phone: { width: 390, height: 844 } };

// Flesch-Kincaid grade with a vowel-group syllable count (an estimate; the same estimate for both pages)
function syllables(w) {
  w = w.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return 0;
  if (w.length <= 3) return 1;
  w = w.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").replace(/^y/, "");
  const m = w.match(/[aeiouy]{1,2}/g);
  return Math.max(1, m ? m.length : 1);
}
function grade(text) {
  const sentences = text.split(/(?<=[.!?:;])\s+/).filter((s) => /[a-z]/i.test(s));
  const words = text.split(/\s+/).filter((w) => /[a-z]/i.test(w));
  if (!sentences.length || !words.length) return null;
  const syl = words.reduce((a, w) => a + syllables(w), 0);
  return 0.39 * (words.length / sentences.length) + 11.8 * (syl / words.length) - 15.59;
}
const count = (text) => ({
  words: text.split(/\s+/).filter((w) => /[a-z]/i.test(w)).length,
  numbers: (text.match(/[−-]?\$?\d[\d,.]*%?/g) || []).length,
  terms: TERMS.filter((t) => new RegExp(`(^|[^A-Za-z])${t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^A-Za-z]|$)`, "i").test(text)),
});

// text visible inside the viewport (what one screen shows)
async function screenText(page) {
  return page.evaluate(() => {
    const out = [];
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const n = walk.currentNode, el = n.parentElement;
      if (!n.textContent.trim() || !el || el.closest("header, .demobar")) continue;
      const st = getComputedStyle(el);
      if (st.visibility === "hidden" || st.display === "none") continue;
      const r = el.getBoundingClientRect();
      if (r.bottom > 0 && r.top < window.innerHeight && r.width > 0) out.push(n.textContent.trim());
    }
    return out.join(" ");
  });
}
async function axe(page) {
  if (!(await page.evaluate(() => !!window.axe))) await page.addScriptTag({ content: AXE });
  const v = await page.evaluate(async () => (await window.axe.run(document, { runOnly: ["wcag2a", "wcag2aa"] })).violations
    .filter((x) => x.impact === "serious" || x.impact === "critical").reduce((a, x) => a + x.nodes.length, 0));
  return v;
}

const browser = await chromium.launch();
const screens = [], coverage = [];
for (const [device, viewport] of Object.entries(DEVICES)) {
  const presets = await (async () => {
    const ctx = await browser.newContext({ viewport, bypassCSP: true, reducedMotion: "reduce" });
    const p = await ctx.newPage();
    await p.goto(URL0);
    await p.locator(".preset").first().waitFor({ timeout: 90000 });
    const names = await p.locator(".preset b").allInnerTexts();
    await ctx.close();
    return names;
  })();
  for (const [k, name] of presets.entries()) {
    const ctx = await browser.newContext({ viewport, bypassCSP: true, reducedMotion: "reduce" });
    const page = await ctx.newPage();
    await page.goto(URL0);
    await page.locator(".preset").nth(k).click();
    await page.getByRole("button", { name: "Show me →" }).click();
    await page.locator(".card").first().waitFor({ timeout: 120000 });
    const story = [];
    for (let i = 0; ; i++) {
      await page.waitForTimeout(150);
      const card = page.locator(".card").first();
      const title = await card.locator("h2").innerText();
      const box = await card.boundingBox();
      const all = await card.innerText();
      const para = await card.locator(".story-text").innerText();
      const c = count(await screenText(page));
      screens.push({ device, preset: name, view: "story", screen: `${i + 1}: ${title}`, words: c.words, numbers: c.numbers, terms: c.terms.length,
        term_list: c.terms.join(" / "), fits_one_screen: box.y + box.height <= viewport.height, grade: grade(para)?.toFixed(1) ?? "", axe_serious: await axe(page) });
      story.push(all);
      if (!(await page.getByRole("button", { name: "Next →" }).count())) break;
      await page.getByRole("button", { name: "Next →" }).click();
    }
    await page.getByRole("button", { name: "Explore everything →" }).click();
    const sum = page.getByRole("region", { name: "In plain terms" });
    await sum.waitFor({ timeout: 60000 });
    await page.getByText("would lose about", { exact: false }).waitFor({ timeout: 60000 });
    await page.waitForTimeout(500);
    await page.evaluate(() => window.scrollTo(0, 0));
    const c = count(await screenText(page));
    const sumText = await sum.locator("ul").innerText();
    const height = await page.evaluate(() => document.documentElement.scrollHeight);
    screens.push({ device, preset: name, view: "full view (Phase 24)", screen: `first screen of ${height} px`, words: c.words, numbers: c.numbers, terms: c.terms.length,
      term_list: c.terms.join(" / "), fits_one_screen: height <= viewport.height, grade: grade(sumText)?.toFixed(1) ?? "", axe_serious: await axe(page) });
    // every dollar figure of the summary, told somewhere in the story?
    const figures = [...new Set(sumText.match(/\$[\d,]+/g) || [])];
    const storyText = story.join(" ");
    const missing = figures.filter((f) => !storyText.includes(f));
    coverage.push({ device, preset: name, cards: story.length, summary_figures: figures.length, found_in_story: figures.length - missing.length, missing: missing.join(" ") });
    console.log(device, name, story.length, "cards; missing:", missing.join(" ") || "none");
    await ctx.close();
    await new Promise((r) => setTimeout(r, 5000));      // stay under the demo's rate limit (30 requests, then 1 every 2 s)
  }
}
await browser.close();

const csv = (rows) => [Object.keys(rows[0]).join(","), ...rows.map((r) => Object.values(r).map((v) => (/[,"]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(","))].join("\n") + "\n";
writeFileSync(HERE + "results/screens.csv", csv(screens));
writeFileSync(HERE + "results/coverage.csv", csv(coverage));
// summary per device and view
const agg = {};
for (const s of screens) {
  const key = `${s.device}|${s.view}`;
  (agg[key] ??= []).push(s);
}
const summary = Object.entries(agg).map(([key, rows]) => {
  const [device, view] = key.split("|");
  const mean = (f) => (rows.reduce((a, r) => a + Number(r[f]), 0) / rows.length).toFixed(1);
  const max = (f) => Math.max(...rows.map((r) => Number(r[f])));
  const g = rows.map((r) => Number(r.grade)).filter((x) => isFinite(x) && x > 0);
  return { device, view, screens: rows.length, words_mean: mean("words"), words_max: max("words"), numbers_mean: mean("numbers"), numbers_max: max("numbers"),
    terms_mean: mean("terms"), terms_max: max("terms"), fit_one_screen: `${rows.filter((r) => r.fits_one_screen).length}/${rows.length}`,
    grade_mean: g.length ? (g.reduce((a, x) => a + x, 0) / g.length).toFixed(1) : "", axe_serious: rows.reduce((a, r) => a + r.axe_serious, 0) };
});
writeFileSync(HERE + "results/summary.csv", csv(summary));
console.table(summary);
