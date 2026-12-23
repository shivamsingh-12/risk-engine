// Experiment 34 (Phase 29): does the pitch hold? "See how much your investments could lose on a bad day, and why, in
// under a minute."
//
//   python -m qre.web --demo --port 8000 &
//   npm install --no-save playwright@1.63.0 axe-core@4.14.1 && npx playwright install chromium
//   node pitch_check_experiment.mjs http://localhost:8000
//
// 1. Paths to the first number. A script plays a first-time visitor (a sample portfolio; their own 3 or 5 holdings,
//    found by company name; and a return visit) and records every click, keystroke, the words on the screens passed
//    through, and the server's waits. Time for a person is estimated with the Keystroke-Level Model (Card, Moran and
//    Newell): pointing 1.10 s, a click 0.10 s, a keystroke 0.28 s, a mental step 1.35 s before each action; reading
//    at 238 words a minute (Brysbaert 2019, silent reading of English non-fiction).
// 2. The three detail levels: cards and words per card.
// 3. Accessibility (axe-core, WCAG 2 A/AA, serious and critical) of every screen, light and dark, laptop and phone.
// 4. Remembering: settings and the last portfolio after a reload, and forgetting them.
// Results go to results/*.csv.
import { createRequire } from "node:module";
import { writeFileSync, readFileSync } from "node:fs";
import { chromium } from "playwright";

const require = createRequire(import.meta.url);
const AXE = readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
const URL0 = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "") + "/";
const HERE = new URL(".", import.meta.url).pathname;
const KLM = { P: 1.1, B: 0.1, K: 0.28, M: 1.35 };
const WPM = 238;
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

async function axe(page) {
  if (!(await page.evaluate(() => !!window.axe))) await page.addScriptTag({ content: AXE });
  return page.evaluate(async () => (await window.axe.run(document, { runOnly: ["wcag2a", "wcag2aa"] })).violations
    .filter((x) => x.impact === "serious" || x.impact === "critical").reduce((a, x) => a + x.nodes.length, 0));
}
const words = (t) => t.split(/\s+/).filter((w) => /[a-z]/i.test(w)).length;

// A visitor's actions, counted as they happen
class Visitor {
  constructor(page) { this.page = page; this.clicks = 0; this.keys = 0; this.typed = 0; this.read = 0; this.wait = 0; }
  async readText(locator) { this.read += words(await locator.innerText()); }
  async click(locator) { this.clicks++; await locator.click(); }
  async type(locator, text) { this.typed++; this.keys += text.length; await locator.pressSequentially(text); }
  async key(k) { this.keys++; await this.page.keyboard.press(k); }
  async waitFor(locator, timeout = 120000) { const t = Date.now(); await locator.waitFor({ timeout }); this.wait += (Date.now() - t) / 1000; }
}

const browser = await chromium.launch();
const paths = [];

async function fresh(viewport = { width: 1280, height: 860 }) {
  const ctx = await browser.newContext({ viewport, reducedMotion: "reduce", bypassCSP: true });
  const page = await ctx.newPage();
  await page.goto(URL0);
  await page.locator(".pcard:not(.skeleton)").waitFor({ timeout: 60000 });
  return { ctx, page };
}

// what a first-time visitor reads before acting: the pitch and its line, the three steps
async function readLanding(v) {
  await v.readText(v.page.locator(".herotext"));
  await v.readText(v.page.locator(".how3"));
}

async function examplePath() {
  const { ctx, page } = await fresh();
  const v = new Visitor(page);
  await readLanding(v);
  await v.click(page.getByRole("button", { name: "Show me an example" }));
  await v.waitFor(page.locator(".card .big"));
  await v.readText(page.locator(".card h2"));
  await v.readText(page.locator(".card .big"));
  paths.push({ path: "an example (one button)", clicks: v.clicks, keystrokes: v.keys, words_read: v.read, server_wait_s: v.wait.toFixed(2), ...est(v) });
  await ctx.close();
}

async function presetPath() {
  const { ctx, page } = await fresh();
  const v = new Visitor(page);
  await readLanding(v);
  await v.click(page.getByRole("button", { name: /choose from .* sample portfolios/ }));
  await v.readText(page.locator(".presets").first());                 // scans the samples once
  await v.click(page.locator(".preset").nth(2));
  await v.readText(page.locator(".flow").first());                    // the two questions, default answers kept
  await v.click(page.getByRole("button", { name: "Show me →" }));
  await v.waitFor(page.locator(".card .big"));
  await v.readText(page.locator(".card h2"));
  await v.readText(page.locator(".card .big"));
  paths.push({ path: "choosing a sample, then the two questions", clicks: v.clicks, keystrokes: v.keys, words_read: v.read, server_wait_s: v.wait.toFixed(2), ...est(v) });
  await ctx.close();
}

async function ownPath(names, amount) {
  const { ctx, page } = await fresh();
  const v = new Visitor(page);
  await readLanding(v);
  await v.click(page.getByRole("button", { name: "Use my own holdings" }));
  await page.waitForFunction(() => document.activeElement && document.activeElement.id === "o0");   // ready to type
  for (let i = 0; i < names.length; i++) {
    await v.type(page.locator(`#o${i}`), names[i]);
    await page.locator("[role=option]").first().waitFor();          // looks at the suggestion, as a person would
    await v.key("Enter");                                            // takes it and moves to the next box
    await page.waitForFunction((n) => document.activeElement && document.activeElement.id === "o" + n, i + 1);
  }
  const got = await Promise.all(names.map((_, i) => page.locator(`#o${i}`).inputValue()));
  await v.readText(page.locator(".twoq"));                            // the two questions, on the same screen
  await v.click(page.locator("#s-value"));
  await page.locator("#s-value").fill("");
  await v.type(page.locator("#s-value"), String(amount));
  await v.click(page.getByRole("button", { name: "Show me →" }));
  await v.waitFor(page.locator(".card .big"));
  await v.readText(page.locator(".card h2"));
  await v.readText(page.locator(".card .big"));
  paths.push({ path: `own ${names.length} holdings by name (${got.join(", ")}), $${amount.toLocaleString()}`, clicks: v.clicks, keystrokes: v.keys,
    words_read: v.read, server_wait_s: v.wait.toFixed(2), ...est(v) });
  await ctx.close();
}

async function returnPath() {
  // a context that already has a last portfolio
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, reducedMotion: "reduce", bypassCSP: true });
  const page = await ctx.newPage();
  await page.goto(URL0);
  await page.locator(".preset").nth(2).click();
  await page.getByRole("button", { name: "Show me →" }).click();
  await page.locator(".card").first().waitFor({ timeout: 120000 });
  await page.goto(URL0);
  const v = new Visitor(page);
  const banner = page.getByRole("region", { name: "Pick up where you left off" });
  await banner.waitFor();
  await v.readText(banner);
  await v.click(banner.getByRole("button"));
  await v.waitFor(page.locator(".card .big"));
  await v.readText(page.locator(".card h2"));
  await v.readText(page.locator(".card .big"));
  paths.push({ path: "return visit", clicks: v.clicks, keystrokes: v.keys, words_read: v.read, server_wait_s: v.wait.toFixed(2), ...est(v) });
  await ctx.close();
}

function est(v) {
  const reading = (v.read / WPM) * 60;
  const acting = v.clicks * (KLM.M + KLM.P + KLM.B) + v.typed * KLM.M + v.keys * KLM.K;
  const total = reading + acting + v.wait;
  return { reading_s: reading.toFixed(1), acting_s: acting.toFixed(1), estimated_total_s: total.toFixed(1), under_a_minute: total < 60 };
}

await examplePath(); await pause(3000);
await presetPath(); await pause(3000);
await ownPath(["apple", "coca", "exxon"], 25000); await pause(3000);
await ownPath(["microsoft", "johnson", "walmart", "jpmorgan", "procter"], 40000); await pause(3000);
await returnPath(); await pause(3000);
console.table(paths);

// 2. detail levels
const levels = [];
for (const [detail, label] of [["gist", /Just the gist/], ["more", /Show me more/], ["all", /Everything/]]) {
  const { ctx, page } = await fresh();
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("radio", { name: label }).click();
  await page.getByRole("button", { name: "Close settings" }).click();
  for (let k = 0; k < 5; k++) {
    await page.goto(URL0);
    await page.locator(".preset").nth(k).click();
    await page.getByRole("button", { name: "Show me →" }).click();
    await page.locator(".card").first().waitFor({ timeout: 120000 });
    const per = [];
    while (true) {
      per.push(words(await page.locator(".card").first().innerText()));
      if (!(await page.getByRole("button", { name: "Next →" }).count())) break;
      await page.getByRole("button", { name: "Next →" }).click();
    }
    per.pop();                                                         // the ending card is the same at every level
    levels.push({ detail, preset: k + 1, cards: per.length, words_per_card: (per.reduce((a, x) => a + x, 0) / per.length).toFixed(0),
      words_in_story: per.reduce((a, x) => a + x, 0) });
    await pause(1500);
  }
  await ctx.close();
}
console.table(levels);

// 3. accessibility of every screen, light and dark, laptop and phone
const a11y = [];
for (const [device, viewport] of [["laptop", { width: 1280, height: 860 }], ["phone", { width: 390, height: 844 }]]) {
  for (const theme of ["light", "dark"]) {
    const ctx = await browser.newContext({ viewport, reducedMotion: "reduce", colorScheme: theme, bypassCSP: true });
    const page = await ctx.newPage();
    await page.goto(URL0);
    await page.locator(".preset").first().waitFor({ timeout: 60000 });
    const row = { device, theme };
    row.landing = await axe(page);
    await page.getByRole("button", { name: "Settings" }).click();
    row.settings_panel = await axe(page);
    await page.getByRole("button", { name: "Close settings" }).click();
    await page.locator(".preset").nth(3).click();
    row.two_questions = await axe(page);
    await page.getByRole("button", { name: "Show me →" }).click();
    await page.locator(".card").first().waitFor({ timeout: 120000 });
    let cards = 0;
    row.story_cards = 0;
    while (true) {
      row.story_cards += await axe(page);
      cards++;
      if (!(await page.getByRole("button", { name: "Next →" }).count())) break;
      await page.getByRole("button", { name: "Next →" }).click();
    }
    row.cards_checked = cards;
    await page.getByRole("button", { name: "Explore everything →" }).click();
    await page.getByRole("region", { name: "In plain terms" }).waitFor({ timeout: 60000 });
    row.full_view = await axe(page);
    a11y.push(row);
    await ctx.close();
    await pause(2000);
  }
}
console.table(a11y);

// 4. remembering
const memory = [];
{
  const { ctx, page } = await fresh();
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("radio", { name: /Everything/ }).click();
  await page.getByRole("radio", { name: "Very cautious" }).click();
  await page.getByRole("radio", { name: "Dark" }).click();
  await page.getByRole("radio", { name: "Keep still" }).click();
  await page.getByLabel("usual amount").fill("70000");
  await page.getByRole("button", { name: "Close settings" }).click();
  await page.locator(".preset").nth(1).click();
  await page.getByRole("button", { name: "Show me →" }).click();
  await page.locator(".card").first().waitFor({ timeout: 120000 });
  await page.reload();
  const root = await page.evaluate(() => ({ theme: document.documentElement.dataset.theme, motion: document.documentElement.dataset.motion }));
  const banner = page.getByRole("region", { name: "Pick up where you left off" });
  const bannerText = (await banner.count()) ? await banner.innerText() : "";
  await page.getByRole("button", { name: "Settings" }).click();
  const checked = async (name) => (await page.getByRole("radio", { name }).getAttribute("aria-checked")) === "true";
  memory.push({ item: "detail: Everything", kept: await checked(/Everything/) });
  memory.push({ item: "caution: Very cautious", kept: await checked("Very cautious") });
  memory.push({ item: "theme: Dark", kept: root.theme === "dark" });
  memory.push({ item: "motion: Keep still", kept: root.motion === "reduce" });
  memory.push({ item: "usual amount: $70,000", kept: (await page.getByLabel("usual amount").inputValue()) === "70000" });
  memory.push({ item: "last portfolio offered (Big tech, $70,000)", kept: /Big tech, \$70,000/.test(bannerText) });
  await page.getByRole("button", { name: "Forget my settings and last portfolio" }).click();
  await page.getByRole("button", { name: "Close settings" }).click();
  await page.reload();
  const after = await page.evaluate(() => ({ theme: document.documentElement.dataset.theme || "", motion: document.documentElement.dataset.motion || "" }));
  memory.push({ item: "forget: all cleared", kept: after.theme === "" && after.motion === "" && (await page.getByRole("region", { name: "Pick up where you left off" }).count()) === 0 });
  await ctx.close();
}
console.table(memory);
await browser.close();

const csv = (rows) => [Object.keys(rows[0]).join(","), ...rows.map((r) => Object.values(r).map((v) => (/[,"]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(","))].join("\n") + "\n";
writeFileSync(HERE + "results/paths.csv", csv(paths));
writeFileSync(HERE + "results/detail_levels.csv", csv(levels));
writeFileSync(HERE + "results/accessibility.csv", csv(a11y));
writeFileSync(HERE + "results/remembering.csv", csv(memory));
