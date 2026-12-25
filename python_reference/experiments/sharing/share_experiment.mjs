// Experiment 43 (Phase 38): do shared cards keep amounts private, reopen the same story, and draw fast enough?
//
//   node share_experiment.mjs http://localhost:8000      (playwright 1.63, as deploy/ui_check.mjs)
//
// For every sample portfolio and every card of its story, the share sheet is opened twice, amounts hidden and
// shown. Every string drawn on the picture's canvas is recorded (CanvasRenderingContext2D.fillText is wrapped), so
// "no amount when hidden" is checked on what is actually drawn, not on the code's intent. The link of each card is
// opened in a fresh page and must land on the same card title. Times are from opening the sheet to the picture.
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const url = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "") + "/";
const out = path.join(path.dirname(new URL(import.meta.url).pathname), "results");
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, reducedMotion: "reduce" });
await ctx.addInitScript(() => {
  window.__drawn = [];
  const f = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function (t, ...rest) { window.__drawn.push(String(t)); return f.call(this, t, ...rest); };
});
const page = await ctx.newPage();
await page.goto(url);
const samples = await page.evaluate(async () => (await (await fetch("/api/examples")).json()).map((e) => e.name));
const rows = [];
for (const name of samples) {
  await page.goto(url);
  await page.getByRole("button", { name: /sample portfolios/ }).click();
  await page.getByRole("button", { name: new RegExp("^" + name.replace(/[()/]/g, ".")) }).first().click();
  await page.getByRole("button", { name: /Show me|Tell me|story/i }).last().click();
  await page.locator(".card h2").first().waitFor({ timeout: 90000 });
  const titles = (await page.locator(".dots .dot").evaluateAll((ds) => ds.map((d) => d.getAttribute("aria-label")))).slice(0, -1);
  for (const [k, title] of titles.entries()) {
    await page.locator(".dots .dot").nth(k).click();
    const row = { portfolio: name, card: title };
    for (const shown of [false, true]) {
      await page.evaluate(() => { window.__drawn = []; });
      const t0 = Date.now();
      await page.getByRole("button", { name: "Share this card" }).click();
      await page.locator("img.shareimg").waitFor();
      if (shown) {
        const before = await page.locator("img.shareimg").getAttribute("src");
        await page.evaluate(() => { window.__drawn = []; });
        await page.getByLabel("Show my dollar amounts").check();
        await page.waitForFunction((b) => document.querySelector("img.shareimg").src !== b, before);
      }
      const ms = Date.now() - t0;
      const drawn = await page.evaluate(() => window.__drawn.join(" | "));
      const link = await page.locator("input.sharelink").inputValue();
      if (!shown) { row.ms_hidden = ms; row.dollars_when_hidden = (drawn.match(/\$\d/g) || []).length; row.link = link; }
      else { row.ms_shown = ms; row.dollars_when_shown = (drawn.match(/\$\d/g) || []).length; }
      await page.getByRole("button", { name: "Close" }).click();
    }
    const other = await ctx.newPage();
    await other.goto(row.link);
    await other.locator(".card h2").first().waitFor({ timeout: 90000 });
    row.reopened = (await other.locator(".card h2").first().innerText()) === title;
    await other.close();
    delete row.link;
    rows.push(row);
    console.log(JSON.stringify(row));
  }
}
await browser.close();
const csv = [Object.keys(rows[0]).join(","), ...rows.map((r) => Object.values(r).map((v) => (typeof v === "string" && /[,"]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v)).join(","))].join("\n");
fs.writeFileSync(path.join(out, "cards.csv"), csv + "\n");
const ms = rows.map((r) => r.ms_hidden).sort((a, b) => a - b);
const summary = { cards: rows.length, portfolios: samples.length, dollars_when_hidden: rows.reduce((a, r) => a + r.dollars_when_hidden, 0),
  cards_with_dollars_when_shown: rows.filter((r) => r.dollars_when_shown > 0).length, reopened: rows.filter((r) => r.reopened).length,
  median_ms: ms[Math.floor(ms.length / 2)], p95_ms: ms[Math.floor(ms.length * 0.95)] };
fs.writeFileSync(path.join(out, "summary.csv"), Object.keys(summary).join(",") + "\n" + Object.values(summary).join(",") + "\n");
console.log(summary);
