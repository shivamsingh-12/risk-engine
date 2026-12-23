// Experiment 29 (Phase 24): does the redesign get a visitor to the answer faster, and explain what it shows?
//
//   # the page before Phase 24, from the commit before it, on another port
//   git worktree add /tmp/qre-before 303df14 && (cd /tmp/qre-before/python_reference && python -m qre.web --demo --port 8001 &)
//   python -m qre.web --demo --port 8000 &                       # this version
//   npm install --no-save playwright@1.63.0 axe-core@4.14.1 && npx playwright install chromium
//   node usability_experiment.mjs http://localhost:8001 http://localhost:8000
//
// Measures each version on a laptop (1440 x 900) and a phone (390 x 844), the new one in Simple and Expert mode, all on
// the demo's first example as a visitor first sees it. Results go to results/*.csv.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import { chromium } from "playwright";

const require = createRequire(import.meta.url);
const AXE = require("fs").readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
const [BEFORE, AFTER] = process.argv.slice(2).map((u) => u.replace(/\/$/, "") + "/");
const HERE = new URL(".", import.meta.url).pathname;

// The jargon a visitor meets. A term counts as explained if, where it appears, it is (inside) an explanation button.
const TERMS = ["VaR", "Expected Shortfall", "ES", "volatility", "drawdown", "Diversification ratio", "correlation", "breach",
  "Kupiec", "Clustering p", "Basel", "Z2", "EWMA", "GARCH", "FHS-GARCH", "GARCH-t", "Filtered historical", "Parametric",
  "Conditional EVT", "beta", "proxied", "P&L", "Turnover", "Ledoit-Wolf", "persistence", "Half-life", "kurtosis", "latency",
  "tick", "Reverse stress test", "short position", "gross exposure", "10-day", "Confidence levels", "weights"];
const SECTIONS = { "stress tests": /^Stress tests$/, "suggest weights": /^Suggest weights$/, "live stream": /^Live stream$/,
  "backtest": /^Did the forecasts hold\?/, "correlations": /^Correlations$/ };

async function open(browser, url, viewport, mode) {
  const ctx = await browser.newContext({ viewport, bypassCSP: true });
  if (mode) await ctx.addInitScript((m) => { try { localStorage.setItem("qre-mode", m); } catch (e) {} }, mode);
  const page = await ctx.newPage();
  const t0 = Date.now();
  await page.goto(url + "#overview");               // Phase 28: the site now opens on the guided flow; this opens the full view
  // the answer: the one-day VaR of the first example in dollars; both versions show it
  await page.waitForFunction(() => /\$2,0\d\d/.test(document.body.innerText), null, { timeout: 120000 });
  const ms = Date.now() - t0;
  await page.waitForTimeout(2500);                                    // stress results and charts settle
  return { ctx, page, ms };
}

// words in reading order before the first time the answer appears, and how far down the page it is
async function toAnswer(page) {
  return page.evaluate(() => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let words = 0, node;
    while ((node = walker.nextNode())) {
      const el = node.parentElement;
      if (!el || !el.offsetParent || el.closest("option, script, style")) continue;
      const t = node.textContent;
      const m = t.match(/\$2,0\d\d/);
      if (m) {
        words += t.slice(0, m.index).split(/\s+/).filter(Boolean).length;
        return { words, y: Math.round(el.getBoundingClientRect().top + window.scrollY) };
      }
      words += t.split(/\s+/).filter(Boolean).length;
    }
    return { words: null, y: null };
  });
}

async function screenful(page) {
  return page.evaluate(() => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let words = 0, numbers = 0, node;
    while ((node = walker.nextNode())) {
      const el = node.parentElement;
      if (!el || !el.offsetParent || el.closest("option, script, style")) continue;
      const r = el.getBoundingClientRect();
      if (r.top >= window.innerHeight || r.bottom <= 0) continue;
      words += node.textContent.split(/\s+/).filter(Boolean).length;
      numbers += (node.textContent.match(/[-−+]?\$?\d[\d,.]*%?/g) || []).length;
    }
    return { words, numbers, height: document.documentElement.scrollHeight };
  });
}

// every visible occurrence of each term, on every tab (the old page has one long page and no tabs)
async function terms(page) {
  const tabs = await page.getByRole("tab").count();
  const names = tabs ? await page.getByRole("tab").allInnerTexts() : [null];
  const seen = {};
  for (const name of names) {
    if (name) { await page.getByRole("tab", { name, exact: true }).click(); await page.waitForTimeout(300); }
    const found = await page.evaluate((list) => {
      const out = [];
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const el = node.parentElement;
        if (!el || !el.offsetParent || el.closest("option, script, style, .pop, .drawer")) continue;
        for (const t of list) {
          const re = new RegExp(`(^|[^A-Za-z])${t.replace(/[.*+?^${}()|[\]\\&]/g, "\\$&")}($|[^A-Za-z])`, "i");
          if (re.test(node.textContent)) out.push([t, !!el.closest(".term")]);
        }
      }
      return out;
    }, TERMS);
    for (const [t, ok] of found) { seen[t] = seen[t] || { n: 0, explained: 0 }; seen[t].n += 1; seen[t].explained += ok ? 1 : 0; }
  }
  const list = Object.entries(seen);
  return { distinct: list.length, explained: list.filter(([, v]) => v.explained > 0).length,
    unexplained: list.filter(([, v]) => v.explained === 0).map(([k]) => k).join(" "),
    occurrences: list.reduce((s, [, v]) => s + v.n, 0), occurrences_explained: list.reduce((s, [, v]) => s + v.explained, 0) };
}

// how to reach each section from the first screen: px of scrolling (old page) or clicks + scrolling (tabs)
async function reach(page) {
  const out = {};
  const tabs = await page.getByRole("tab").count();
  for (const [name, re] of Object.entries(SECTIONS)) {
    let clicks = 0;
    if (tabs) {
      for (const tab of await page.getByRole("tab").allInnerTexts()) {
        await page.getByRole("tab", { name: tab, exact: true }).click();
        if (await page.getByRole("heading", { name: re }).first().isVisible().catch(() => false)) { clicks = tab === "Overview" ? 0 : 1; break; }
      }
      // a tab click leaves the page where it was; what matters is how far below the tab bar the section starts
    }
    const y = await page.getByRole("heading", { name: re }).first().evaluate((h) => Math.round(h.getBoundingClientRect().top + window.scrollY)).catch(() => null);
    const bar = tabs ? await page.getByRole("tablist").evaluate((t) => Math.round(t.getBoundingClientRect().bottom + window.scrollY)) : 0;
    out[name] = { clicks, scroll: y == null ? null : Math.max(0, y - (tabs ? bar : 0)) };
  }
  if (tabs) await page.getByRole("tab", { name: "Overview", exact: true }).click();
  return out;
}

async function axe(page) {
  await page.addScriptTag({ content: AXE });
  return page.evaluate(async () => {
    const v = (await window.axe.run(document, { runOnly: ["wcag2a", "wcag2aa"] })).violations;
    return { serious: v.filter((x) => x.impact === "serious" || x.impact === "critical").reduce((s, x) => s + x.nodes.length, 0),
      all: v.reduce((s, x) => s + x.nodes.length, 0), rules: v.map((x) => x.id).join(" ") };
  });
}

const browser = await chromium.launch();
const rows = [], reachRows = [];
for (const [version, url, modes] of [["before", BEFORE, [null]], ["after", AFTER, ["simple", "expert"]]]) {
  for (const [device, viewport] of [["laptop", { width: 1440, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
    for (const mode of modes) {
      const label = mode ? `${version} (${mode})` : version;
      const { ctx, page, ms } = await open(browser, url, viewport, mode);
      const a = await toAnswer(page), s = await screenful(page), x = await axe(page);
      const r = await reach(page), t = await terms(page);
      rows.push({ version: label, device, answer_ms: ms, words_before_answer: a.words, answer_y_px: a.y, words_first_screen: s.words,
        numbers_first_screen: s.numbers, page_height_px: s.height, terms_shown: t.distinct, terms_explained: t.explained, terms_unexplained: t.unexplained,
        term_uses: t.occurrences, term_uses_explained: t.occurrences_explained, a11y_serious: x.serious, a11y_all: x.all, a11y_rules: x.rules });
      for (const [k, v] of Object.entries(r)) reachRows.push({ version: label, device, section: k, clicks: v.clicks, scroll_px: v.scroll });
      console.log(JSON.stringify(rows[rows.length - 1]));
      await ctx.close();
    }
  }
}
await browser.close();
const csv = (list) => [Object.keys(list[0]).join(","), ...list.map((r) => Object.values(r).map((v) => (v == null ? "" : String(v).includes(",") ? `"${v}"` : v)).join(","))].join("\n") + "\n";
writeFileSync(HERE + "results/first_visit.csv", csv(rows));
writeFileSync(HERE + "results/reach.csv", csv(reachRows));
