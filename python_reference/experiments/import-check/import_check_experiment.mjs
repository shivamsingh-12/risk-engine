// Experiment 35 (Phase 30): can people bring their holdings in instead of typing them?
//
//   python -m qre.web --demo --port 8000 &          (with the screenshot reader: python tools/fetch_ocr.py)
//   npm install --no-save playwright@1.63.0 && npx playwright install chromium
//   node import_check_experiment.mjs http://localhost:8000
//
// 1. Files. 30 generated exports for each layout (Fidelity, Schwab, Vanguard, E*TRADE, Robinhood activity, a plain
//    semicolon file, a table pasted from a web page), 3 to 25 holdings each, with what makes real files awkward:
//    columns in a different order, extra columns, a byte-order mark, Windows line ends, cash, money-market funds,
//    options, totals, pending rows, the same stock in two accounts, disclaimers. A file counts as right only if every
//    holding comes back with the right symbol, shares (to 1e-6) and value (to the cent) and nothing else does.
// 2. Screenshots. Five looks (phone light, phone dark, desktop table, desktop table in small type, a low-resolution
//    JPEG) x 4 portfolios of 5 to 15 holdings, some with fractions of a share, read in the page by the same code a
//    visitor uses (Tesseract.js in the browser). Per holding: symbol found, shares right, value right; and holdings
//    that are not there (false finds).
// 3. Time. The Keystroke-Level Model (Card, Moran and Newell: pointing 1.10 s, a click 0.10 s, a keystroke 0.28 s, a
//    mental step 1.35 s) for typing N holdings and the amount, against importing a file or a screenshot (including the
//    steps on the broker's site), for N = 3, 5, 10, 20; reading the review table at 238 words a minute.
// Results go to results/*.csv.
import { createRequire } from "node:module";
import { writeFileSync, mkdirSync } from "node:fs";
import { chromium } from "playwright";

const require = createRequire(import.meta.url);
const HERE = new URL(".", import.meta.url).pathname;
const Q = require(HERE + "../../qre/web/static/imports.js");
const URL0 = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "") + "/";
const ONLY = process.argv[3] || "all";                // files | shots | time | all
mkdirSync(HERE + "results", { recursive: true });
const csv = (name, rows) => writeFileSync(HERE + "results/" + name, rows.map((r) => r.join(",")).join("\n") + "\n");

// ------------------------------------------------------------------ a seeded random source and a pool of holdings
let seed = 35;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const pick = (a) => a[Math.floor(rnd() * a.length)];
const shuffle = (a) => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
const POOL = [["AAPL", "Apple Inc"], ["MSFT", "Microsoft Corp"], ["NVDA", "NVIDIA Corp"], ["AMZN", "Amazon.com Inc"], ["GOOGL", "Alphabet Inc Class A"],
  ["META", "Meta Platforms Inc"], ["TSLA", "Tesla Inc"], ["BRK.B", "Berkshire Hathaway Inc Class B"], ["JPM", "JPMorgan Chase & Co"], ["V", "Visa Inc"],
  ["JNJ", "Johnson & Johnson"], ["WMT", "Walmart Inc"], ["PG", "Procter & Gamble Co"], ["XOM", "Exxon Mobil Corp"], ["KO", "Coca-Cola Co"],
  ["PEP", "PepsiCo Inc"], ["COST", "Costco Wholesale Corp"], ["HD", "Home Depot Inc"], ["MA", "Mastercard Inc"], ["UNH", "UnitedHealth Group Inc"],
  ["VTI", "Vanguard Total Stock Market ETF"], ["VOO", "Vanguard S&P 500 ETF"], ["SCHD", "Schwab US Dividend Equity ETF"], ["QQQ", "Invesco QQQ Trust"],
  ["BND", "Vanguard Total Bond Market ETF"], ["VXUS", "Vanguard Total International Stock ETF"], ["AMD", "Advanced Micro Devices Inc"],
  ["NFLX", "Netflix Inc"], ["DIS", "Walt Disney Co"], ["T", "AT&T Inc"], ["F", "Ford Motor Co"], ["BAC", "Bank of America Corp"],
  ["CVX", "Chevron Corp"], ["LLY", "Eli Lilly & Co"], ["AVGO", "Broadcom Inc"], ["ORCL", "Oracle Corp"], ["CRM", "Salesforce Inc"],
  ["FXAIX", "Fidelity 500 Index Fund"], ["VTSAX", "Vanguard Total Stock Mkt Idx Adm"], ["SPY", "SPDR S&P 500 ETF Trust"]];
const cents = (x) => Math.round(x * 100) / 100;
function portfolio(n, fractions = true) {
  return shuffle(POOL).slice(0, n).map(([sym, name]) => {
    const price = cents(5 + rnd() * 600);
    const quantity = fractions && rnd() < 0.3 ? Math.round(rnd() * 120 * 1000) / 1000 : 1 + Math.floor(rnd() * 200);
    return { sym, name, price, quantity, value: cents(price * quantity) };
  });
}
const usd = (x, sign = false) => (x < 0 ? "-" : sign ? "+" : "") + "$" + Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
const clean = (s) => s.replace(".", "-");

// ------------------------------------------------------------------ 1. generated exports
// Each generator returns { text, name, truth: [{sym, quantity, value}], junk: number of lines that must be set aside }
function table(cols, rows, { order = false, extra = false } = {}) {
  let idx = cols.map((_, i) => i);
  if (order) idx = shuffle(idx);
  const head = idx.map((i) => cols[i]), body = rows.map((r) => idx.map((i) => r[i]));
  if (extra) { head.splice(1, 0, "Notes"); body.forEach((r) => r.splice(1, 0, "")); }
  return [head, ...body];
}
const lines = (rows, eol = "\n") => rows.map((r) => r.map(q).join(",")).join(eol) + eol;
const quirks = () => ({ order: rnd() < 0.5, extra: rnd() < 0.3, bom: rnd() < 0.3, eol: rnd() < 0.4 ? "\r\n" : "\n" });
const GEN = {
  Fidelity() {
    const k = quirks(), h = portfolio(3 + Math.floor(rnd() * 23)), rows = [];
    const twice = h.length > 4 && rnd() < 0.5 ? h[0] : null;
    for (const x of h) {
      if (x === twice) {
        const a = Math.floor(x.quantity / 2) || 1, b = Math.round((x.quantity - a) * 1000) / 1000;
        rows.push(["Z1", "Individual", "Stocks", x.sym, x.name.toUpperCase(), a, usd(x.price), usd(cents(a * x.price))]);
        rows.push(["Z2", "Roth IRA", "Stocks", x.sym, x.name.toUpperCase(), b, usd(x.price), usd(cents(x.value - cents(a * x.price)))]);
      } else rows.push(["Z1", "Individual", "Stocks", x.sym, x.name.toUpperCase(), x.quantity, usd(x.price), usd(x.value)]);
    }
    rows.splice(0, 0, ["Z1", "Individual", "Cash", "SPAXX**", "HELD IN MONEY MARKET", "", "", usd(2310.55)]);
    rows.push(["Z1", "Individual", "Options", " -AAPL270115C300", "CALL (AAPL) APPLE INC JAN 15 27 $300", 1, usd(12.3), usd(1230)]);
    rows.push(["Z1", "Individual", "", "Pending Activity", "", "", "", usd(-500)]);
    const t = table(["Account Number", "Account Name", "Investment Type", "Symbol", "Description", "Quantity", "Last Price", "Current Value"], rows, k);
    const text = (k.bom ? "\uFEFF" : "") + lines(t, k.eol) + k.eol + q("The data and information in this spreadsheet is provided to you solely for your use.") + k.eol;
    return { text, name: "Portfolio_Positions.csv", truth: h, junk: 3 };
  },
  Schwab() {
    const k = quirks(), h = portfolio(3 + Math.floor(rnd() * 23));
    const rows = h.map((x) => [x.sym, x.name.toUpperCase(), x.quantity, usd(x.price), usd(x.value), "Equity"]);
    rows.push(["Cash & Cash Investments", "--", "--", "--", usd(1520.4), "Cash and Money Market"], ["Account Total", "--", "--", "--", usd(99999), "--"]);
    const t = table(["Symbol", "Description", "Qty (Quantity)", "Price", "Mkt Val (Market Value)", "Security Type"], rows, k);
    return { text: (k.bom ? "\uFEFF" : "") + q("Positions for account Individual ...321 as of 05:02 PM ET, 2026/12/22") + k.eol + k.eol + lines(t, k.eol), name: "Individual-Positions.csv", truth: h, junk: 2 };
  },
  Vanguard() {
    const k = quirks(), h = portfolio(3 + Math.floor(rnd() * 23));
    const rows = [["12345678", "VANGUARD FEDERAL MONEY MARKET INVESTOR", "VMFXX", 1520.33, 1, 1520.33], ...h.map((x) => ["12345678", x.name.toUpperCase(), x.sym, x.quantity, x.price, x.value])];
    const t = table(["Account Number", "Investment Name", "Symbol", "Shares", "Share Price", "Total Value"], rows, k);
    const trades = lines([["Account Number", "Trade Date", "Settlement Date", "Transaction Type", "Transaction Description", "Investment Name", "Symbol", "Shares", "Share Price", "Principal Amount"],
      ["12345678", "2026-12-01", "2026-12-02", "Buy", "Buy", "APPLE INC", "AAPL", "10", "250.00", "-2500.00"]], k.eol);
    return { text: (k.bom ? "\uFEFF" : "") + lines(t, k.eol) + k.eol + k.eol + trades, name: "OfxDownload.csv", truth: h, junk: 1 };
  },
  "E*TRADE"() {
    const k = quirks(), h = portfolio(3 + Math.floor(rnd() * 23));
    const rows = [...h.map((x) => [x.sym, usd(x.price), x.quantity, usd(x.value)]), ["CASH", "", "", usd(2010)], ["TOTAL", "", "", usd(99999)]];
    const t = table(["Symbol", "Last Price $", "Quantity", "Value $"], rows, k);
    const head = `Account Summary${k.eol}Account,Net Account Value${k.eol}Brokerage -1234,"24,880.10"${k.eol}${k.eol}View Summary - All Positions${k.eol}`;
    return { text: (k.bom ? "\uFEFF" : "") + head + lines(t, k.eol), name: "PortfolioDownload.csv", truth: h, junk: 2 };
  },
  "Robinhood activity"() {
    const k = quirks(), h = portfolio(3 + Math.floor(rnd() * 12), false), rows = [];
    for (const x of h) {
      // bought in two lots, part of an extra lot sold, a dividend in between
      const a = Math.ceil(x.quantity / 2), extra = 1 + Math.floor(rnd() * 5);
      rows.push(["01/20/2026", x.sym, x.name, "Buy", a, usd(x.price), `(${usd(a * x.price).slice(1)})`]);
      rows.push(["03/02/2026", x.sym, x.name, "Buy", x.quantity - a + extra, usd(x.price), `(${usd((x.quantity - a + extra) * x.price).slice(1)})`]);
      rows.push(["06/10/2026", x.sym, `Cash Div: R/D 2026-06-05 - ${a} shares`, "CDIV", "", "", usd(1.5)]);
      rows.push(["09/15/2026", x.sym, x.name, "Sell", extra, usd(x.price), usd(extra * x.price)]);
    }
    rows.push(["01/15/2026", "", "ACH Deposit", "ACH", "", "", usd(20000)]);
    const t = [["Activity Date", "Instrument", "Description", "Trans Code", "Quantity", "Price", "Amount"], ...shuffle(rows)];
    // values are not in this file: the app prices shares at the latest close, so only shares are compared here
    return { text: (k.bom ? "\uFEFF" : "") + lines(t, k.eol), name: "Robinhood_activity.csv", truth: h.map((x) => ({ ...x, value: null })), junk: 0 };
  },
  "Semicolon file"() {
    const h = portfolio(3 + Math.floor(rnd() * 23));
    const de = (x) => x.toLocaleString("de-DE", { minimumFractionDigits: 2, maximumFractionDigits: 3 });
    return { text: "Ticker;Shares;Market value\n" + h.map((x) => `${x.sym};${de(x.quantity)};${de(x.value)}`).join("\n") + "\n", name: "holdings.csv", truth: h, junk: 0 };
  },
  "Pasted web table"() {
    const h = portfolio(3 + Math.floor(rnd() * 23));
    const t = "Symbol\tName\tShares\tPrice\tDay change\tMarket Value\n" + h.map((x) => [x.sym, x.name, x.quantity, usd(x.price), (rnd() < 0.5 ? "+" : "-") + (rnd() * 3).toFixed(2) + "%", usd(x.value)].join("\t")).join("\n") + `\nTotal\t\t\t\t\t${usd(h.reduce((a, x) => a + x.value, 0))}\n`;
    return { text: t, name: null, truth: h, junk: 0 };
  },
};

function score(got, truth) {
  const by = new Map(got.map((p) => [p.symbol, p]));
  let found = 0, shares = 0, value = 0;
  for (const x of truth) {
    const g = by.get(clean(x.sym));
    if (!g) continue;
    found++;
    if (g.quantity != null && Math.abs(g.quantity - x.quantity) < 1e-6) shares++;
    if (x.value == null || (g.value != null && Math.abs(g.value - x.value) < 0.005)) value++;
  }
  const extra = got.filter((p) => !truth.some((x) => clean(x.sym) === p.symbol)).length;
  return { found, shares, value, extra, right: found === truth.length && shares === truth.length && value === truth.length && !extra };
}

if (ONLY === "all" || ONLY === "files") {
  seed = 35;
  const out = [["layout", "files", "files_fully_right", "holdings", "symbols_found", "shares_right", "values_right", "false_finds", "junk_lines", "junk_set_aside", "ms_per_file"]];
  for (const [layout, gen] of Object.entries(GEN)) {
    let files = 0, right = 0, n = 0, f = 0, s = 0, v = 0, x = 0, junk = 0, aside = 0, ms = 0;
    for (let i = 0; i < 30; i++) {
      const g = gen(), t0 = performance.now();
      const r = g.name ? Q.parseFile(g.text, g.name) : Q.parseText(g.text);
      ms += performance.now() - t0;
      const sc = score(r.positions, g.truth);
      files++; right += sc.right; n += g.truth.length; f += sc.found; s += sc.shares; v += sc.value; x += sc.extra; junk += g.junk;
      aside += Math.min(g.junk, r.skipped.length);
      if (!sc.right && process.env.SHOW) console.log(layout, JSON.stringify(sc), r.notes, r.positions.slice(0, 3));
    }
    out.push([layout, files, right, n, f, s, v, x, junk, aside, (ms / files).toFixed(2)]);
    console.log(`files  ${layout.padEnd(20)} ${right}/${files} right; holdings ${f}/${n} found, shares ${s}, values ${v}, false ${x}`);
  }
  csv("files.csv", out);
}

// ------------------------------------------------------------------ 2. screenshots, read in the page
const LOOKS = {
  "phone light": { w: 390, scale: 2, dark: false, kind: "phone", font: 17, type: "png" },
  "phone dark": { w: 390, scale: 2, dark: true, kind: "phone", font: 17, type: "png" },
  "desktop table": { w: 1100, scale: 1, dark: false, kind: "table", font: 15, type: "png" },
  "desktop table, small type": { w: 1100, scale: 1, dark: false, kind: "table", font: 11, type: "png" },
  "phone, low-resolution JPEG": { w: 390, scale: 1, dark: false, kind: "phone", font: 16, type: "jpeg" },
};
function screen(look, h) {
  const fg = look.dark ? "#f2f2f2" : "#111", sub = look.dark ? "#9a9a9a" : "#666", bg = look.dark ? "#000" : "#fff", line = look.dark ? "#222" : "#eee";
  const total = usd(h.reduce((a, x) => a + x.value, 0));
  const fmtQ = (x) => x.quantity.toLocaleString("en-US", { maximumFractionDigits: 3 });
  if (look.kind === "phone") return `<body style="margin:0;background:${bg};color:${fg};font:${look.font}px -apple-system,Helvetica,Arial">
    <div style="padding:16px 18px"><div style="color:${sub}">Investing</div><div style="font-size:32px;font-weight:700">${total}</div></div>
    <div style="padding:6px 18px;font-weight:700;font-size:20px">Stocks</div>
    ${h.map((x) => `<div style="display:flex;justify-content:space-between;padding:12px 18px;border-top:1px solid ${line}"><div><div style="font-weight:600">${x.sym}</div><div style="color:${sub};font-size:${look.font - 3}px">${fmtQ(x)} shares</div></div><div style="align-self:center">${usd(x.value)}</div></div>`).join("")}
    <div style="display:flex;justify-content:space-between;padding:12px 18px;border-top:1px solid ${line}"><div style="font-weight:600">Cash</div><div>${usd(512.2)}</div></div></body>`;
  return `<body style="margin:0;padding:16px;background:${bg};color:${fg};font:${look.font}px Arial,Helvetica"><h3 style="margin:0 0 10px">Positions</h3>
    <table style="border-collapse:collapse;width:100%"><tr style="color:${sub};text-align:right"><th style="text-align:left">Symbol</th><th style="text-align:left">Description</th><th>Quantity</th><th>Price</th><th>Day change</th><th>Market value</th></tr>
    ${h.map((x) => `<tr style="text-align:right;border-top:1px solid ${line}"><td style="text-align:left;padding:6px 0">${x.sym}</td><td style="text-align:left">${x.name}</td><td>${fmtQ(x)}</td><td>${usd(x.price)}</td><td>${(rnd() < 0.5 ? "+" : "-") + (rnd() * 3).toFixed(2)}%</td><td>${usd(x.value)}</td></tr>`).join("")}
    <tr style="text-align:right;border-top:1px solid ${line};font-weight:700"><td style="text-align:left;padding:6px 0">Total</td><td></td><td></td><td></td><td></td><td>${total}</td></tr></table></body>`;
}

if (ONLY === "all" || ONLY === "shots") {
  seed = 35;                                          // the same portfolios whether run alone or after the files
  const browser = await chromium.launch();
  const makers = { 1: await (await browser.newContext({ deviceScaleFactor: 1 })).newPage(), 2: await (await browser.newContext({ deviceScaleFactor: 2 })).newPage() };
  const app = await browser.newPage();
  await app.goto(URL0);
  must(await app.evaluate(async () => (await (await fetch("/api/status")).json()).ocr), "the screenshot reader is not installed (python tools/fetch_ocr.py)");
  const out = [["look", "screenshots", "holdings", "symbols_found", "shares_right", "values_right", "false_finds", "fully_right", "seconds_per_screenshot"]];
  const misses = [["look", "symbol", "true_shares", "read_shares", "true_value", "read_value"]];
  for (const [name, look] of Object.entries(LOOKS)) {
    let n = 0, f = 0, s = 0, v = 0, x = 0, full = 0, secs = 0;
    for (const size of [5, 8, 12, 15]) {
      const h = portfolio(size).map((p) => ({ ...p, sym: p.sym === "BRK.B" ? "BRK.B" : p.sym }));
      const maker = makers[look.scale];
      await maker.setViewportSize({ width: look.w, height: 400 });
      await maker.setContent(screen(look, h));
      const img = await maker.screenshot({ fullPage: true, type: look.type, quality: look.type === "jpeg" ? 50 : undefined });
      const t0 = Date.now();
      const text = await app.evaluate(async ({ b64, type }) => {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        return readScreenshot(new File([bytes], "shot." + type, { type: "image/" + type }), () => {});
      }, { b64: img.toString("base64"), type: look.type });
      secs += (Date.now() - t0) / 1000;
      if (process.env.SHOW) console.log("----", name, size, "\n" + text);
      const r = Q.parseText(text, null, { ocr: true });
      const sc = score(r.positions, h);
      if (process.env.SHOW) console.log("truth", h.map((t) => `${t.sym} ${t.quantity} ${t.value}`).join(" | "), "\nread ", r.positions.map((p) => `${p.symbol} ${p.quantity} ${p.value}`).join(" | "));
      n += h.length; f += sc.found; s += sc.shares; v += sc.value; x += sc.extra; full += sc.right;
      const by = new Map(r.positions.map((p) => [p.symbol, p]));
      for (const t of h) {
        const g = by.get(clean(t.sym));
        if (!g || g.quantity == null || Math.abs(g.quantity - t.quantity) > 1e-6 || g.value == null || Math.abs(g.value - t.value) > 0.005)
          misses.push([q(name), t.sym, t.quantity, g ? g.quantity : "", t.value, g ? g.value : ""]);
      }
      for (const p of r.positions) if (!h.some((t) => clean(t.sym) === p.symbol)) misses.push([q(name), "false: " + p.symbol, "", p.quantity, "", p.value]);
    }
    out.push([q(name), 4, n, f, s, v, x, full, (secs / 4).toFixed(1)]);
    console.log(`shots  ${name.padEnd(28)} symbols ${f}/${n}, shares ${s}, values ${v}, false ${x}, fully right ${full}/4, ${(secs / 4).toFixed(1)} s each`);
  }
  csv("screenshots.csv", out);
  csv("screenshot_misses.csv", misses);
  await browser.close();
}

// ------------------------------------------------------------------ 3. time: typing against importing (KLM)
if (ONLY === "all" || ONLY === "time") {
  const K = { P: 1.1, B: 0.1, K: 0.28, M: 1.35 }, WPM = 238;
  const click = K.M + K.P + K.B;
  // typing one holding: look it up on the broker's screen (M), the symbol (3.6 letters on average in the pool), Enter,
  // the value (about 6 keys: "12705" and a decimal point now and then), Enter to the next row
  const avgSym = POOL.reduce((a, [s]) => a + s.length, 0) / POOL.length;
  const typeOne = K.M + avgSym * K.K + K.K + K.M + 6 * K.K + K.K;
  const amount = K.M + 6 * K.K;                         // the total amount box
  const out = [["holdings", "typing_s", "file_s", "screenshot_s", "file_saves_s", "screenshot_saves_s", "typing_keystrokes", "file_keystrokes"]];
  for (const n of [3, 5, 10, 20]) {
    const typing = n * typeOne + amount + click;        // and "Show me"
    const broker = 3 * click;                            // positions page, download, save (the help line under the box)
    const review = K.M + (n * 4) / (WPM / 60);           // look over the table: about 4 words a row
    const file = broker + click /* Choose an export file */ + click + K.B /* pick it in the file dialog */ + review + click /* Use */ + click /* Show me */;
    const shot = 2 * (K.M + K.B) /* take it on the phone */ + click + click + K.B + review + click + click;
    out.push([n, typing.toFixed(1), file.toFixed(1), shot.toFixed(1), (typing - file).toFixed(1), (typing - shot).toFixed(1), Math.round(n * (avgSym + 8) + 6), 0]);
    console.log(`time   ${String(n).padStart(2)} holdings: typing ${typing.toFixed(0)} s, file ${file.toFixed(0)} s, screenshot ${shot.toFixed(0)} s`);
  }
  csv("time.csv", out);
}

function must(c, m) { if (!c) throw new Error(m); }
