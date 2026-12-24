// Phase 30: bring holdings in from a broker instead of typing them. Everything here runs in the browser: the file,
// the pasted text or the screenshot's text never leaves the visitor's device.
//
//   QreImport.parseFile(text, filename) -> { broker, positions, skipped, notes }
//   QreImport.parseText(text, known)    -> the same, for a pasted table or a screenshot's recognized text
//
// A position is { symbol, name, quantity, price, value } (any of the last three may be null). Brokers lay their exports
// out differently, and the same broker changes columns over time and lets people choose them, so nothing depends on
// column positions: the header row is found by its names (a symbol column, plus a quantity or a value column).
// Robinhood has no holdings export, only an account activity report; holdings are rebuilt from its buys and sells.
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------------------------- CSV
  function detectDelimiter(text) {
    const lines = text.split(/\r?\n/).slice(0, 40).filter((l) => l.trim());
    let best = ",", bestScore = -1;
    for (const d of [",", "\t", ";"]) {
      const counts = lines.map((l) => splitLine(l, d).length).filter((n) => n > 1);
      if (!counts.length) continue;
      //the delimiter that gives many lines the same, larger number of fields
      const mode = counts.sort((a, b) => counts.filter((x) => x === b).length - counts.filter((x) => x === a).length)[0];
      const score = counts.filter((x) => x === mode).length * Math.min(mode, 12);
      if (score > bestScore) { best = d; bestScore = score; }
    }
    return best;
  }

  function splitLine(line, d) {
    return parseCSV(line, d)[0] || [];
  }

  // RFC 4180: quoted fields, "" for a quote, delimiters and line breaks inside quotes
  function parseCSV(text, d) {
    const rows = [];
    let row = [], field = "", quoted = false, i = 0;
    const n = text.length;
    while (i < n) {
      const c = text[i];
      if (quoted) {
        if (c === '"') {
          if (text[i + 1] === '"') { field += '"'; i += 2; continue; }
          quoted = false; i++; continue;
        }
        field += c; i++; continue;
      }
      if (c === '"' && field.trim() === "") { quoted = true; field = ""; i++; continue; }
      if (c === d) { row.push(field); field = ""; i++; continue; }
      if (c === "\r") { i++; continue; }
      if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; i++; continue; }
      field += c; i++;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows.map((r) => r.map((x) => x.trim()));
  }

  // "$1,234.56", "+12.3%", "(45.00)", "--", "n/a" -> number or null
  // decimalComma: European files ("2 412,00", "1.234,56"), which also use ";" between fields
  function toNumber(s, decimalComma = false) {
    if (s == null) return null;
    let t = String(s).trim();
    if (decimalComma) t = t.replace(/[\s.](?=\d{3}\b)/g, "").replace(",", ".");
    if (!t || /^(--|-|n\/?a|none|null)$/i.test(t)) return null;
    let neg = false;
    if (/^\(.*\)$/.test(t)) { neg = true; t = t.slice(1, -1); }
    t = t.replace(/[$€£\s,%]/g, "").replace(/^\+/, "");
    if (t.startsWith("-")) { neg = !neg; t = t.slice(1); }
    if (!/^\d*\.?\d+(e[+-]?\d+)?$/i.test(t)) return null;
    const v = parseFloat(t);
    return isFinite(v) ? (neg ? -v : v) : null;
  }

  // ---------------------------------------------------------------------------------------------- columns
  const norm = (h) => String(h || "").toLowerCase().replace(/\s+/g, " ").trim();
  const COLS = {
    symbol: (h) => /^(symbol|ticker|sym|symbol\/cusip|sym\/cusip|security symbol|stock symbol)\b/.test(h) || h === "instrument",
    quantity: (h) => /^(quantity|qty|shares|units|share quantity|position|no\. of shares|number of shares|qty \(quantity\))\b/.test(h),
    value: (h) => /(current value|market value|mkt val|total value|position value|market val|^value\b|value \(\$\)|^value \$|^mkt value|ending value)/.test(h),
    price: (h) => /^(last price|price|share price|last|current price|closing price|market price|mark)\b/.test(h) && !/change|chng|paid/.test(h),
    name: (h) => /^(description|investment name|name|security|security description|instrument name|company)\b/.test(h),
    code: (h) => /^(trans code|transaction type|trans type)\b/.test(h),
  };

  function findColumns(cells) {
    const h = cells.map(norm);
    const pick = (test) => { const i = h.findIndex(test); return i >= 0 ? i : null; };
    return { symbol: pick(COLS.symbol), quantity: pick(COLS.quantity), value: pick(COLS.value), price: pick(COLS.price),
             name: pick(COLS.name), code: pick(COLS.code) };
  }

  // ---------------------------------------------------------------------------------------------- what to set aside
  const MONEY_MARKET = new Set(["SPAXX", "FDRXX", "FZFXX", "SPRXX", "FZDXX", "FTEXX", "SWVXX", "SNVXX", "SNSXX", "SWTXX", "VMFXX",
    "VMRXX", "VUSXX", "VMSXX", "TTTXX", "CORE", "CASH", "USD", "MMDA", "QACDS"]);
  function setAside(symbol, name) {
    const s = symbol.toUpperCase(), d = (name || "").toUpperCase();
    if (!s) return "no symbol";
    if (/^(ACCOUNT )?TOTALS?$|^GRAND TOTAL|ACCOUNT TOTAL/.test(s) || /^(ACCOUNT )?TOTAL$/.test(d)) return "a total row";
    if (/PENDING/.test(s) || /PENDING ACTIVITY/.test(d)) return "pending activity";
    if (s.endsWith("**") || MONEY_MARKET.has(s.replace(/\*+$/, "")) || /CASH|MONEY MARKET|SWEEP|CORE POSITION|FDIC/.test(s) ||
        /^(CASH|MONEY MARKET)|MONEY MARKET FUND|CASH & CASH INVESTMENTS|BANK SWEEP|CORE POSITION/.test(d)) return "cash or a money-market fund";
    //options: OCC-style symbols (AAPL240119C00150000, -AAPL240119C150) or a description naming a call or put
    if (/^-?[A-Z]{1,6}\s*\d{6}[CP]\d/.test(s) || /\b(CALL|PUT)\b/.test(d) && /\d{2}\/\d{2}\/\d{2,4}|\$\d/.test(d) || /\s\d+(\.\d+)?\s?[CP]$/.test(s))
      return "an option (not supported yet)";
    if (!/^[A-Z][A-Z0-9]{0,5}([.\-/][A-Z]{1,2})?$/.test(s.replace(/\*+$/, ""))) return "not a stock or fund symbol";
    return null;
  }
  //Yahoo writes share classes with a hyphen: BRK.B and BRK/B become BRK-B
  const cleanSymbol = (s) => String(s || "").toUpperCase().replace(/\*+$/, "").trim().replace(/[./]([A-Z]{1,2})$/, "-$1");

  // ---------------------------------------------------------------------------------------------- brokers
  function guessBroker(filename, rows, cols, header) {
    const f = (filename || "").toLowerCase();
    const top = rows.slice(0, 3).map((r) => r.join(" ")).join(" ").toLowerCase();
    const h = header.map(norm);
    if (cols.code != null) return "Robinhood (account activity report)";
    if (/portfolio_positions/.test(f) || h.includes("account name") && h.includes("current value")) return "Fidelity";
    if (/positions for (account|all-accounts)/.test(top) || h.some((x) => /mkt val \(market value\)|qty \(quantity\)/.test(x))) return "Charles Schwab";
    if (/ofxdownload/.test(f) || h.includes("investment name") && h.includes("total value")) return "Vanguard";
    if (/portfoliodownload/.test(f) || h.some((x) => x === "value $" || x === "price paid $")) return "E*TRADE";
    return null;
  }

  // Robinhood: net shares per instrument from the activity report. Codes: Buy, Sell; REC (shares received); SPL/SPR
  // (split adjustments, quantity as given); SOFF (spin-off shares); others (dividends, deposits, fees) do not change shares
  function robinhood(rows, start, cols) {
    const held = new Map(), names = new Map(), notes = [];
    let earliest = null;
    for (const r of rows.slice(start + 1)) {
      const sym = (r[cols.symbol] || "").trim(), code = (r[cols.code] || "").trim().toUpperCase();
      if (!sym) continue;
      const q = toNumber(r[cols.quantity]);
      if (q == null) continue;
      const d = r[0];
      if (d && (!earliest || new Date(d) < new Date(earliest))) earliest = d;
      let delta = 0;
      if (code === "BUY" || code === "REC" || code === "SOFF" || code === "SPL" || code === "SPR") delta = Math.abs(q) * (code === "SPR" && q < 0 ? -1 : 1);
      else if (code === "SELL") delta = -Math.abs(q);
      else continue;
      held.set(sym, (held.get(sym) || 0) + delta);
      if (cols.name != null && r[cols.name]) names.set(sym, r[cols.name].split("\n")[0]);
    }
    const positions = [];
    for (const [s, q] of held) if (q > 1e-6) positions.push({ symbol: cleanSymbol(s), name: names.get(s) || "", quantity: +q.toFixed(6), price: null, value: null });
    notes.push(`Rebuilt from buys and sells${earliest ? ` since ${earliest}` : ""}. The report needs to start when the account was opened, or older holdings will be missing.`);
    return { positions, notes };
  }

  function fromRows(rows, filename, decimalComma = false) {
    const num = (x) => toNumber(x, decimalComma);
    //the header: the first row with a symbol column and a quantity or value column
    let start = -1, cols = null;
    for (let i = 0; i < Math.min(rows.length, 60); i++) {
      const c = findColumns(rows[i]);
      if (c.symbol != null && (c.quantity != null || c.value != null)) { start = i; cols = c; break; }
    }
    if (start < 0) return null;
    const header = rows[start];
    const broker = guessBroker(filename, rows, cols, header);
    if (cols.code != null && cols.quantity != null) {
      const r = robinhood(rows, start, cols);
      return finish(broker, r.positions, [], r.notes);
    }
    const positions = [], skipped = [];
    for (const r of rows.slice(start + 1)) {
      if (!r.some((x) => x)) { if (positions.length) break; else continue; }          //a blank line ends the table
      const again = findColumns(r);
      if (again.symbol != null && (again.quantity != null || again.value != null)) break; //a second table (Vanguard)
      if (r.length < 2 || r.filter((x) => x).length < 2) continue;                       //disclaimers, footnotes
      const raw = r[cols.symbol] || "", name = cols.name != null ? r[cols.name] || "" : "";
      const why = setAside(raw.trim(), name);
      if (why) { if (raw.trim() || name) skipped.push({ symbol: raw.trim() || name.slice(0, 30), reason: why }); continue; }
      const quantity = cols.quantity != null ? num(r[cols.quantity]) : null;
      let value = cols.value != null ? num(r[cols.value]) : null;
      const price = cols.price != null ? num(r[cols.price]) : null;
      if (value == null && quantity != null && price != null) value = quantity * price;
      if ((quantity == null || quantity === 0) && (value == null || value === 0)) { skipped.push({ symbol: raw.trim(), reason: "no quantity or value" }); continue; }
      positions.push({ symbol: cleanSymbol(raw), name, quantity, price, value });
    }
    return finish(broker, positions, skipped, []);
  }

  //one line per symbol: the same stock in several accounts is added up
  function finish(broker, positions, skipped, notes) {
    const by = new Map();
    for (const p of positions) {
      const o = by.get(p.symbol);
      if (!o) { by.set(p.symbol, { ...p }); continue; }
      //rounded so two accounts' 71.465 + 0.5 does not come out as 71.96500000000001
      o.quantity = o.quantity != null || p.quantity != null ? Math.round(((o.quantity || 0) + (p.quantity || 0)) * 1e8) / 1e8 : null;
      o.value = o.value != null || p.value != null ? Math.round(((o.value || 0) + (p.value || 0)) * 100) / 100 : null;
      o.name = o.name || p.name;
    }
    const out = [...by.values()];
    if (out.length < positions.length) notes.push(`${positions.length - out.length} holdings appeared in more than one account and were added together.`);
    return { broker, positions: out, skipped, notes };
  }

  // ---------------------------------------------------------------------------------------------- free text
  // A pasted table, or the text a screenshot reader found. Each line is searched for a symbol and its numbers; a line
  // with only numbers belongs to the symbol above it (phone apps put "10 shares" under the ticker).
  const NOT_TICKERS = new Set(["USD", "ETF", "INC", "CORP", "CO", "THE", "AND", "LLC", "LTD", "CLASS", "FUND", "SHARES", "SHARE", "SH",
    "TOTAL", "CASH", "VALUE", "PRICE", "QTY", "DAY", "ALL", "BUY", "SELL", "NEW", "ADR", "PLC", "NA", "US", "AM", "PM", "ET", "YTD",
    "ADD", "EDIT", "SEE", "MORE", "LESS", "TODAY", "WEEK", "MONTH", "YEAR", "MAX", "OK", "IRA", "ROTH", "MY", "STOCKS", "STOCK", "LIST",
    "A", "I", "AN", "OF", "IN", "ON", "AT", "TO", "BY", "OR", "VS", "Q", "X", "GAIN", "LOSS", "RETURN", "AVG", "COST", "NET", "INVESTING"]);
  //real tickers that are also everyday words (Costco, Cloudflare, Allstate...): a symbol only when alone on its line
  //or first on a line with an amount (Experiment 35 lost COST this way)
  const WORD_TICKERS = new Set(["COST", "NET", "ALL", "MAX", "NEW", "SEE", "DAY", "ADD", "ON", "ET", "AM"]);
  //a line that starts like this is not part of the holding above it ("Cash $512.20" was added to the last stock)
  const NOT_HOLDING = /^(cash|buying power|total|account value|portfolio value|money market|sweep|pending|margin|options?)\b/i;
  const MONEY_RE = /(-?\$\s?[\d,]*\.?\d+|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d{1,4}\b|\b\d+\b)/g;
  //shares x price = value, within a cent a share: tells the three apart on a table row with no "shares" word
  function triple(nums) {
    for (const v of nums) for (const q of nums) for (const p of nums) {
      if (q === v || p === v || q === p || q <= 0 || p <= 0) continue;
      if (Math.abs(q * p - v) <= 0.006 * Math.max(1, q) + 0.005 * v / 100) return { quantity: q, price: p, value: v };
    }
    return null;
  }
  function parseText(text, known, opts) {
    const knownSet = known && known.length ? new Set(known.map((k) => k.toUpperCase())) : null;
    const ocr = !!(opts && opts.ocr);
    //a table copied from a broker's site keeps its tabs: read it like a file. Not a screenshot's: a cell the reader
    //missed shifts the columns, so its rows are read one by one instead (Experiment 35)
    if (!ocr && (text.match(/\t/g) || []).length >= 4) {
      const t = fromRows(parseCSV(text, "\t"), "");
      if (t && t.positions.length) return { ...t, broker: t.broker || "pasted table" };
    }
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const found = [], skipped = [];
    let cur = null;
    const flush = () => { if (cur && (cur.quantity != null || cur.value != null)) found.push(cur); else if (cur) skipped.push({ symbol: cur.symbol, reason: "no amount found" }); cur = null; };
    for (const line of lines) {
      if (NOT_HOLDING.test(line)) { flush(); continue; }
      let tokens = line.replace(/[|•·]/g, " ").split(/\s+/).map((t) => t.replace(/^[^A-Za-z]+|[^A-Za-z.\-]+$/g, ""));
      //the screenshot reader doubles a lone capital now and then: "Vv" for V
      if (ocr && tokens.length === 1 && /^([A-Z])([a-z])$/.test(tokens[0]) && tokens[0][0].toLowerCase() === tokens[0][1]) tokens = [tokens[0][0]];
      const hasAmount = /\d/.test(line);
      const sym = tokens.find((t, i) => /^[A-Z]{1,5}([.\-][A-Z])?$/.test(t) && (!knownSet || knownSet.has(cleanSymbol(t))) &&
        (!NOT_TICKERS.has(t) || (WORD_TICKERS.has(t) && i === 0 && (tokens.length === 1 || hasAmount))));
      const shares = /(-?[\d,]*\.?\d+)\s*(shares?|sh\b|units?)/i.exec(line);
      const money = [...line.matchAll(/(-?\$\s?[\d,]*\.?\d+|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d{2}\b)/g)]
        .filter((m) => !/%/.test(line.slice(m.index + m[0].length, m.index + m[0].length + 1)))
        .map((m) => toNumber(m[0])).filter((x) => x != null && x > 0);
      if (sym) {
        flush();
        if (setAside(cleanSymbol(sym), line)) { skipped.push({ symbol: sym, reason: setAside(cleanSymbol(sym), line) }); continue; }
        cur = { symbol: cleanSymbol(sym), name: "", quantity: null, price: null, value: null };
      }
      if (!cur) continue;
      //a second share count, or a second complete row, under one symbol means a holding whose symbol was not read:
      //set it aside rather than add its value to the holding above
      const rowNums = [...line.matchAll(MONEY_RE)].filter((m) => !/%/.test(line.slice(m.index + m[0].length, m.index + m[0].length + 1)))
        .map((m) => toNumber(m[0])).filter((x) => x != null && x > 0);
      //once a holding has its shares and value, more amounts with no symbol belong to a holding whose symbol was not read
      //(it is set aside if a share count turns up) or are a daily change (ignored); either way not added above
      if (!sym && cur.quantity != null && cur.value != null && (shares || rowNums.length)) {
        if (shares || triple(rowNums)) skipped.push({ symbol: "?", reason: "a holding whose symbol could not be read (" + line.replace(/\t/g, " ").slice(0, 40) + "): add it by hand" });
        continue;
      }
      if (shares && cur.quantity == null) cur.quantity = toNumber(shares[1]);
      if (cur.quantity == null && !shares) {
        //a table row: plain numbers that multiply out (shares x price = value) say which is which
        const t = triple(rowNums);
        if (t) { cur.quantity = t.quantity; cur.price = t.price; cur.value = t.value; continue; }
      }
      //the largest dollar amount on a holding's lines is taken as its value (price and daily change are smaller)
      const big = money.filter((x) => !(shares && x === toNumber(shares[1])));
      if (big.length) cur.value = Math.max(cur.value || 0, ...big);
    }
    flush();
    return finish(knownSet ? "screenshot or pasted text" : "pasted text", found, skipped,
      found.length ? ["Read from text: check each line before using it."] : []);
  }

  function parseFile(text, filename) {
    text = String(text || "").replace(/^\uFEFF/, "");
    const d = detectDelimiter(text);
    const rows = parseCSV(text, d);
    const r = fromRows(rows, filename, d === ";");
    if (r && (r.positions.length || r.skipped.length)) return r;
    return { broker: null, positions: [], skipped: [], notes: ["No holdings table found: the file needs a symbol column and a quantity or value column."] };
  }

  const api = { parseFile, parseText, parseCSV, detectDelimiter, toNumber, cleanSymbol, setAside };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.QreImport = api;
})(typeof window !== "undefined" ? window : globalThis);
