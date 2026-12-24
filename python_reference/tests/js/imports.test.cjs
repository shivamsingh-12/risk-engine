// Phase 30: reading broker exports, pasted tables and screenshot text (static/imports.js). Run: node --test tests/js
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const Q = require("../../qre/web/static/imports.js");

const read = (f) => fs.readFileSync(path.join(__dirname, "fixtures", f), "utf8");
const bySym = (r) => Object.fromEntries(r.positions.map((p) => [p.symbol, p]));
const reasons = (r) => Object.fromEntries(r.skipped.map((s) => [s.symbol, s.reason]));

test("numbers in the forms brokers write them", () => {
  assert.equal(Q.toNumber("$1,234.56"), 1234.56);
  assert.equal(Q.toNumber("+12.30%"), 12.3);
  assert.equal(Q.toNumber("($1,050.50)"), -1050.5);
  assert.equal(Q.toNumber("$-150.00"), -150);
  assert.equal(Q.toNumber("-$0.12"), -0.12);
  for (const x of ["--", "", "n/a", "N/A", "abc", null]) assert.equal(Q.toNumber(x), null);
  assert.equal(Q.toNumber("2 412,00", true), 2412);
  assert.equal(Q.toNumber("1.234,56", true), 1234.56);
});

test("CSV with quotes, embedded commas and line breaks", () => {
  const rows = Q.parseCSV('a,"b, c","line\none",""\n1,"say ""hi""",3,4\n', ",");
  assert.deepEqual(rows, [["a", "b, c", "line\none", ""], ["1", 'say "hi"', "3", "4"]]);
  assert.equal(Q.detectDelimiter("x;y;z\n1;2;3\n4;5;6"), ";");
  assert.equal(Q.detectDelimiter("x\ty\tz\n1\t2\t3"), "\t");
});

test("Fidelity: two accounts added up; cash, pending activity and options set aside", () => {
  const r = Q.parseFile(read("Portfolio_Positions_Dec-22-2026.csv"), "Portfolio_Positions_Dec-22-2026.csv");
  assert.equal(r.broker, "Fidelity");
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["AAPL", "BRK-B", "FXAIX", "VTI"]);
  assert.equal(p.AAPL.quantity, 50);
  assert.equal(p.AAPL.value, 12705);                 // 10,164 + 2,541, from the two accounts
  assert.equal(p.VTI.value, 17340.42);
  assert.equal(p["BRK-B"].quantity, 12);              // BRK.B written the way price sources use it
  const why = reasons(r);
  assert.equal(why["SPAXX**"], "cash or a money-market fund");
  assert.equal(why["Pending Activity"], "pending activity");
  assert.equal(why["-AAPL270115C300"], "an option (not supported yet)");
  assert.ok(r.notes.some((n) => /more than one account/.test(n)));
});

test("Schwab: title line, long column names, cash and the account total set aside", () => {
  const r = Q.parseFile(read("Individual-Positions-2026-12-22.csv"), "Individual-Positions-2026-12-22.csv");
  assert.equal(r.broker, "Charles Schwab");
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["JNJ", "MSFT", "SCHD"]);
  assert.equal(p.MSFT.value, 12807.5);
  assert.equal(p.SCHD.quantity, 300);
  const why = reasons(r);
  assert.equal(why.SWVXX, "cash or a money-market fund");
  assert.equal(why["Cash & Cash Investments"], "cash or a money-market fund");
  assert.equal(why["Account Total"], "a total row");
});

test("Vanguard: the holdings table only, not the transactions after it", () => {
  const r = Q.parseFile(read("OfxDownload.csv"), "OfxDownload.csv");
  assert.equal(r.broker, "Vanguard");
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["BND", "VTIAX", "VTSAX"]);
  assert.equal(p.BND.quantity, 75);                  // not 85: the later Buy row is a transaction
  assert.equal(p.VTSAX.value, 32054.55);
  assert.equal(reasons(r).VMFXX, "cash or a money-market fund");
});

test("E*TRADE: summary lines above, cash and total below", () => {
  const r = Q.parseFile(read("PortfolioDownload.csv"), "PortfolioDownload.csv");
  assert.equal(r.broker, "E*TRADE");
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["KO", "NVDA", "XOM"]);
  assert.equal(p.NVDA.value, 10944);
  const why = reasons(r);
  assert.equal(why.CASH, "cash or a money-market fund");
  assert.equal(why.TOTAL, "a total row");
});

test("Robinhood: holdings rebuilt from buys, sells and splits; dividends and deposits ignored", () => {
  const r = Q.parseFile(read("Robinhood_activity.csv"), "Robinhood_activity.csv");
  assert.equal(r.broker, "Robinhood (account activity report)");
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["AAPL", "AMD", "NVDA", "TSLA"]);
  assert.equal(p.AAPL.quantity, 15);
  assert.equal(p.TSLA.quantity, 4);                  // 6 bought, 2 sold
  assert.equal(p.NVDA.quantity, 33);                 // 3, then 27 more from the 10-for-1 split, then 3
  assert.equal(p.AMD.value, null);                   // only share counts: prices are looked up afterwards
  assert.ok(r.notes.some((n) => /since 01\/15\/2026/.test(n) && /opened/.test(n)));
});

test("a plain semicolon file with European numbers", () => {
  const r = Q.parseFile(read("generic_semicolon.csv"), "my_holdings.csv");
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["AMZN", "GOOGL", "META"]);
  assert.equal(p.GOOGL.value, 2412);
  assert.equal(p.META.value, 5280.4);
});

test("a table copied from a broker's web page (tabs)", () => {
  const pasted = "Symbol\tName\tShares\tPrice\tMarket Value\nAAPL\tApple Inc\t10\t$254.10\t$2,541.00\nV\tVisa Inc\t4\t$340.00\t$1,360.00\nTotal\t\t\t\t$3,901.00\n";
  const r = Q.parseText(pasted);
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["AAPL", "V"]);
  assert.equal(p.V.value, 1360);
});

test("screenshot text from a phone app: symbol on one line, shares and value below", () => {
  const ocr = ["Investing", "$24,610.55", "Stocks", "AAPL", "15 shares", "$3,811.50", "NVDA  33 shares  $6,019.20",
               "Tesla", "TSLA", "4 shares $1,640.00", "+2.41%", "Cash  $512.20", "SPY 10 shares 6,850.10"].join("\n");
  const r = Q.parseText(ocr, ["AAPL", "NVDA", "TSLA", "SPY", "MSFT"]);
  const p = bySym(r);
  assert.deepEqual(Object.keys(p).sort(), ["AAPL", "NVDA", "SPY", "TSLA"]);
  assert.equal(p.AAPL.quantity, 15);
  assert.equal(p.AAPL.value, 3811.5);
  assert.equal(p.NVDA.value, 6019.2);
  assert.equal(p.TSLA.quantity, 4);
  assert.equal(p.SPY.value, 6850.1);
});

test("a file with no holdings table says so", () => {
  const r = Q.parseFile("Date,Description,Amount\n2026-01-01,Coffee,4.50\n", "bank.csv");
  assert.equal(r.positions.length, 0);
  assert.match(r.notes[0], /No holdings table/);
});
