// Phase 24: check the page the way a visitor uses it, in a real browser.
//
//   cd deploy && npm install --no-save playwright@1.63.0 axe-core@4.14.1 && npx playwright install chromium
//   node ui_check.mjs http://localhost:8000
//
// Checks: the guided flow (Phase 28: welcome, settings, a story of cards: chapters on desktop, one card at a time on a phone), remembered settings and
// the dark theme (Phase 29), importing from a file, a pasted table and a screenshot (Phase 30), sliders
// recomputed in the page by WebAssembly (Phase 31), the portfolio weather (Phase 32), the track record (Phase 33), the factor
// breakdown (Phase 34), the link network (Phase 35), the playable
// explainers (Phase 36), riding out a bad month, the comfort slider and watching a portfolio (Phase 37), sharing a card as a picture and a link and a swipe that follows the finger (Phase 38), what selling in a hurry costs (Phase 42), the plain-English summary, explanations open and close, the tabs switch, the Simple /
// Expert choice survives a reload, the ticker box finds companies by name, the glossary searches, phones see the
// answer before the form, the browser logs no errors, and axe-core finds no serious accessibility problems.
// Exit code 0 if every check passes.
import { createRequire } from "node:module";
import { chromium } from "playwright";

const require = createRequire(import.meta.url);
const AXE = require("fs").readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
const url = (process.argv[2] || "http://localhost:8000").replace(/\/$/, "") + "/";
const failed = [];
let errors = [];

async function check(name, fn) {
  const t0 = Date.now();
  try {
    const note = (await fn()) || "";
    console.log(`ok   ${name.padEnd(42)} ${String(Date.now() - t0).padStart(6)} ms  ${note}`);
  } catch (e) {
    failed.push(name);
    console.log(`FAIL ${name.padEnd(42)} ${String(Date.now() - t0).padStart(6)} ms  ${String(e.message || e).split("\n")[0]}`);
  }
}

const must = (cond, msg) => { if (!cond) throw new Error(msg); };

async function axe(page, label) {
  await page.addScriptTag({ content: AXE });
  const res = await page.evaluate(async () => (await window.axe.run(document, { runOnly: ["wcag2a", "wcag2aa"] })).violations
    .map((v) => ({ id: v.id, impact: v.impact, nodes: v.nodes.length })));
  const bad = res.filter((v) => v.impact === "serious" || v.impact === "critical");
  must(!bad.length, `${label}: ${bad.map((v) => `${v.id} (${v.impact}, ${v.nodes})`).join(", ")}`);
  return res.length ? `${label}: minor only (${res.map((v) => v.id).join(", ")})` : `${label}: none`;
}

const browser = await chromium.launch();
// bypassCSP lets the test inject axe-core; the page's own Content-Security-Policy (rightly) forbids inline scripts
const context = await browser.newContext({ viewport: { width: 1440, height: 950 }, bypassCSP: true, reducedMotion: "reduce" });   // no animations mid-measurement
const page = await context.newPage();
const watch = (p) => { p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); }); p.on("pageerror", (e) => errors.push(String(e))); };
watch(page);

// Phase 28: the site opens on a guided flow (portfolio, two settings, a story one card at a time, then the full view)
await check("the site opens on a choice of portfolio", async () => {
  await page.goto(url);
  await page.getByRole("heading", { name: /could lose on a bad day, and why, in under a minute/ }).waitFor({ timeout: 90000 });
  await page.locator(".pcard:not(.skeleton)").waitFor({ timeout: 30000 });      // the preview shows a real example
  const presets = await page.locator(".preset").count();
  must(presets >= 3, `only ${presets} presets`);
  return await axe(page, "welcome");
});

await check("two settings, then the story told in chapters", async () => {
  await page.locator(".preset").first().click();
  await page.getByRole("heading", { name: "Two quick questions" }).waitFor();
  must(await page.getByRole("radio", { name: /Cautious/ }).first().getAttribute("aria-checked") === "true", "Cautious is not the default");
  await axe(page, "settings");
  await page.getByRole("button", { name: "Show me →" }).click();
  await page.locator(".card").first().waitFor({ timeout: 90000 });
  must(/\$[\d,]+/.test(await page.locator(".card .big").first().innerText()), "the first card has no dollar figure");
  //on a wide screen the story is one scroll of numbered chapters; the one in the middle of the screen is in focus
  const chapters = await page.locator(".chapters > li").count();
  must(chapters >= 7, `only ${chapters} chapters`);
  const active = async () => Number(await page.locator(".chapters > li[aria-current=step]").getAttribute("data-k"));
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(() => document.querySelector(".chapters > li[aria-current=step]")?.dataset.k === "1");
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(() => document.querySelector(".chapters > li[aria-current=step]")?.dataset.k === "0");
  must(await active() === 0 && (await page.locator(".card.on").count()) === 1, "not exactly one card in focus");
  //scrolling moves the focus too (once the step's own scroll has settled)
  await page.waitForTimeout(400);
  await page.locator(".chapters > li").nth(3).scrollIntoViewIfNeeded();
  await page.mouse.wheel(0, 200);
  await page.waitForFunction(() => Number(document.querySelector(".chapters > li[aria-current=step]")?.dataset.k) > 0);
  const marker = await page.locator(".chapters > li").nth(0).locator("span").first().innerText();
  must(marker === "01", `first chapter marker ${marker}`);
  await axe(page, "story chapters");
  await page.getByRole("tab", { name: "What next" }).click();
  await page.getByRole("button", { name: "Explore everything →" }).click();
  return `${chapters} chapters, focus follows keys and scrolling`;
});

await check("the story ends in the full view, with the same numbers", async () => {
  const sum = page.getByRole("region", { name: "In plain terms" });
  await sum.waitFor({ timeout: 90000 });
  const text = await sum.innerText();
  must(/could lose about \$[\d,]+/.test(text), "no dollar answer in the summary");
  await page.getByText("would lose about", { exact: false }).waitFor({ timeout: 60000 });   // the crisis replay arrives
  return text.match(/could lose about \$[\d,]+/)[0];
});

await check("explanations open and close", async () => {
  await page.getByRole("button", { name: "Bad day" }).click();
  const pop = page.getByRole("dialog", { name: "Value at Risk (VaR)" });
  await pop.waitFor();
  await page.keyboard.press("Escape");
  await pop.waitFor({ state: "detached" });
});

await check("tabs switch and keep one panel visible", async () => {
  for (const name of ["Risk detail", "Stress tests", "Options", "Improve", "Live", "Overview"]) {
    await page.getByRole("tab", { name }).click();
    must((await page.locator('[role="tabpanel"]:not([hidden])').count()) === 1, `${name}: not exactly one panel visible`);
    must(await page.getByRole("tab", { name, selected: true }).isVisible(), `${name}: not selected`);
  }
  await page.getByRole("tab", { name: "Overview" }).press("ArrowRight");
  must(await page.getByRole("tab", { name: "Risk detail", selected: true }).isVisible(), "arrow keys do not move between tabs");
});

await check("options price and show every method", async () => {
  await page.getByRole("tab", { name: "Options" }).click();
  const panel = page.locator("#panel-options");
  await panel.getByText("On a bad day, the worst 1 in 100, it could lose").waitFor({ timeout: 60000 });
  await panel.getByRole("button", { name: "Sell covered calls" }).click();
  await panel.getByRole("button", { name: "Analyze with options" }).click();
  await panel.getByText("Short 1", { exact: false }).first().waitFor({ timeout: 60000 });
  const rows = await panel.locator("tbody").nth(1).locator("tr").count();
  must(rows === 3, `Simple mode should show 3 methods, shows ${rows}`);
  await page.getByRole("tab", { name: "Overview" }).click();
  return (await panel.getByText(/could lose about \$[\d,]+/).first().innerText()).match(/\$[\d,]+/)[0];
});

await check("Expert shows the model tables, and stays", async () => {
  await page.getByRole("tab", { name: "Risk detail" }).click();
  must(!(await page.getByText("Next-day risk by model").isVisible()), "model table visible in Simple mode");
  await page.getByRole("button", { name: "Expert" }).click();
  await page.getByText("Next-day risk by model").waitFor();
  await page.reload();
  await page.getByRole("button", { name: "Expert", pressed: true }).waitFor({ timeout: 90000 });
  await page.getByRole("button", { name: "Simple" }).click();
});

await check("ticker box finds companies by name", async () => {
  const box = page.getByRole("combobox", { name: "holding 1 ticker" });
  await box.fill("micro");
  await page.getByRole("option", { name: /MSFT/ }).click();
  must((await box.inputValue()) === "MSFT", "choosing the suggestion did not set MSFT");
  await page.getByText("Microsoft", { exact: true }).waitFor();
});

await check("glossary opens and searches", async () => {
  await page.getByRole("button", { name: "Glossary" }).click();
  const drawer = page.getByRole("dialog", { name: "Glossary" });
  await drawer.getByRole("searchbox").fill("shortfall");
  must((await drawer.locator("dt").count()) >= 1, "no term found for 'shortfall'");
  await page.keyboard.press("Escape");
  await drawer.waitFor({ state: "detached" });
});

await check("an account saves a portfolio and runs a backtest job (Phase 26)", async () => {
  const name = "ui" + Date.now().toString(36);
  await page.locator("header").getByRole("button", { name: "Sign in" }).click();
  await page.getByRole("button", { name: "No account? Create one" }).click();
  await axe(page, "sign-up dialog");
  await page.fill("#a-name", name); await page.fill("#a-pw", "ui check password 26");
  await page.getByRole("button", { name: "Create account" }).click();
  await page.getByRole("button", { name: name + " ▾" }).waitFor();
  await page.getByRole("button", { name: "Save…" }).click();
  await page.getByLabel("portfolio name").fill("UI check");
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await page.getByText("Saved.").waitFor();
  await page.getByRole("tab", { name: "Risk detail" }).click();
  await page.getByRole("button", { name: "Run backtest" }).click();
  await page.getByText("Traffic light").waitFor({ timeout: 150000 });
  await page.getByRole("button", { name: name + " ▾" }).click();
  const drawer = page.getByRole("dialog", { name: "Your account" });
  await drawer.getByRole("button", { name: "UI check", exact: true }).waitFor();
  await drawer.getByText("done").waitFor();
  await axe(page, "account drawer");
  await drawer.getByRole("button", { name: "Delete account…" }).click();
  await drawer.getByLabel(/Password, to delete/).fill("ui check password 26");
  await drawer.getByRole("button", { name: "Delete for good" }).click();
  await page.locator("header").getByRole("button", { name: "Sign in" }).waitFor();
  await page.getByRole("tab", { name: "Overview" }).click();
});

await check("accessibility, desktop", async () => axe(page, "desktop"));

await check("phones see the answer before the form", async () => {
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, bypassCSP: true, reducedMotion: "reduce" });
  watch(phone);
  await phone.goto(url + "#overview");               //a link to a tab skips the guided flow
  const sum = phone.getByRole("region", { name: "In plain terms" });
  await sum.waitFor({ timeout: 90000 });
  const top = (await sum.boundingBox()).y;
  must(top < 844, `summary starts ${Math.round(top)} px down, below the first screen`);
  must(await phone.getByRole("button", { name: "Edit" }).isVisible(), "the form did not fold away");
  must(await phone.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), "page scrolls sideways");
  const note = await axe(phone, "phone");
  await phone.close();
  return `summary at ${Math.round(top)} px; ${note}`;
});

await check("the story fits a phone", async () => {
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, bypassCSP: true, hasTouch: true, reducedMotion: "reduce" });
  watch(phone);
  await phone.goto(url);
  await phone.locator(".preset").nth(2).click();
  await phone.getByRole("button", { name: "Show me →" }).click();
  const big = phone.locator(".card .big").first();
  await big.waitFor({ timeout: 90000 });
  const y = (await big.boundingBox()).y;
  must(y < 600, `the first number is ${Math.round(y)} px down`);
  must(await phone.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), "story scrolls sideways");
  const note = await axe(phone, "phone story");
  await phone.close();
  return `number at ${Math.round(y)} px; ${note}`;
});

// Phase 29: one button from the landing to a story; the amount can be changed inside the story
await check("one click to an example; the amount changes inside the story", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  const big = page.locator(".card.on .big span").first();
  await big.waitFor({ timeout: 90000 });
  await page.waitForTimeout(300);
  const before = Number((await big.innerText()).replace(/[^0-9.]/g, ""));
  await page.locator(".storyplan").click();
  await page.getByRole("button", { name: "$10,000" }).click();
  await page.getByRole("button", { name: "Update the story" }).click();
  await page.locator(".storyplan", { hasText: "$10,000" }).waitFor({ timeout: 90000 });
  await page.waitForTimeout(300);
  const after = Number((await page.locator(".card.on .big span").first().innerText()).replace(/[^0-9.]/g, ""));
  must(before > 0 && Math.abs(after / before - 0.1) < 0.002, `bad day ${before} at $100,000 became ${after} at $10,000`);
  return `$${before.toLocaleString()} → $${after.toLocaleString()}`;
});

// Phase 29: settings are remembered, and the dark theme passes the same accessibility checks
await check("settings and the last portfolio are remembered; dark theme is accessible", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("radio", { name: "Dark" }).click();
  await page.getByRole("radio", { name: /Just the gist/ }).click();
  await page.getByRole("button", { name: "Close settings" }).click();
  await page.reload();
  must(await page.evaluate(() => document.documentElement.dataset.theme) === "dark", "dark theme not remembered");
  const resume = page.getByRole("region", { name: "Pick up where you left off" });
  await resume.waitFor();
  await axe(page, "landing, dark");
  await resume.getByRole("button").click();
  await page.locator(".card").first().waitFor({ timeout: 90000 });
  const dots = await page.locator(".dots .dot").count();
  must(dots <= 7, `gist story has ${dots} cards`);
  const note = await axe(page, "story card, dark");
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("button", { name: "Forget my settings and last portfolio" }).click();
  await page.getByRole("button", { name: "Close settings" }).click();
  must(await page.evaluate(() => !document.documentElement.dataset.theme), "forgetting kept the theme");
  return `gist: ${dots - 1} cards; ${note}`;
});

// Phase 31: drag a slider and the bad day is recomputed in the page, by the C++ kernel compiled to WebAssembly
await check("dragging a slider recomputes the bad day in the page", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: "Try a different mix" }).click();
  const big = page.locator(".wi-big");
  await big.waitFor({ timeout: 30000 });
  const kind = await page.evaluate(async () => (await QreEngine.load()).kind);
  must(kind === "webassembly", `engine is ${kind}`);
  const before = await big.innerText();
  let posts = 0;
  const count = (req) => { if (req.method() === "POST") posts++; };
  page.on("request", count);
  for (const v of ["70", "10", "45"]) await page.locator("#wi-0").fill(v);
  await page.waitForTimeout(200);
  page.off("request", count);
  const after = await big.innerText();
  must(after !== before, `the number stayed at ${before}`);
  must(posts === 0, `${posts} requests to the server while dragging`);
  const note = await axe(page, "sliders");
  return `${before} → ${after}, no requests; ${note}`;
});

// Phase 32: the portfolio's weather, from the engine's regime report
await check("the weather card forecasts five days from the regime model", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: /^Portfolio weather/ }).click();
  const days = await page.locator(".wxdays li").count();
  must(days === 5, `${days} forecast days`);
  const strip = await page.locator(".wxstrip").getAttribute("aria-label");
  must(/Calm \d+% of days/.test(strip), `strip label: ${strip}`);
  const chance = Number((await page.locator(".card.on .big span").first().innerText()).replace(/[^0-9]/g, ""));
  must(chance >= 34 && chance <= 100, `tomorrow's chance ${chance}%`);
  const note = await axe(page, "weather");
  return `${await page.locator(".card.on h2").innerText()}, ${chance}%; ${note}`;
});

// Phase 34: the factor breakdown, split market first, so every share is non-negative
await check("the drivers card splits the swings by factor", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  const tab = page.getByRole("tab", { name: /^Mostly/ });
  await tab.click();
  const vals = await page.locator(".fbar .fval").allInnerTexts();
  must(vals.length >= 2 && vals.every((v) => !v.startsWith("−")), `shares ${vals.join(" ")}`);
  const total = vals.reduce((a, v) => a + Number(v.replace("%", "")), 0);
  must(Math.abs(total - 100) <= vals.length, `shares add to ${total}%`);
  const note = await axe(page, "drivers");
  return `${await page.locator(".card.on h2").innerText()}: ${vals.join(", ")}; ${note}`;
});

// Phase 35: the link network switches between calm and rough days
await check("the link network shows calm and rough days", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: /holdings (move together|stay about)/ }).click();
  const net = page.locator("svg.net");
  const calm = await net.getAttribute("aria-label");
  await page.getByRole("radio", { name: "Rough days" }).click();
  const rough = await net.getAttribute("aria-label");
  must(calm !== rough && /average/.test(rough), `labels ${calm} / ${rough}`);
  must((await page.locator("svg.net line.link").count()) >= 1, "no links drawn");
  const note = await axe(page, "network");
  return `${calm.replace(/^Links between holdings on /, "")} → ${rough.replace(/^Links between holdings on /, "")}; ${note}`;
});

// Phase 36: "How we worked it out" can be played with: the days drop into a histogram and a slider moves the line
await check("the explainer drops the days in and moves the line", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.locator(".card.on").getByRole("button", { name: "▸ Play with it" }).click();
  const text = page.locator(".play p[aria-live]");
  await text.waitFor({ timeout: 10000 });
  const a = await text.innerText();
  await page.locator(".play input[type=range]").fill("0.95");
  const b = await text.innerText();
  must(a !== b && /past days lost more than the line/.test(b), `sentence ${b}`);
  const note = await axe(page, "explainer");
  return `${b.split(",")[0]}; ${note}`;
});

// Phase 37: a bad month and what holding on looked like, then comfort against reward, both from the same days
await check("riding out a bad month, and the comfort slider", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: "Could you ride out a bad month?" }).click();
  const holds = await page.locator(".hold").count();
  must(holds >= 3, `${holds} holding periods`);
  const downs = (await page.locator(".hold-v b").allInnerTexts()).map((x) => Number(x.replace("%", "")));
  must(downs.every((d) => d >= 0 && d <= 100) && downs[downs.length - 1] <= downs[0], `down shares ${downs.join(", ")}`);
  const month = await page.locator(".card.on .big span").first().innerText();
  await page.getByRole("tab", { name: "How much swing is right for you?" }).click();
  const bad = page.locator(".cm-grid b").first();
  await bad.waitFor({ timeout: 30000 });
  const b0 = await bad.innerText();
  let posts = 0;
  const count = (req) => { if (req.method() === "POST") posts++; };
  page.on("request", count);
  await page.locator("#cm-share").fill("60");
  await page.waitForTimeout(100);
  page.off("request", count);
  const b1 = await bad.innerText();
  const n = (x) => Number(x.replace(/[^0-9]/g, ""));
  must(n(b1) < n(b0), `bad day ${b0} → ${b1} with 60% in bonds`);
  must(posts === 0, `${posts} requests while sliding`);
  await page.getByRole("radio", { name: "Medium-term bonds" }).click();
  await page.locator(".cm-grid b").first().waitFor({ timeout: 30000 });
  const note = await axe(page, "comfort");
  return `bad month ${month}; ${downs.join("/")}% of holds down; bad day ${b0} → ${b1} at 60% bonds; ${note}`;
});

await check("watching a portfolio shows it on the welcome screen", async () => {
  await page.goto(url);
  await page.evaluate(() => localStorage.removeItem("qre-watch"));
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: "What next" }).click();
  await page.getByRole("radio", { name: "10%" }).click();
  await page.getByRole("button", { name: "Watch this portfolio" }).click();
  await page.getByText("Watching.").waitFor({ timeout: 30000 });
  const stored = await page.evaluate(() => JSON.parse(localStorage.getItem("qre-watch")));
  must(stored.length === 1 && stored[0].move === 0.1 && stored[0].base.bad > 0, `stored ${JSON.stringify(stored).slice(0, 120)}`);
  //pretend the bad day was half as big when watching started: the welcome screen must flag it
  await page.evaluate(() => { const w = JSON.parse(localStorage.getItem("qre-watch")); w[0].base.bad /= 2; localStorage.setItem("qre-watch", JSON.stringify(w)); });
  await page.goto(url);
  const row = page.locator(".watchrow");
  await row.locator(".watchnum b").waitFor({ timeout: 30000 });
  const text = await row.innerText();
  must(/Riskier/.test(text) && /▲ 100%/.test(text) && (await row.getAttribute("role")) === "alert", `row: ${text.replace(/\s+/g, " ")}`);
  const note = await axe(page, "watch list");
  await row.getByRole("button", { name: "Stop watching" }).click();
  must((await page.locator(".watchrow").count()) === 0, "still listed after stopping");
  return `${text.replace(/\s+/g, " ").slice(0, 90)}; ${note}`;
});

// Phase 38: a card becomes a picture and a link; the link opens the same story at the same card
await check("a card is shared as a picture and a link", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: "Could you ride out a bad month?" }).click();
  await page.locator(".card.on").getByRole("button", { name: "Share this card" }).click();
  const img = page.locator("img.shareimg");
  await img.waitFor();
  const hidden = await img.getAttribute("src");
  const size = await img.evaluate((el) => [el.naturalWidth, el.naturalHeight]);
  must(size[0] === 1200 && size[1] === 630 && hidden.startsWith("data:image/png"), `picture ${size.join("x")}`);
  const link0 = await page.locator("input.sharelink").inputValue();
  await page.getByLabel("Show my dollar amounts").check();
  await page.waitForFunction((h) => document.querySelector("img.shareimg").src !== h, hidden);
  const link1 = await page.locator("input.sharelink").inputValue();
  const body = (l) => JSON.parse(Buffer.from(new URL(l).searchParams.get("story").replace(/-/g, "+").replace(/_/g, "/"), "base64").toString());
  must(body(link0).v === undefined && body(link1).v > 0 && body(link1).k === "ride", `links ${JSON.stringify(body(link0))} / ${JSON.stringify(body(link1))}`);
  const note = await axe(page, "share sheet");
  await page.getByRole("button", { name: "Close" }).click();
  const other = await context.newPage();
  watch(other);
  await other.goto(link0);
  await other.locator(".card.on h2").waitFor({ timeout: 90000 });
  await other.waitForTimeout(400);
  const title = await other.locator(".card.on h2").innerText();
  must(title === "Could you ride out a bad month?" && !(await other.url()).includes("story="), `opened at "${title}", ${other.url()}`);
  await other.close();
  return `1200x630 PNG, amount only when shown, link reopens "${title}"; ${note}`;
});

await check("a swipe turns the card, but not on a slider", async () => {
  const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, reducedMotion: "reduce" });
  const p = await phone.newPage();
  watch(p);
  await p.goto(url);
  await p.getByRole("button", { name: "Show me an example" }).click();
  await p.locator(".card .big").first().waitFor({ timeout: 90000 });
  const swipe = (sel, dx) => p.evaluate(([sel, dx]) => {
    const el = document.querySelector(sel), b = el.getBoundingClientRect(), x = b.left + b.width / 2, y = b.top + b.height / 2;
    const fire = (type, cx) => el.dispatchEvent(new PointerEvent(type, { pointerType: "touch", pointerId: 7, clientX: cx, clientY: y, bubbles: true, isPrimary: true }));
    fire("pointerdown", x); for (let k = 1; k <= 8; k++) fire("pointermove", x + dx * k / 8); fire("pointerup", x + dx);
  }, [sel, dx]);
  const at = async () => (await p.locator(".flownav .caption").innerText()).split(" ")[0];
  await swipe(".card h2", -160);
  await p.waitForTimeout(150);
  const a = await at();
  await swipe(".card h2", 160);
  await p.waitForTimeout(150);
  const b = await at();
  await p.getByRole("tab", { name: "How much swing is right for you?" }).click();
  await p.locator("#cm-share").waitFor({ timeout: 30000 });
  const c0 = await at();
  await swipe("#cm-share", -160);
  await p.waitForTimeout(150);
  const c1 = await at();
  await phone.close();
  must(a === "2" && b === "1", `swipes went to ${a}, then ${b}`);
  must(c0 === c1, `a swipe on the slider turned the card (${c0} → ${c1})`);
  return `left → card ${a}, right → card ${b}, slider keeps card ${c1}`;
});

// Phase 42: what selling in a hurry would cost, from each holding's daily dollar volume
await check("selling in a hurry: cost, stakes and where it starts to matter", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Show me an example" }).click();
  await page.locator(".card .big").first().waitFor({ timeout: 90000 });
  await page.getByRole("tab", { name: /^Selling in a hurry/ }).click();
  const rows = await page.locator(".lqtab tbody tr").count();
  must(rows >= 2, `${rows} holdings in the table`);
  const text = await page.locator(".card.on .story-text").innerText();
  must(/starts adding a tenth to the bad day at about \$[\d,]+/.test(text), `text: ${text.slice(0, 160)}`);
  const n = Number((await page.locator(".card.on .big span").first().innerText()).replace(/[^0-9]/g, ""));
  must(n > 0 && n < 1000, `cost $${n} for the example's amount`);
  const note = await axe(page, "liquidity");
  return `${await page.locator(".card.on h2").innerText()}: $${n}; ${note}`;
});

// Phase 33: the track record opens from the header: the live record's check and the 20-year replay
await check("the track record shows the replay and an intact record", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Track record" }).click();
  const dialog = page.getByRole("dialog", { name: "Our track record" });
  await dialog.locator(".sbrow").first().waitFor({ timeout: 20000 });
  const rows = await dialog.locator(".sbrow").count();
  must(rows >= 5, `${rows} replay rows`);
  must(/Record intact/.test(await dialog.locator(".sb-chain").innerText()), "the record's check did not pass");
  const note = await axe(page, "track record");
  await dialog.getByRole("button", { name: "Close" }).click();
  return `${rows} portfolios replayed; ${note}`;
});

// Phase 30: holdings come in from a broker's file, a pasted table or a screenshot, read in the browser
const FIXTURES = new URL("../python_reference/tests/js/fixtures/", import.meta.url).pathname;
await check("a broker file fills in the holdings and the amount", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Use my own holdings" }).click();
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), page.getByRole("button", { name: "Choose an export file" }).click()]);
  await chooser.setFiles(FIXTURES + "Individual-Positions-2026-12-22.csv");
  const review = page.getByRole("region", { name: "Holdings found" });
  await review.waitFor({ timeout: 30000 });
  const found = await review.locator("tbody tr").count();
  must(found === 3, `Schwab file gave ${found} holdings, expected 3`);
  const note = await axe(page, "import review");
  await review.getByRole("button", { name: /^Use \d+ holding/ }).click();
  const tickers = await page.locator(".ownrows input[id^=o]").evaluateAll((els) => els.map((e) => e.value).filter(Boolean));
  must(tickers.join() === "MSFT,JNJ", `rows filled with ${tickers.join()} (SCHD is not in the demo's prices)`);
  return `${found} found, ${tickers.length} usable; ${note}`;
});

await check("a pasted table and a screenshot are read", async () => {
  await page.goto(url);
  await page.getByRole("button", { name: "Use my own holdings" }).click();
  await page.getByRole("button", { name: "Paste a table" }).click();
  await page.locator("#imp-paste").fill("Symbol\tShares\tMarket value\nAAPL\t15\t$3,811.50\nKO\t40\t$2,806.00\n");
  await page.getByRole("button", { name: "Read it" }).click();
  const review = page.getByRole("region", { name: "Holdings found" });
  await review.waitFor({ timeout: 30000 });
  const pasted = await review.locator("tbody tr").count();
  must(pasted === 2, `pasted table gave ${pasted} holdings`);
  const ocr = await page.evaluate(async () => (await (await fetch("/api/status")).json()).ocr);
  if (!ocr) return `pasted: ${pasted}; screenshot reader not installed, skipped`;
  const shot = await context.newPage();
  await shot.setViewportSize({ width: 390, height: 520 });
  await shot.setContent(`<body style="font:17px Helvetica,Arial;margin:0">${[["AAPL", "15 shares", "$3,811.50"], ["NVDA", "33 shares", "$6,019.20"], ["XOM", "25 shares", "$2,955.00"]]
    .map(([t, q, v]) => `<div style="display:flex;justify-content:space-between;padding:14px 18px;border-top:1px solid #eee"><div><b>${t}</b><div style="color:#666">${q}</div></div><div>${v}</div></div>`).join("")}</body>`);
  const png = await shot.screenshot();
  await shot.close();
  const t0 = Date.now();
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), page.getByRole("button", { name: "Choose a screenshot" }).click()]);
  await chooser.setFiles({ name: "holdings.png", mimeType: "image/png", buffer: png });
  await page.locator(".review tbody tr", { hasText: "NVDA" }).waitFor({ timeout: 120000 });
  const rows = (await review.locator("tbody tr").allInnerTexts()).map((r) => r.trim().split(/\s+/)[0]);
  must(rows.join() === "AAPL,NVDA,XOM", `screenshot gave ${rows.join()}`);
  return `pasted: ${pasted}; screenshot: ${rows.length} in ${((Date.now() - t0) / 1000).toFixed(1)} s`;
});

await check("no errors in the browser console", async () => { must(!errors.length, errors.slice(0, 3).join(" | ")); });

await browser.close();
console.log(failed.length ? `failed: ${failed.join(", ")}` : "all checks passed");
process.exit(failed.length ? 1 : 0);
