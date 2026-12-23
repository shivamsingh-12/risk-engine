// Phase 15: front end of the portfolio risk app. React 18 + htm (JSX-like templates without a build step).
// Talks to the server: GET /api/status, GET /api/examples, POST /api/analyze, /api/stress, /api/optimize, /api/stream/*.
// Phase 20 adds the Refresh button, live mode (re-run every minute while the market is open) and stress tests.
// Phase 23: the same page serves the public demo; status.demo is set there (stored prices, limits, private streams).
// Phase 24: made for people who are not risk specialists. A Simple / Expert switch, a plain-English summary first, five
// tabs instead of one long page, an explanation behind every technical term (GLOSSARY), a ticker search with company
// names, and a phone layout that shows results before the form. Phase 25 adds the Options tab.
const { useState, useEffect, useMemo, useRef, useContext, createContext } = React;
const html = htm.bind(React.createElement);

const pct = (x, d = 2) => (x == null || !isFinite(x) ? "–" : (100 * x).toFixed(d) + "%");
const num = (x, d = 2) => (x == null || !isFinite(x) ? "–" : x.toFixed(d));
const signed = (x, d = 2) => (x == null || !isFinite(x) ? "–" : (x > 0 ? "+" : "") + (100 * x).toFixed(d) + "%");
const tone = (x) => (x == null || !isFinite(x) || x === 0 ? "" : x > 0 ? "pos" : "neg");
const LIVE_EVERY_MS = 60000;
const money = (x) => (x == null || !isFinite(x) ? "–" : x.toLocaleString(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 0 }));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const level = (c) => (100 * c).toFixed(1).replace(".0", "");
const oneIn = (c) => Math.round(1 / (1 - c));
const MODEL_LABEL = { historical: "Historical", parametric: "Parametric (normal)", ewma: "EWMA", fhs: "Filtered historical",
  garch: "GARCH", fhs_garch: "FHS-GARCH", garch_t: "GARCH-t", garch_evt: "Conditional EVT", combined: "Combined" };
const MODEL_TERM = { historical: "historical", parametric: "parametric", ewma: "ewma", fhs: "fhs", garch: "garch",
  fhs_garch: "fhs_garch", garch_t: "garch_t", garch_evt: "evt", combined: "combined" };
const store = {                                         // the Simple / Expert choice outlives the page; storage can be off
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode: keep it for this visit only */ } },
};

// ------------------------------------------------------------------ Phase 24: explanations
// Plain wording first: a visitor who has never heard the term should be able to act on the sentence.
const GLOSSARY = {
  var: ["Value at Risk (VaR)", "A loss that a bad day should not exceed, except on rare days. A 99% one-day VaR of $2,000 means: on 99 days in 100 the portfolio should lose less than $2,000; on the other 1 day in 100 it loses more."],
  es: ["Expected Shortfall (ES)", "The average loss on the rare days that are worse than VaR. VaR says where the bad days start; ES says how bad they are on average."],
  confidence: ["Confidence level", "How rare the bad days are. 99% looks at the worst 1 day in 100; 97.5% at the worst 1 day in 40; 95% at the worst 1 day in 20."],
  volatility: ["Volatility", "The typical size of the portfolio's ups and downs, scaled to a year. With 15% volatility, about two years in three end within 15% of their average result."],
  drawdown: ["Maximum drawdown", "The biggest fall from a high point to a later low during the period, before the value recovered."],
  diversification: ["Diversification ratio", "How much mixing holdings lowers risk: the holdings' volatilities added up, divided by the portfolio's actual volatility. 1.0× means no benefit (everything moves together); 2.0× means the mix swings half as much as its parts."],
  correlation: ["Correlation", "How closely two holdings move together: −1 opposite, 0 unrelated, +1 in lockstep. Low or negative correlations are what make diversification work."],
  risk_share: ["Share of risk", "How much of the portfolio's day-to-day swings comes from each holding. A holding can be 17% of the money but 30% of the risk if it is volatile or moves with the others."],
  component: ["Component VaR and ES", "The portfolio's VaR (or ES) split into each holding's part, in dollars. The parts add up to the total; a negative part means that holding offsets the others."],
  backtest: ["Backtest", "Checking forecasts against what actually happened: each day's forecast, made the day before, is compared with that day's real result."],
  breach: ["Breach", "A day when the real loss was bigger than the VaR forecast. At 99%, about 1 day in 100 should be a breach; many more means the forecasts were too low."],
  kupiec: ["Kupiec test (p-value)", "Asks whether the number of breaches is believable for the confidence level. Below 0.05 means there were too many or too few to be bad luck."],
  christoffersen: ["Clustering test (Christoffersen)", "Asks whether breaches bunch together, which happens when a model is slow to notice that markets got rougher. Below 0.05 means they cluster."],
  basel: ["Basel traffic light", "Bank regulators' rule for counting breaches over 250 days at 99%: green for up to 4, yellow for 5 to 9, red for 10 or more."],
  z2: ["ES test (Z2)", "Compares Expected Shortfall with the losses on breach days. Near 0 is good; clearly above 0 means ES understated how bad those days were."],
  historical: ["Historical model", "Assumes tomorrow will look like one of the last 250 days and reads VaR straight off the worst of them."],
  parametric: ["Parametric (normal) model", "Assumes returns follow a bell curve with the recent average and volatility. Simple, but it understates extreme days."],
  ewma: ["EWMA", "A volatility estimate that weights recent days more (each day counts 6% less than the one after it, λ = 0.94), so it reacts quickly when markets turn rough."],
  fhs: ["Filtered historical simulation", "Historical simulation with each past day rescaled to today's volatility, so data from a calm period does not make a stormy market look safe."],
  garch: ["GARCH", "A model in which volatility jumps after a big move and then fades back toward its long-run level, refitted to the data each day."],
  fhs_garch: ["FHS-GARCH", "GARCH for the volatility, combined with the actual shapes of past shocks instead of a bell curve."],
  garch_t: ["GARCH-t", "GARCH with fat-tailed (Student-t) shocks, allowing for more extreme days than a bell curve does."],
  evt: ["Conditional EVT", "Extreme value theory: fits a curve to the worst days only, after adjusting for today's volatility, to estimate how bad the far tail is."],
  combined: ["Combined forecast", "An average of the models. In this project's experiments, averaging was more reliable than picking whichever model looked best recently."],
  horizon: ["10-day risk", "The same measures over ten trading days, the horizon bank regulators use. The simplest estimate scales the one-day figure by √10 ≈ 3.16."],
  stress: ["Stress test", "Replays a past crisis, or a shock you choose, on today's portfolio. It answers 'what if that happened again?' rather than 'how bad is an ordinary bad day?'"],
  whatif: ["Hypothetical shock", "You move one or more tickers by an amount you choose; every holding then moves by what its past correlations with them imply."],
  reverse: ["Reverse stress test", "Works backwards: how far the market would have to fall for the portfolio to lose an amount you choose."],
  beta: ["Beta", "How much a holding tends to move when the market (SPY) moves 1%. A beta of 1.3 means about 1.3% on average."],
  proxy: ["Proxied holding", "A holding that did not trade during a past crisis is stood in for by the market's moves times its beta, so the replay still covers it."],
  short: ["Short position", "A negative weight: a bet that the price falls. It gains when the price falls and loses when it rises."],
  gross: ["Gross exposure", "Long positions plus short positions, as a share of the portfolio's value. Above 100% means borrowed money is at work."],
  weight: ["Weight", "How much of the money goes into a holding. Weights are relative: 1, 1 and 2 mean 25%, 25% and 50%."],
  pnl: ["P&L", "Profit and loss: how much the portfolio gained or lost, in dollars."],
  min_variance: ["Minimum variance", "Chooses the weights with the lowest volatility, using only how the holdings move together, not guesses about future returns."],
  risk_parity: ["Risk parity", "Chooses weights so each holding contributes the same share of the risk."],
  mean_variance: ["Mean-variance", "Trades expected return against risk using past average returns. Those averages are noisy, so its suggestions can swing a lot."],
  inverse_vol: ["Inverse volatility", "Gives each holding weight in proportion to 1 ÷ its volatility, so calmer holdings get more money."],
  turnover: ["Turnover", "How much of the portfolio would have to be bought and sold to move to the new weights."],
  ledoit: ["Ledoit-Wolf covariance", "An estimate of how holdings move together that is pulled toward a simpler structure, which makes it steadier when data is limited."],
  stream: ["Live stream", "Recalculates value, profit and loss, and VaR on every price change instead of once a day."],
  tick: ["Tick", "One price update for one holding."],
  latency: ["Latency", "The time from a price update arriving to the risk figures being updated."],
  persistence: ["Persistence (α + β)", "How slowly a volatility shock fades in GARCH: the closer to 1, the longer markets stay rough after a shock."],
  half_life: ["Half-life", "How many trading days it takes for half of a volatility shock to fade."],
  option: ["Option", "A contract giving the right to buy (a call) or sell (a put) at a fixed price, the strike, until the expiry date. One listed contract covers 100 shares."],
  call: ["Call option", "The right to buy at the strike. It gains when the price rises above the strike; a sold call loses then."],
  put: ["Put option", "The right to sell at the strike. It gains when the price falls below the strike, which is why bought puts protect a portfolio."],
  strike: ["Strike", "The price at which an option lets you buy or sell. Here it is set as a percentage of today's price: 95% means 5% below it."],
  implied_vol: ["Implied volatility", "The volatility that option prices imply, a measure of how much the market expects prices to move. Higher implied volatility makes options more expensive, so it is a risk of its own for anyone holding them."],
  greek_delta: ["Delta (of an option)", "How many shares the option behaves like for small moves. A put with delta −0.30 moves like 30 shares sold short, per share it covers."],
  greek_gamma: ["Gamma", "How fast delta changes as the price moves: the curvature of an option's value. Bought options have positive gamma (big moves help); sold options have negative gamma (big moves hurt)."],
  greek_vega: ["Vega", "How much the position gains or loses when implied volatility rises by 1 point (for example from 20% to 21%)."],
  greek_theta: ["Theta", "How much the position gains or loses as one trading day passes, with nothing else changing. Bought options lose value over time; sold options earn it."],
  full_reval: ["Full repricing", "Working out each option's value again in every scenario, instead of approximating the change from its Greeks. Slower, but right for large moves."],
  cornish_fisher: ["Cornish-Fisher", "A correction that bends the normal distribution's quantile for skew and fat tails. It works for mild skew and breaks down for strongly one-sided books such as bought straddles."],
  tails: ["Skewness and excess kurtosis", "Skewness below 0: large losses are more common than large gains. Excess kurtosis above 0: extreme days happen more often than a bell curve predicts."],
};

const Gloss = createContext({ open: () => {} });

// A technical term with its explanation one tap away. The children are what the page shows; k is the glossary key.
function T({ k, children }) {
  const g = useContext(Gloss);
  return html`<button type="button" class="term" aria-haspopup="dialog" onClick=${(e) => g.open(k, e.currentTarget)}>${children || GLOSSARY[k][0]}</button>`;
}

function TermPopover({ k, anchor, onClose, onAll }) {
  const ref = useRef(null);
  const r = anchor.getBoundingClientRect();
  const width = Math.min(340, window.innerWidth - 24);
  const left = Math.max(12, Math.min(r.left, window.innerWidth - width - 12));
  const below = r.bottom + 8 + 180 < window.innerHeight;
  useEffect(() => {
    ref.current.focus();
    const key = (e) => { if (e.key === "Escape") { onClose(); anchor.focus(); } };
    const away = (e) => { if (ref.current && !ref.current.contains(e.target) && e.target !== anchor) onClose(); };
    const gone = () => onClose();
    document.addEventListener("keydown", key); document.addEventListener("mousedown", away); window.addEventListener("scroll", gone, true);
    return () => { document.removeEventListener("keydown", key); document.removeEventListener("mousedown", away); window.removeEventListener("scroll", gone, true); };
  }, [k, anchor]);
  const [name, text] = GLOSSARY[k];
  return html`<div ref=${ref} class="pop" role="dialog" aria-label=${name} tabIndex="-1"
      style=${{ left: left + "px", width: width + "px", ...(below ? { top: r.bottom + 8 + "px" } : { bottom: window.innerHeight - r.top + 8 + "px" }) }}>
    <b>${name}</b><p>${text}</p>
    <button type="button" class="link" onClick=${onAll}>All terms →</button>
  </div>`;
}

function GlossaryDrawer({ onClose }) {
  const [q, setQ] = useState("");
  const ref = useRef(null);
  useEffect(() => {
    ref.current.focus();
    const key = (e) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, []);
  const terms = Object.entries(GLOSSARY).sort((a, b) => a[1][0].localeCompare(b[1][0]))
    .filter(([, [n, t]]) => !q || (n + " " + t).toLowerCase().includes(q.toLowerCase()));
  return html`<div class="scrim" onMouseDown=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
    <aside class="drawer" role="dialog" aria-modal="true" aria-label="Glossary">
      <div class="drawer-head"><h3>Glossary</h3><button type="button" class="icon" aria-label="Close glossary" onClick=${onClose}>✕</button></div>
      <input ref=${ref} type="search" placeholder="Search terms" aria-label="Search terms" value=${q} onInput=${(e) => setQ(e.target.value)} />
      <dl>${terms.map(([k, [n, t]]) => html`<${React.Fragment} key=${k}><dt>${n}</dt><dd>${t}</dd><//>`)}</dl>
      ${terms.length ? null : html`<p class="caption">No term matches “${q}”.</p>`}
    </aside>
  </div>`;
}

function useMedia(query) {
  const [m, setM] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const mq = window.matchMedia(query), f = () => setM(mq.matches);
    mq.addEventListener("change", f);
    return () => mq.removeEventListener("change", f);
  }, [query]);
  return m;
}

// ------------------------------------------------------------------ charts (plain SVG)
function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) { hi = lo + 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(v);
  return out;
}

function LineChart({ dates, series, yFormat = (v) => v.toFixed(0), height = 240, width = 760, bars = null, markers = null, xLabel = (d) => d.slice(0, 7) }) {
  const W = width, H = height, L = 52, R = 12, T = 10, B = 26;
  const [hover, setHover] = useState(null);
  const ref = useRef(null);
  const n = dates.length;
  const vals = series.flatMap((s) => s.values.filter((v) => v != null && isFinite(v)));
  if (bars) vals.push(...bars.values.filter((v) => v != null && v > 0));   // bars show losses only
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (bars) lo = Math.min(lo, 0);
  const pad = (hi - lo) * 0.05 || 1; lo -= bars ? 0 : pad; hi += pad;
  const x = (i) => L + (i / Math.max(n - 1, 1)) * (W - L - R);
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const ticks = niceTicks(lo, hi);
  const xt = [...new Set([0, 0.2, 0.4, 0.6, 0.8, 1].map((f) => Math.round(f * (n - 1))))];   // unique: short series repeat indices
  const path = (vs) => {
    let d = "", pen = false;
    vs.forEach((v, i) => { if (v == null || !isFinite(v)) { pen = false; return; } d += (pen ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1); pen = true; });
    return d;
  };
  const onMove = (e) => {
    const r = ref.current.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const i = Math.round(((px - L) / (W - L - R)) * (n - 1));
    setHover(i >= 0 && i < n ? i : null);
  };
  const bw = Math.max(1, (W - L - R) / n - 0.5);
  return html`<div>
    <div class="tip">${hover == null ? " " : html`<b>${dates[hover]}</b>${bars ? html` · ${bars.name} ${yFormat(bars.values[hover])}` : ""}${series.map((s) => html` · <span style=${{ color: s.color }}>${s.name}</span> ${s.values[hover] == null ? "–" : yFormat(s.values[hover])}`)}`}</div>
    <svg ref=${ref} class="chart" viewBox=${`0 0 ${W} ${H}`} onMouseMove=${onMove} onMouseLeave=${() => setHover(null)}>
      ${ticks.map((t) => html`<g key=${t}><line class="grid" x1=${L} x2=${W - R} y1=${y(t)} y2=${y(t)} /><text x=${L - 6} y=${y(t) + 4} text-anchor="end">${yFormat(t)}</text></g>`)}
      ${xt.map((i) => html`<text key=${"x" + i} x=${x(i)} y=${H - 6} text-anchor="middle">${dates[i] ? xLabel(dates[i]) : ""}</text>`)}
      ${bars ? bars.values.map((v, i) => v == null || v <= 0 ? null : html`<rect key=${"b" + i} x=${x(i) - bw / 2} y=${y(v)} width=${bw} height=${Math.max(0.5, y(0) - y(v))} fill=${bars.colorAt ? bars.colorAt(i) : bars.color} />`) : null}
      ${series.map((s) => html`<path key=${s.name} d=${path(s.values)} fill="none" stroke=${s.color} stroke-width=${s.width || 1.6} stroke-dasharray=${s.dash || ""} />`)}
      ${markers ? markers.map((m) => html`<circle key=${"m" + m.i} cx=${x(m.i)} cy=${y(m.v)} r="3" fill=${m.color} />`) : null}
      ${hover != null ? html`<line x1=${x(hover)} x2=${x(hover)} y1=${T} y2=${H - B} stroke=${css("--muted")} stroke-dasharray="3 3" />` : null}
    </svg>
    <div class="legend">
      ${bars ? html`<span><i style=${{ background: bars.color }}></i>${bars.name}</span>` : null}
      ${series.map((s) => html`<span key=${s.name}><i style=${{ background: s.color }}></i>${s.name}</span>`)}
      ${markers && markers.length ? html`<span><i style=${{ background: css("--bad"), height: "8px", width: "8px", borderRadius: "50%" }}></i>breach</span>` : null}
    </div>
  </div>`;
}

function ContributionBars({ assets }) {
  const max = Math.max(...assets.flatMap((a) => [Math.abs(a.weight), Math.abs(a.risk_contribution)]), 0.01);
  // negative values (a short position, or a hedge that lowers risk) are drawn by size, hatched
  const bar = (x, color) => ({ height: "8px", width: (100 * Math.abs(x) / max) + "%", borderRadius: "3px",
    background: x < 0 ? `repeating-linear-gradient(135deg, ${color} 0 3px, transparent 3px 6px)` : color, border: x < 0 ? `1px solid ${color}` : "none" });
  return html`<div>
    ${assets.map((a) => html`<div key=${a.ticker} style=${{ display: "grid", gridTemplateColumns: "64px 1fr 120px", alignItems: "center", gap: "8px", margin: "6px 0" }}>
      <b>${a.ticker}</b>
      <div>
        <div style=${{ ...bar(a.weight, css("--s1")), marginBottom: "3px" }}></div>
        <div style=${bar(a.risk_contribution, css("--s2"))}></div>
      </div>
      <span style=${{ fontSize: "12px", color: css("--muted"), textAlign: "right" }}>${pct(a.weight, 1)} → ${pct(a.risk_contribution, 1)}</span>
    </div>`)}
    <div class="legend"><span><i style=${{ background: css("--s1") }}></i>share of capital</span><span><i style=${{ background: css("--s2") }}></i>share of risk (volatility)</span><span>hatched: negative (short or hedge)</span></div>
  </div>`;
}

function Heatmap({ tickers, corr }) {
  const n = tickers.length;
  const color = (c) => {
    const a = Math.min(Math.abs(c), 1);
    const base = c >= 0 ? css("--s1") : css("--s2");
    return `color-mix(in srgb, ${base} ${Math.round(a * 85)}%, transparent)`;
  };
  return html`<div class="scroll" tabIndex="0"><div class="heat" style=${{ gridTemplateColumns: `56px repeat(${n}, minmax(44px, 1fr))` }}>
    <div class="lab"></div>${tickers.map((t) => html`<div class="lab" key=${"h" + t}>${t}</div>`)}
    ${tickers.map((t, i) => html`<${React.Fragment} key=${"r" + t}><div class="lab" style=${{ textAlign: "left" }}>${t}</div>
      ${corr[i].map((c, j) => html`<div key=${j} style=${{ background: i === j ? css("--soft") : color(c), color: Math.abs(c) > 0.55 && i !== j ? "#fff" : css("--ink") }}>${c.toFixed(2)}</div>`)}<//>`)}
  </div></div>`;
}

// ------------------------------------------------------------------ Phase 21: component risk, 10-day risk, optimizer
const H_LABEL = { sqrt_time_fhs_ewma: "√10 × filtered hist.", sqrt_time_historical: "√10 × historical",
  overlapping: "Overlapping 10-day", garch_normal: "GARCH, normal", fhs_garch: "GARCH, simulated" };
const METHOD_LABEL = { min_variance: "Minimum variance", risk_parity: "Risk parity (equal risk shares)",
  mean_variance: "Mean-variance (uses past returns)", inverse_vol: "Inverse volatility", equal: "Equal weights" };

function ComponentsPanel({ a, value }) {
  const c99 = a.components["0.99"], c975 = a.components["0.975"];
  return html`<div class="panel"><h3>Where the risk comes from</h3>
    <p class="caption">Each holding's share of capital vs its <${T} k="risk_share">share of portfolio volatility<//> (last 250 days), then its <${T} k="component">part of the 1-day VaR and ES<//> in dollars. The parts add up to the portfolio's figure; a negative part is a hedge.</p>
    <${ContributionBars} assets=${a.assets} />
    <div class="scroll" tabIndex="0" style=${{ marginTop: "10px" }}><table>
      <thead><tr><th>Ticker</th><th>Weight</th><th>Vol share</th><th>VaR 99%</th><th>ES 97.5%</th><th>ES share</th></tr></thead>
      <tbody>${a.assets.map((x, j) => html`<tr key=${x.ticker}><td>${x.ticker}</td><td>${pct(x.weight, 1)}</td><td>${pct(x.risk_contribution, 1)}</td>
          <td>${money(c99.assets[j].parametric_var * value)}</td><td>${money(c975.assets[j].historical_es * value)}</td><td class=${c975.assets[j].historical_es < 0 ? "pos" : ""}>${pct(c975.assets[j].historical_es / c975.historical_es, 0)}</td></tr>`)}
        <tr class="total"><td>Portfolio</td><td>100%</td><td>100%</td><td>${money(c99.parametric_var * value)}</td><td>${money(c975.historical_es * value)}</td><td>100%</td></tr></tbody></table></div>
    <p class="caption" style=${{ marginTop: "8px" }}>VaR parts: normal model (Euler allocation). ES parts: each holding's average loss on the ${c975.tail_days} worst days of the last 250. In Experiment 26 these predicted next year's split with errors of 4 to 10 points; capital weights were off by 11 to 42.</p></div>`;
}

function HorizonPanel({ h, value }) {
  const methods = [...new Set(h.rows.map((x) => x.method))];
  const get = (m, c) => h.rows.find((x) => x.method === m && x.confidence === c);
  return html`<div class="panel"><h3><${T} k="horizon">${h.horizon_days}-day risk<//></h3>
    <p class="caption">VaR and ES over ${h.horizon_days} trading days (the Basel horizon), five ways, from the last ${h.window_days} days. In Experiment 26's backtest the first method was the best calibrated; the GARCH methods relaxed too fast after calm periods.</p>
    <div class="scroll" tabIndex="0"><table><thead><tr><th>Method</th><th>VaR 99%</th><th>ES 99%</th><th>ES 97.5%</th></tr></thead>
      <tbody>${methods.map((m, i) => { const a = get(m, 0.99), b = get(m, 0.975); return html`<tr key=${m} class=${i === 0 ? "total" : ""}><td>${H_LABEL[m] || m}</td>
        <td>${a ? money(a.var * value) : "–"}</td><td>${a ? money(a.es * value) : "–"}</td><td>${b ? money(b.es * value) : "–"}</td></tr>`; })}</tbody></table></div>
    <p class="caption" style=${{ marginTop: "8px" }}>Filtered historical: last 250 days rescaled by EWMA volatility, then × √10. GARCH: fitted on ${h.window_days} days; "simulated" draws past shocks through the GARCH recursion. ES 97.5% is the measure Basel's newer rules use.</p></div>`;
}

function OptimizerPanel({ input, onApply, simple }) {
  const [method, setMethod] = useState("min_variance");
  const [shorts, setShorts] = useState(false);
  const [maxW, setMaxW] = useState(100);
  const [gamma, setGamma] = useState(5);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const n = input.tickers.length;
  const run = async () => {
    setBusy(true); setErr(null);
    try {
      const body = { holdings: input.tickers.map((t, i) => ({ ticker: t, weight: input.weights[i] })), source: input.source, years: input.years,
        method, min_weight: shorts ? -0.3 : 0, max_weight: Number(maxW) / 100, gamma: Number(gamma) };
      const resp = await fetch("/api/optimize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const out = await resp.json();
      if (!resp.ok) throw new Error(out.error || "optimization failed");
      setRes(out);
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  const bounded = method === "min_variance" || method === "mean_variance";
  const cur = res && res.current, sug = res && res.suggested;
  return html`<div class="panel"><h3>Suggest weights</h3>
    <p class="caption">${simple ? "Other ways to split the money between the same holdings, and what each would do to the risk. Choose a method, then Suggest."
      : html`Weights for the same holdings chosen by a portfolio construction method, from the last two years at most (<${T} k="ledoit">Ledoit-Wolf covariance<//>).`}</p>
    ${n < 2 ? html`<p class="caption">Add a second holding to optimize.</p>` : html`
    <div class="row2">
      <div><label for="o-method">Method</label><select id="o-method" value=${method} onChange=${(e) => setMethod(e.target.value)}>
        ${Object.entries(METHOD_LABEL).map(([k, v]) => html`<option key=${k} value=${k}>${v}</option>`)}</select>
        ${GLOSSARY[method] ? html`<p class="caption" style=${{ margin: "4px 0 0" }}>${GLOSSARY[method][1]}</p>` : null}</div>
      <div><label for="o-max">Largest weight %</label><input id="o-max" type="number" min="1" max="150" value=${maxW} disabled=${!bounded} onInput=${(e) => setMaxW(e.target.value)} /></div>
    </div>
    ${method === "mean_variance" ? html`<div class="row2"><div><label>Risk aversion γ</label><input type="number" min="0.1" step="any" value=${gamma} onInput=${(e) => setGamma(e.target.value)} /></div><span></span></div>` : null}
    <label class="checks" style=${{ marginTop: "12px" }}><input type="checkbox" checked=${shorts} disabled=${!bounded} onChange=${(e) => setShorts(e.target.checked)} />Allow shorts down to −30% per holding${bounded ? "" : " (minimum variance and mean-variance only)"}</label>
    <div><button type="button" class="secondary" style=${{ marginTop: "12px" }} disabled=${busy} onClick=${run}>${busy ? "Optimizing…" : "Suggest"}</button></div>
    ${err ? html`<div class="error" style=${{ marginTop: "10px" }}>${err}</div>` : null}
    ${res ? html`
      ${res.note ? html`<div class="notes" style=${{ marginTop: "10px" }}><p>Note: ${res.note}.</p></div>` : null}
      <div class="scroll" tabIndex="0" style=${{ marginTop: "10px" }}><table><thead><tr><th>Ticker</th><th>Now</th><th>Suggested</th><th>Risk share now</th><th>Suggested</th></tr></thead>
        <tbody>${res.tickers.map((t, i) => html`<tr key=${t}><td>${t}</td><td>${pct(cur.weights[i], 1)}</td><td><b>${pct(sug.weights[i], 1)}</b></td>
          <td>${pct(cur.risk_shares[i], 0)}</td><td>${pct(sug.risk_shares[i], 0)}</td></tr>`)}</tbody></table></div>
      <div class="facts" style=${{ marginTop: "10px" }}>
        <span>Volatility, annualized</span><span>${pct(cur.vol, 1)} → <b>${pct(sug.vol, 1)}</b></span>
        <span>1-day 99% VaR (historical)</span><span>${pct(cur.var99_historical)} → <b>${pct(sug.var99_historical)}</b></span>
        <span>Past return over the window (not a forecast)</span><span>${pct(cur.mean_return, 1)} → ${pct(sug.mean_return, 1)}</span>
        <span><${T} k="turnover">Turnover<//> to get there</span><span>${pct(res.turnover, 0)}</span>
      </div>
      <p class="caption" style=${{ marginTop: "6px" }}>In-sample figures over ${res.window_days} days (${res.data.start} to ${res.data.end}); out of sample the optimizer's risk was 0 to 6% higher in Experiment 26.</p>
      <button type="button" class="run" onClick=${() => onApply(res.tickers, sug.weights)}>Use these weights</button>` : null}`}
  </div>`;
}

// ------------------------------------------------------------------ Phase 22: live stream from qre_stream
const STREAM_KEEP = 300;          // snapshots kept for the charts (30 seconds at 10 per second)
const us = (ns) => (ns == null ? "–" : ns < 1000 ? ns.toFixed(0) + " ns" : ns < 1e6 ? (ns / 1000).toFixed(ns < 1e4 ? 1 : 0) + " µs" : (ns / 1e6).toFixed(1) + " ms");

function StreamPanel({ input, demo, simple }) {
  const [state, setState] = useState({ phase: "idle" });      // idle | starting | live | closed | error
  const [hist, setHist] = useState([]);
  const [rate, setRate] = useState(1000);
  const sock = useRef(null);
  const live = useRef(false);
  const token = useRef(null);                                   // demo: which private stream is ours
  const p0 = useRef(null);                                      // prices in the first snapshot
  const close = () => { if (sock.current) { sock.current.onclose = null; sock.current.close(); sock.current = null; } };
  const stop = async (silent) => {
    close();
    live.current = false;
    try { await fetch("/api/stream/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token: token.current }) }); } catch (e) {}
    if (!silent) setState((s) => ({ ...s, phase: "closed" }));
  };
  useEffect(() => () => { if (live.current) stop(true); }, []);
  const start = async (mode) => {
    close(); setHist([]); p0.current = null; setState({ phase: "starting", mode });
    try {
      const body = { holdings: input.tickers.map((t, i) => ({ ticker: t, weight: input.weights[i] })), value: input.value,
        source: input.source, mode, rate };
      const resp = await fetch("/api/stream/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const st = await resp.json();
      if (!resp.ok) throw new Error(st.error || "could not start the stream");
      live.current = true;
      token.current = st.token || null;
      const ws = new WebSocket(st.path ? location.origin.replace(/^http/, "ws") + st.path : st.url);
      sock.current = ws;
      ws.onmessage = (ev) => {
        const d = JSON.parse(ev.data);
        d.t = new Date().toLocaleTimeString([], { hour12: false });
        if (!p0.current) p0.current = d.assets.map((a) => a.price);
        setHist((h) => (h.length >= STREAM_KEEP ? [...h.slice(1), d] : [...h, d]));
        setState((s) => (s.phase === "live" ? s : { phase: "live", mode, port: st.port }));
      };
      ws.onclose = () => setState((s) => ({ ...s, phase: "closed" }));
      ws.onerror = () => setState({ phase: "error", error: "lost the connection to qre_stream" });
    } catch (e) { setState({ phase: "error", error: e.message }); }
  };
  const d = hist.length ? hist[hist.length - 1] : null;
  const running = state.phase === "live" || state.phase === "starting";
  const lat = d && d.latency_ns.recent.count ? d.latency_ns.recent : d && d.latency_ns.all;
  return html`<div class="panel">
    <h3><${T} k="stream">Live stream<//></h3>
    ${simple ? html`<p class="caption">Watch the portfolio's value, <${T} k="pnl">profit and loss<//> and <${T} k="var">bad-day figure<//> update on every price change, in a simulated market that runs a trading day in about a minute.${demo ? ` Your stream runs for ${demo.stream_seconds / 60} minutes.` : ""}</p>` : html`<p class="caption">Value, P&L and 1-day VaR updated on every price <${T} k="tick">tick<//> by <code>qre_stream</code> (C++), pushed here over a WebSocket ${demo ? 5 : 10} times a second. Each tick updates the risk incrementally in well under a microsecond (Experiment 27). <b>Simulated market</b>: prices move with these holdings' own volatilities and correlations, sped up so a trading day passes in about a minute.${demo ? html` Each visitor gets their own stream for ${demo.stream_seconds / 60} minutes; the <${T} k="latency">latency<//> shown here is mostly a deliberate sleep that saves processor time, not calculation.` : html` <b>Live quotes</b>: the latest Yahoo Finance prices every few seconds, during market hours.`}</p>`}
    <div class="inline" style=${{ flexWrap: "wrap", gap: "8px", marginTop: "4px" }}>
      <button type="button" class="secondary" disabled=${running} onClick=${() => start("simulated")}>Start simulated market</button>
      ${demo ? null : html`<button type="button" class="secondary" disabled=${running || input.source !== "yahoo"} title=${input.source !== "yahoo" ? "needs Yahoo Finance as the data source" : ""} onClick=${() => start("live")}>Start live quotes</button>`}
      <button type="button" class="secondary" disabled=${!running} onClick=${() => stop(false)}>Stop</button>
      ${demo ? null : html`<span class="caption" style=${{ margin: 0 }}>simulated ticks per second</span>
      <select value=${rate} disabled=${running} onChange=${(e) => setRate(Number(e.target.value))} style=${{ width: "auto" }}>
        ${[1000, 10000, 100000].map((r) => html`<option key=${r} value=${r}>${r.toLocaleString()}</option>`)}</select>`}
    </div>
    ${state.phase === "error" ? html`<div class="error" style=${{ marginTop: "10px" }}>${state.error}</div>` : null}
    ${state.phase === "starting" ? html`<p class="caption"><span class="spinner"></span>Starting qre_stream…</p>` : null}
    ${d ? html`
      <div class="livebar" style=${{ marginTop: "10px" }}><span><span class=${"dot" + (state.phase === "live" ? " on" : "")}></span><b>${state.phase === "live" ? (state.mode === "live" ? "Live quotes" : "Simulated market") : "Stopped"}</b></span>
        <span>${d.ticks.toLocaleString()} ticks · ${Math.round(d.ticks_per_sec).toLocaleString()} per second</span>
        ${simple ? null : html`<span>tick → risk <${T} k="latency">latency<//>: median ${us(lat.p50)}, 99th percentile ${us(lat.p99)}</span>`}</div>
      <div class="kpis" style=${{ marginTop: "10px" }}>
        <div class="kpi"><div class="k">Value</div><div class="v">${money(d.value)}</div><div class="d">started at ${money(d.value - d.pnl)}</div></div>
        <div class="kpi"><div class="k">P&L since start</div><div class=${"v " + tone(d.pnl)}>${d.pnl > 0 ? "+" : ""}${money(d.pnl)}</div><div class="d">${signed(d.pnl / (d.value - d.pnl))}</div></div>
        <div class="kpi"><div class="k">1-day ${(100 * d.confidence).toFixed(0)}% VaR, normal</div><div class="v">${money(d.var_parametric)}</div><div class="d">ES ${money(d.es_parametric)}</div></div>
        <div class="kpi"><div class="k">1-day ${(100 * d.confidence).toFixed(0)}% VaR, historical</div><div class="v">${money(d.var_historical)}</div><div class="d">ES ${money(d.es_historical)} · ${d.window.days} days</div></div>
      </div>
      ${hist.length > 1 ? html`<div class="grid2" style=${{ marginTop: "6px" }}>
        <div><div class="subhead">Value</div><${LineChart} dates=${hist.map((x) => x.t)} xLabel=${(t) => t} height=${180} series=${[{ name: "value", color: css("--s1"), values: hist.map((x) => x.value) }]} yFormat=${(v) => money(v)} /></div>
        <div><div class="subhead">1-day VaR</div><${LineChart} dates=${hist.map((x) => x.t)} xLabel=${(t) => t} height=${180}
          series=${[{ name: "normal", color: css("--s1"), values: hist.map((x) => x.var_parametric) }, { name: "historical", color: css("--s2"), values: hist.map((x) => x.var_historical) }]} yFormat=${(v) => money(v)} /></div>
      </div>` : null}
      <div class="scroll" tabIndex="0"><table><thead><tr><th>Ticker</th><th>Price</th><th>Since start</th><th>Exposure</th><th>Part of VaR</th></tr></thead>
        <tbody>${d.assets.map((a, j) => { const start = p0.current ? p0.current[j] : a.price; return html`<tr key=${a.ticker}><td>${a.ticker}</td><td>${a.price.toFixed(2)}</td>
          <td class=${tone(a.price - start)}>${signed(a.price / start - 1)}</td><td>${money(a.exposure)}</td><td>${money(a.component_var)}</td></tr>`; })}</tbody></table></div>` : null}
  </div>`;
}

// ------------------------------------------------------------------ Phase 20: live mode and stress tests
function LiveBar({ live, running }) {
  const state = live.market_open
    ? (live.provisional ? `today's prices are live (last quote ${live.asof ? live.asof.slice(11) : "–"} New York time) and provisional until the close`
      : "market open, but no intraday quotes for every holding yet")
    : "market closed: showing the last close; updates resume when the market opens";
  return html`<div class="livebar"><span><span class=${"dot" + (live.market_open ? " on" : "")}></span><b>Live</b></span>
    <span>${state}</span><span class="caption" style=${{ margin: 0 }}>checked ${live.checked.slice(11)} · re-runs every minute${running ? " · updating…" : ""}</span>
    ${live.error ? html`<span class="neg">quotes failed: ${live.error}</span>` : null}</div>`;
}

function ScenarioDetail({ s, value }) {
  return html`<div style=${{ marginTop: "12px" }}>
    <div class="subhead">${s.name}: ${s.from} to ${s.to}, ${s.days} trading days</div>
    <${LineChart} dates=${s.path_dates} series=${[{ name: "portfolio value (start = 100)", color: css("--s1"), values: s.value.map((v) => 100 * v) }]} yFormat=${(t) => t.toFixed(0)} height=${200} />
    <div class="scroll" tabIndex="0"><table><thead><tr><th>Holding</th><th>Return</th><th>Contribution</th><th>P&L</th><th>Note</th></tr></thead>
      <tbody>${s.holdings.map((h) => html`<tr key=${h.ticker}><td>${h.ticker}</td><td class=${tone(h.return)}>${signed(h.return, 1)}</td>
        <td>${signed(h.contribution, 1)}</td><td>${money(h.contribution * value)}</td>
        <td class="caption">${h.proxied_days ? `proxied by beta × SPY on ${h.proxied_days} of ${s.days} days` : ""}</td></tr>`)}</tbody></table></div>
  </div>`;
}

// Phase 24: the default request runs once in Results (the summary quotes the worst crisis); Apply runs it again here
function StressPanel({ input, stress, run: runStress, simple }) {
  const { res, err, busy } = stress;
  const [sel, setSel] = useState(null);
  const [shocks, setShocks] = useState(DEFAULT_SHOCKS);
  const [horizon, setHorizon] = useState(10);
  const [reverse, setReverse] = useState(20);
  const value = input.value;
  const run = () => runStress(stressBody(input, shocks, horizon, reverse));
  const setShock = (i, k, v) => setShocks(shocks.map((x, j) => (j === i ? { ...x, [k]: v } : x)));
  const avail = res ? res.scenarios.filter((s) => s.available) : [];
  const chosen = avail.find((s) => s.key === sel) || worstCrisis(res) || avail[0];
  const sh = res && res.shock, rv = res && res.reverse;
  return html`<div class="panel">
    <h3><${T} k="stress">Stress tests<//></h3>
    <p class="caption">What past crises and shocks you choose would do to this portfolio today, held without trading. They are far larger than <${T} k="var">VaR<//>, which describes an ordinary bad day${simple ? "" : " (Experiment 25)"}.</p>
    ${err ? html`<div class="error"><b>Stress test failed:</b> ${err}</div>` : null}
    ${!res ? html`<p class="caption">${busy ? html`<span class="spinner"></span>Loading prices since 2007…` : ""}</p>` : html`
      <div class="scroll" tabIndex="0"><table>
        <thead><tr><th>Scenario</th><th>Dates</th><th>Portfolio</th><th><${T} k="pnl">P&L<//></th>${simple ? null : html`<th><${T} k="drawdown">Max drawdown<//></th><th>Worst day</th>`}<th>S&P 500</th>${simple ? null : html`<th></th>`}</tr></thead>
        <tbody>${res.scenarios.map((s) => s.available ? html`<tr key=${s.key} class=${"click" + (chosen && s.key === chosen.key ? " sel" : "")} onClick=${() => setSel(s.key)}>
            <td>${s.name}</td><td class="caption">${s.from.slice(0, 7)} → ${s.to.slice(0, 7)}</td><td class=${tone(s.total_return)}>${signed(s.total_return, 1)}</td>
            <td>${money(s.pnl)}</td>${simple ? null : html`<td>${pct(-s.max_drawdown, 1)}</td><td>${signed(s.worst_day, 1)}</td>`}<td>${signed(s.market_return, 1)}</td>
            ${simple ? null : html`<td class="caption">${s.proxied.length ? html`<${T} k="proxy">proxied<//>: ${s.proxied.join(", ")}` : ""}</td>`}</tr>`
          : html`<tr key=${s.key}><td>${s.name}</td><td colspan=${simple ? 4 : 7} class="caption" style=${{ textAlign: "left" }}>${s.reason}</td></tr>`)}</tbody>
      </table></div>
      <p class="caption" style=${{ marginTop: "6px" }}>Click a scenario for its path and each holding's part.${simple ? "" : html` A holding that did not trade then is replaced by its beta to SPY times SPY's daily moves; that keeps the market's part of the move and misses the holding's own (off by about 6 points on average in Experiment 25).`}</p>
      ${chosen ? html`<${ScenarioDetail} s=${chosen} value=${value} />` : null}

      <div class="grid2" style=${{ marginTop: "8px" }}>
        <div>
          <div class="subhead"><${T} k="whatif">What if…<//></div>
          <p class="caption">Shock one or more tickers (held or not, e.g. SPY, TLT, an oil ETF). Every holding moves by what its correlations with them over the last ${res.data.cov_days} days imply.</p>
          <div class="shocks">
            <span class="caption">Ticker</span><span class="caption">Move %</span><span></span>
            ${shocks.map((x, i) => html`<${React.Fragment} key=${i}>
              <input value=${x.ticker} onInput=${(e) => setShock(i, "ticker", e.target.value.toUpperCase())} aria-label="shocked ticker" />
              <input type="number" step="any" value=${x.shock} onInput=${(e) => setShock(i, "shock", e.target.value)} aria-label="shock in percent" />
              <button type="button" class="icon" title="Remove" onClick=${() => setShocks(shocks.filter((_, j) => j !== i))}>✕</button><//>`)}
          </div>
          <button type="button" class="link" onClick=${() => setShocks([...shocks, { ticker: "", shock: -10 }])}>+ Add shock</button>
          <div class="inline" style=${{ marginTop: "6px" }}><span class="caption" style=${{ margin: 0 }}>over</span>
            <input type="number" min="1" max="250" value=${horizon} onInput=${(e) => setHorizon(e.target.value)} /><span class="caption" style=${{ margin: 0 }}>trading days</span></div>
          <div><button type="button" class="secondary" style=${{ marginTop: "10px" }} disabled=${busy} onClick=${run}>${busy ? "Running…" : "Apply"}</button></div>
          ${sh ? html`<div class="facts" style=${{ marginTop: "12px" }}>
            <span>Expected P&L</span><span class=${tone(sh.expected_return)}>${money(sh.pnl)} (${signed(sh.expected_return, 1)})</span>
            <span>Bad case at 99% (allowing for the spread around the expected move)</span><span class="neg">${money(sh.pnl_at_confidence)} (${signed(-sh.loss_at_confidence, 1)})</span>
            ${sh.holdings.map((h) => html`<${React.Fragment} key=${h.ticker}><span>${h.ticker} expected move</span><span class=${tone(h.expected_return)}>${signed(h.expected_return, 1)}</span><//>`)}
          </div>` : null}
        </div>
        <div>
          <div class="subhead"><${T} k="reverse">Reverse stress test<//></div>
          <p class="caption">How far the market (SPY) would have to fall for this portfolio to lose a given amount, on average.</p>
          <div class="inline"><span class="caption" style=${{ margin: 0 }}>Loss of</span>
            <input type="number" min="1" max="99" value=${reverse} onInput=${(e) => setReverse(e.target.value)} /><span class="caption" style=${{ margin: 0 }}>%</span>
            <button type="button" class="link" onClick=${run}>update</button></div>
          ${rv ? html`<div class="facts" style=${{ marginTop: "12px" }}>
            <span>Portfolio <${T} k="beta">beta<//> to SPY</span><span>${num(res.portfolio_beta)}</span>
            <span>Market move that loses ${pct(rv.target_loss, 0)} (${money(-rv.target_loss * value)})</span>
            <span class="neg">${rv.market_return == null ? "none: the portfolio gains when the market falls" : rv.market_return <= -1 ? "more than the market can fall" : signed(rv.market_return, 1)}</span>
            ${simple ? null : Object.entries(res.betas).map(([t, b]) => html`<${React.Fragment} key=${t}><span>${t} beta</span><span>${num(b)}</span><//>`)}
          </div>` : null}
          <p class="caption" style=${{ marginTop: "8px" }}>Correlations shift in a crisis: in 2022 bonds and energy moved against what every earlier crisis implied. Shock several tickers to test such a break.</p>
        </div>
      </div>
      <p class="caption">Prices ${res.data.start} to ${res.data.end}. Correlations: ${res.data.cov_from} to ${res.data.cov_to}.</p>`}
  </div>`;
}

// ------------------------------------------------------------------ inputs
// Phase 24: type a symbol or a company name; the list shows both. Any other ticker can still be typed in full.
function TickerInput({ value, onChange, options, id, label = "ticker" }) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const q = value.trim();
  const matches = useMemo(() => {
    if (!q) return [];
    const ql = q.toLowerCase();
    const sym = options.filter((o) => o.symbol.startsWith(q.toUpperCase()));
    const byName = options.filter((o) => !o.symbol.startsWith(q.toUpperCase()) && o.name.toLowerCase().includes(ql));
    return [...sym, ...byName].slice(0, 8);
  }, [q, options]);
  const exact = options.find((o) => o.symbol === q.toUpperCase());
  const show = open && matches.length > 0 && !(matches.length === 1 && exact);
  const pick = (o) => { onChange(o.symbol); setOpen(false); };
  const onKey = (e) => {
    if (!show) return;
    if (e.key === "ArrowDown") { e.preventDefault(); setActive((active + 1) % matches.length); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((active - 1 + matches.length) % matches.length); }
    else if (e.key === "Enter") { e.preventDefault(); pick(matches[active]); }
    else if (e.key === "Escape") setOpen(false);
  };
  return html`<div class="tickerbox">
    <input id=${id} value=${value} placeholder="e.g. MSFT or Microsoft" autocomplete="off" role="combobox" aria-label=${label}
      aria-expanded=${show} aria-controls=${id + "-list"} aria-autocomplete="list"
      aria-activedescendant=${show ? `${id}-opt-${active}` : undefined}
      onInput=${(e) => { onChange(e.target.value.toUpperCase()); setOpen(true); setActive(0); }}
      onFocus=${() => setOpen(true)} onBlur=${() => setTimeout(() => setOpen(false), 120)} onKeyDown=${onKey} />
    ${exact && exact.name ? html`<div class="tname">${exact.name}</div>`
      : q && !show && matches.length ? html`<button type="button" class="tname link" onMouseDown=${(e) => { e.preventDefault(); pick(matches[0]); }}>Did you mean ${matches[0].symbol} (${matches[0].name})?</button>` : null}
    ${show ? html`<ul id=${id + "-list"} role="listbox" class="options">${matches.map((o, i) => html`<li key=${o.symbol} id=${`${id}-opt-${i}`}
        role="option" aria-selected=${i === active} class=${i === active ? "on" : ""} onMouseDown=${(e) => { e.preventDefault(); pick(o); }}>
        <b>${o.symbol}</b><span>${o.name}</span></li>`)}</ul>` : null}
  </div>`;
}

function PortfolioForm({ status, examples, onRun, busy, live, setLive, apply, simple, narrow, hasResult, loadPort, onSignIn }) {
  const { me, enabled } = useContext(Account);
  const [saveName, setSaveName] = useState(null);        // null: closed; a string: the name being typed
  const [saveMsg, setSaveMsg] = useState(null);
  const [holdings, setHoldings] = useState([{ ticker: "AAPL", weight: 1 }, { ticker: "JPM", weight: 1 }, { ticker: "XOM", weight: 1 }]);
  const [source, setSource] = useState("bundled");
  const [years, setYears] = useState(3);
  const [value, setValue] = useState(100000);
  const [conf, setConf] = useState({ 0.99: true, 0.975: true });
  const [models, setModels] = useState(null);
  const [combination, setCombination] = useState("equal");
  const [editing, setEditing] = useState(false);          // phones: the form folds into one line once there are results
  const demo = status && status.demo;
  const options = (status && status.tickers) || [];
  // the demo opens on its first example, already analyzed
  useEffect(() => {
    if (!demo || !examples.length) return;
    const first = examples[0].holdings.map((h) => ({ ...h }));
    setHoldings(first); setSource("stored");
    onRun({ ...request(), holdings: first, source: "stored", models: "all" });
  }, [demo, examples]);
  const total = holdings.reduce((s, h) => s + (parseFloat(h.weight) || 0), 0);
  const modelSet = models || (status ? status.default_models : "fast");

  const set = (i, k, v) => setHoldings(holdings.map((h, j) => (j === i ? { ...h, [k]: v } : h)));
  const loadExample = (name) => {
    const ex = examples.find((e) => e.name === name);
    if (ex) { setHoldings(ex.holdings.map((h) => ({ ...h }))); setSource(ex.source); }
  };
  const request = () => {
    const confidence = Object.keys(conf).filter((k) => conf[k]).map(Number).sort((a, b) => b - a);
    return { holdings: holdings.filter((h) => h.ticker.trim()).map((h) => ({ ticker: h.ticker.trim(), weight: parseFloat(h.weight) || 0 })),
      source, years: Number(years), value: Number(value), confidence, models: modelSet, combination };
  };
  const submit = (e) => { e.preventDefault(); onRun(request()); setEditing(false); };
  // "Use these weights" from the optimizer: replace the holdings and analyze again
  useEffect(() => {
    if (!apply) return;
    setHoldings(apply.holdings.map((h) => ({ ...h })));
    onRun({ ...request(), holdings: apply.holdings });
  }, [apply]);
  const canLive = source === "yahoo";
  // a saved portfolio from the account drawer fills the form and runs
  useEffect(() => {
    if (!loadPort) return;
    const hs = loadPort.holdings.map((h) => ({ ...h }));
    const src = demo ? "stored" : loadPort.source;
    setHoldings(hs); setSource(src); if (loadPort.value) setValue(loadPort.value);
    onRun({ ...request(), holdings: hs, source: src, value: loadPort.value || Number(value) });
  }, [loadPort]);
  const save = async (e) => {
    e.preventDefault(); setSaveMsg(null);
    const req = request();
    try { await api("POST", "/api/portfolios", { name: saveName, holdings: req.holdings, source: req.source, value: req.value }); setSaveMsg("Saved."); setSaveName(null); }
    catch (x) { setSaveMsg(x.message); }
  };

  if (narrow && hasResult && !editing) {
    const shown = holdings.filter((h) => h.ticker.trim());
    return html`<div class="panel side compact">
      <div><b>Your portfolio</b> · ${money(Number(value))}
        <div class="caption" style=${{ margin: 0 }}>${shown.map((h) => `${h.ticker} ${total > 0 ? Math.round((100 * (parseFloat(h.weight) || 0)) / total) : 0}%`).join(" · ")}</div></div>
      <button type="button" class="secondary" onClick=${() => setEditing(true)}>Edit</button>
    </div>`;
  }

  const advanced = html`
    <label><${T} k="confidence">Confidence levels<//></label>
    <div class="checks">
      ${[0.99, 0.975, 0.95].map((c) => html`<label key=${c}><input type="checkbox" checked=${!!conf[c]} onChange=${(e) => setConf({ ...conf, [c]: e.target.checked })} />${level(c)}%</label>`)}
    </div>
    <div class="row2">
      <div><label for="f-models">Models</label>
        <select id="f-models" value=${modelSet} onChange=${(e) => setModels(e.target.value)}>
          <option value="all">All 8 (incl. GARCH family)</option><option value="fast">Fast 4 (no GARCH)</option>
        </select></div>
      <div><label for="f-comb">Combine models by</label>
        <select id="f-comb" value=${combination} onChange=${(e) => setCombination(e.target.value)}>
          <option value="equal">Equal weights</option><option value="select">Best recent score</option><option value="exp">Exponential weights</option>
        </select></div>
    </div>`;
  return html`<form class="panel side" onSubmit=${submit}>
    <h2>Portfolio</h2>
    <label for="f-example">Start from an example</label>
    <select id="f-example" onChange=${(e) => loadExample(e.target.value)} value="">
      <option value="">Choose a preset…</option>
      ${examples.map((e) => html`<option key=${e.name} value=${e.name}>${e.name}</option>`)}
    </select>
    <label>${simple ? "What you hold" : "Holdings"} <span class="hintinline">(<${T} k="weight">weights<//> are relative${simple ? "" : html`; a negative weight is a <${T} k="short">short position<//>`})</span></label>
    <div class="holdings">
      <span class="hdr">Ticker or company</span><span class="hdr">Weight</span><span class="hdr" style=${{ textAlign: "right" }}>%</span><span></span>
      ${holdings.map((h, i) => html`<${React.Fragment} key=${i}>
        <${TickerInput} id=${"t" + i} value=${h.ticker} options=${options} onChange=${(v) => set(i, "ticker", v)} label=${`holding ${i + 1} ticker`} />
        <input type="number" step="any" value=${h.weight} onInput=${(e) => set(i, "weight", e.target.value)} aria-label=${`holding ${i + 1} weight`} />
        <span class="pct">${total > 0 ? ((100 * (parseFloat(h.weight) || 0)) / total).toFixed(1) : "–"}</span>
        <button type="button" class="icon" title="Remove" aria-label=${`remove holding ${i + 1}`} onClick=${() => setHoldings(holdings.filter((_, j) => j !== i))}>✕</button>
      <//>`)}
    </div>
    <div class="inline" style=${{ gap: "16px" }}>
      <button type="button" class="link" onClick=${() => setHoldings([...holdings, { ticker: "", weight: 1 }])}>+ Add holding</button>
      ${holdings.length > 1 ? html`<button type="button" class="link" onClick=${() => setHoldings(holdings.map((h) => ({ ...h, weight: 1 })))}>Split equally</button>` : null}
      ${!enabled ? null : html`<button type="button" class="link" onClick=${() => (me ? setSaveName(saveName == null ? "" : null) : onSignIn())}>Save…</button>`}
    </div>
    ${saveName == null ? null : html`<div class="inline" style=${{ gap: "8px", marginTop: "6px" }}>
      <input aria-label="portfolio name" placeholder="Name, e.g. Retirement" value=${saveName} maxLength="60" onInput=${(e) => setSaveName(e.target.value)}
        onKeyDown=${(e) => { if (e.key === "Enter") save(e); }} />
      <button type="button" class="secondary small" onClick=${save}>Save</button></div>`}
    ${saveMsg ? html`<p class="caption" role="status">${saveMsg}</p>` : null}

    <h2 style=${{ marginTop: "14px" }}>Settings</h2>
    <div class="row2">
      ${demo ? html`<div><label>Prices</label><div class="static">Daily closes to ${demo.data_to}</div></div>` : html`<div><label for="f-source">Data source</label>
        <select id="f-source" value=${source} onChange=${(e) => setSource(e.target.value)}>
          <option value="yahoo">Yahoo Finance${status && !status.yfinance ? " (needs yfinance)" : ""}</option>
          <option value="bundled">Bundled 6 stocks (offline)</option>
        </select></div>`}
      <div><label for="f-years">History (years)</label><input id="f-years" type="number" min="2" max=${demo ? demo.max_years : 15} value=${years} onInput=${(e) => setYears(e.target.value)} /></div>
    </div>
    <label for="f-value">Portfolio value (USD)</label>
    <input id="f-value" type="number" min="1" step="any" value=${value} onInput=${(e) => setValue(e.target.value)} />
    ${simple ? html`<details class="more"><summary>More settings</summary>${advanced}</details>` : advanced}
    ${demo ? null : html`<label class="checks" style=${{ marginTop: "12px" }}><input type="checkbox" checked=${live && canLive} disabled=${!canLive}
      onChange=${(e) => setLive(e.target.checked)} />Live: re-run every minute while the market is open${canLive ? "" : " (Yahoo Finance only)"}</label>`}
    <div class="btnrow">
      <button class="run" disabled=${busy}>${busy ? html`<span class="spinner"></span>Analyzing…` : "Analyze risk"}</button>
      ${demo ? null : html`<button type="button" class="secondary" disabled=${busy} title="Download prices again instead of using the copy saved in the last 12 hours"
        onClick=${() => onRun({ ...request(), refresh: true })}>Refresh data</button>`}
    </div>
    ${narrow && hasResult ? html`<button type="button" class="link" onClick=${() => setEditing(false)}>Cancel</button>` : null}
    <p class="hint">${demo ? `The examples are ready instantly. Your own portfolio (up to ${demo.max_holdings} holdings from ${demo.tickers.length} tickers) takes a few seconds, longer if other visitors are busy.`
      : modelSet === "all" ? "All 8 models take about 5 to 30 seconds." : "Fast models take about a second."}${simple || !status ? "" : ` Engine: ${status.engine}.`}</p>
  </form>`;
}

// ------------------------------------------------------------------ Phase 25: options on the holdings
const OPTION_PRESETS = {
  protect: { label: "Protect with puts", rows: (t) => t.map((u) => ({ underlying: u, kind: "put", strike_pct: 95, days: 30, contracts: 1, vol: "" })) },
  covered: { label: "Sell covered calls", rows: (t) => t.map((u) => ({ underlying: u, kind: "call", strike_pct: 105, days: 30, contracts: -1, vol: "" })) },
  straddle: { label: "Sell a straddle", rows: (t) => [{ underlying: t[0], kind: "call", strike_pct: 100, days: 30, contracts: -1, vol: "" }, { underlying: t[0], kind: "put", strike_pct: 100, days: 30, contracts: -1, vol: "" }] },
};
const SIMPLE_METHODS = { delta_normal: "Treating options like shares", hist_full: "Repriced, volatility held fixed",
  fhs_full_vol: "Repriced, volatility moving too", hist_full_vol: "Repriced, volatility moving too" };

function OptionsPanel({ input, years, simple }) {
  const [rows, setRows] = useState(() => OPTION_PRESETS.protect.rows(input.tickers.slice(0, 1)));
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const set = (i, k, v) => setRows(rows.map((r, j) => (j === i ? { ...r, [k]: v } : r)));
  const run = async () => {
    setBusy(true); setErr(null);
    try {
      const body = { holdings: input.tickers.map((t, i) => ({ ticker: t, weight: input.weights[i] })), value: input.value, source: input.source,
        years: years || 3, confidence: 0.99, options: rows.map((r) => ({ ...r, strike_pct: Number(r.strike_pct), days: Number(r.days), contracts: Number(r.contracts), vol: r.vol === "" ? null : Number(r.vol) })) };
      const resp = await fetch("/api/options", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      setRes(await readJson(resp, "options analysis failed"));
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  useEffect(() => { run(); }, []);
  const best = res && res.methods.find((m) => m.key === res.recommended);
  const dn = res && res.methods.find((m) => m.key === "delta_normal");
  const shown = res ? (simple ? res.methods.filter((m) => m.key === "delta_normal" || m.key === "hist_full" || m.key === res.recommended) : res.methods) : [];
  const moveLabels = res ? res.payoff.moves.map((m) => (m > 0 ? "+" : m < 0 ? "−" : "") + Math.abs(Math.round(100 * m)) + "%") : [];
  const shiftName = (v) => (v === 0 ? "implied vol unchanged" : `implied vol ${v > 0 ? "+" : "−"}${Math.abs(Math.round(100 * v))} points`);
  return html`<div class="panel">
    <h3>Add <${T} k="option">options<//> to this portfolio</h3>
    <p class="caption">${simple ? "Add bought or sold calls and puts on your holdings, then see how they change what the portfolio could lose. Positive contracts are bought, negative are sold; each contract covers 100 shares."
      : html`Options on the holdings, on top of the shares. Positive contracts are long, negative short; one contract = 100 shares. Priced by Black-Scholes with no dividends and a zero rate. Blank <${T} k="implied_vol">implied volatility<//> uses the VIX for SPY and the holding's EWMA volatility otherwise (Phase 26 will read it from option prices).`}</p>
    <div class="inline" style=${{ gap: "8px", flexWrap: "wrap", marginBottom: "8px" }}>
      ${Object.entries(OPTION_PRESETS).map(([k, pr]) => html`<button key=${k} type="button" class="secondary small" onClick=${() => setRows(pr.rows(input.tickers))}>${pr.label}</button>`)}
    </div>
    <div class="scroll" tabIndex="0"><table class="optrows">
      <thead><tr><th style=${{ textAlign: "left" }}>On</th><th style=${{ textAlign: "left" }}><${T} k="call">Call<//> / <${T} k="put">put<//></th><th><${T} k="strike">Strike<//> % of price</th><th>Days to expiry</th><th>Contracts</th><th><${T} k="implied_vol">Implied vol<//> %</th><th></th></tr></thead>
      <tbody>${rows.map((r, i) => html`<tr key=${i}>
        <td style=${{ textAlign: "left" }}><select aria-label=${`option ${i + 1} underlying`} value=${r.underlying} onChange=${(e) => set(i, "underlying", e.target.value)}>${input.tickers.map((t) => html`<option key=${t} value=${t}>${t}</option>`)}</select></td>
        <td style=${{ textAlign: "left" }}><select aria-label=${`option ${i + 1} type`} value=${r.kind} onChange=${(e) => set(i, "kind", e.target.value)}><option value="call">Call</option><option value="put">Put</option></select></td>
        <td><input aria-label=${`option ${i + 1} strike percent`} type="number" min="50" max="200" step="1" value=${r.strike_pct} onInput=${(e) => set(i, "strike_pct", e.target.value)} /></td>
        <td><input aria-label=${`option ${i + 1} days to expiry`} type="number" min="1" max="730" value=${r.days} onInput=${(e) => set(i, "days", e.target.value)} /></td>
        <td><input aria-label=${`option ${i + 1} contracts`} type="number" step="1" value=${r.contracts} onInput=${(e) => set(i, "contracts", e.target.value)} /></td>
        <td><input aria-label=${`option ${i + 1} implied volatility`} type="number" min="1" max="300" placeholder="auto" value=${r.vol} onInput=${(e) => set(i, "vol", e.target.value)} /></td>
        <td><button type="button" class="icon" aria-label=${`remove option ${i + 1}`} onClick=${() => setRows(rows.filter((_, j) => j !== i))}>✕</button></td></tr>`)}</tbody>
    </table></div>
    <div class="btnrow">
      <button type="button" class="link" disabled=${rows.length >= 8} onClick=${() => setRows([...rows, { underlying: input.tickers[0], kind: "put", strike_pct: 95, days: 30, contracts: 1, vol: "" }])}>+ Add option</button>
      <button type="button" class="run" disabled=${busy || !rows.length} onClick=${run}>${busy ? html`<span class="spinner"></span>Pricing…` : "Analyze with options"}</button>
    </div>
    ${err ? html`<div class="error" role="alert">${err}</div>` : null}
    ${res && best ? html`
      <ul class="plain" style=${{ marginTop: "14px" }}>
        <li>With these options the portfolio is worth <b>${money(res.value)}</b> (shares ${money(res.stock_value)}, options ${money(res.value - res.stock_value)}).</li>
        <li>On a bad day, the worst 1 in 100, it could lose about <b>${money(best.var)}</b>${simple ? "" : html` (<${T} k="full_reval">${best.label.toLowerCase()}<//>)`}.
          ${Math.abs(dn.var - best.var) > 0.2 * Math.abs(best.var) ? html` Treating the options as shares would say ${money(dn.var)}, ${dn.var < best.var ? "too little" : "too much"}: in Experiment 30 that shortcut failed on option books, mostly because it ignores changes in <${T} k="implied_vol">implied volatility<//>.` : ""}</li>
        <li>As days pass, the options ${res.greeks.theta_day >= 0 ? "earn" : "cost"} about <b>${money(Math.abs(res.greeks.theta_day))}</b> a day (<${T} k="greek_theta">theta<//>); if implied volatility rises 1 point, the portfolio ${res.greeks.vega_total >= 0 ? "gains" : "loses"} about <b>${money(Math.abs(res.greeks.vega_total))}</b> (<${T} k="greek_vega">vega<//>).</li>
      </ul>
      ${res.notes.length ? html`<p class="caption">${res.notes.join(" ")}</p>` : null}
      <div class="subhead">The options' profit and loss if prices moved now</div>
          <p class="caption">The options alone (the shares add a straight line). Every holding moves by the same percentage at once; three lines for implied volatility falling, unchanged and rising.</p>
          <${LineChart} dates=${moveLabels} xLabel=${(d) => d} width=${1100} height=${240}
            series=${res.payoff.vol_shifts.map((v, k) => ({ name: shiftName(v), color: css(["--s2", "--s1", "--s3"][k]), values: res.payoff.pnl[k], dash: v === 0 ? "" : "4 3" }))}
            yFormat=${(t) => (Math.abs(t) >= 10000 ? (t / 1000).toFixed(0) + "k" : t.toFixed(0))} />
        <div class="subhead">One-day 99% VaR of the whole portfolio, by method</div>
          <div class="scroll" tabIndex="0"><table>
            <thead><tr><th style=${{ textAlign: "left" }}>Method</th><th><${T} k="var">VaR<//></th><th><${T} k="es">ES<//></th></tr></thead>
            <tbody>${shown.map((m) => html`<tr key=${m.key} class=${m.key === res.recommended ? "total" : ""}>
              <td style=${{ textAlign: "left" }}>${simple ? SIMPLE_METHODS[m.key] || m.label : m.label}${m.key === res.recommended ? " ✓" : ""}${!simple && m.valid === false ? html` <span class="caption">(expansion not valid here)</span>` : null}
                ${simple ? null : html`<div class="caption" style=${{ margin: 0 }}>${m.note}</div>`}</td>
              <td>${money(m.var)}</td><td>${money(m.es)}</td></tr>`)}</tbody>
          </table></div>
          <p class="caption">✓ the method that held up best on option books in Experiment 30${res.vol_factor ? "" : " (the volatility methods need VIX history)"}.</p>
      <div class="subhead">Positions</div>
      <div class="scroll" tabIndex="0"><table>
        <thead><tr><th style=${{ textAlign: "left" }}>Position</th><th>Value</th><th><${T} k="greek_delta">Delta<//> (shares)</th>${simple ? null : html`<th><${T} k="greek_gamma">Gamma<//> $ per 1% move²</th>`}<th><${T} k="greek_vega">Vega<//> $/pt</th><th><${T} k="greek_theta">Theta<//> $/day</th>${simple ? null : html`<th>Implied vol</th>`}</tr></thead>
        <tbody>${res.positions.map((p) => { const opt = p.kind !== "stock"; return html`<tr key=${p.label}><td style=${{ textAlign: "left" }}>${p.label}</td><td>${money(p.value)}</td><td>${num(p.delta_shares, 1)}</td>
          ${simple ? null : html`<td>${opt ? num(p.dollar_gamma_1pct, 1) : ""}</td>`}<td>${opt ? num(p.vega_point, 1) : ""}</td><td>${opt ? num(p.theta_day, 1) : ""}</td>
          ${simple ? null : html`<td>${p.vol == null ? "" : pct(p.vol, 1) + " · " + p.vol_source}</td>`}</tr>`; })}</tbody>
      </table></div>` : busy ? html`<p class="caption"><span class="spinner"></span>Pricing the options…</p>` : null}
  </div>`;
}

// ------------------------------------------------------------------ Phase 24: the answer first
const DEFAULT_SHOCKS = [{ ticker: "SPY", shock: -20 }];     // what the stress tab starts with (the demo bakes this request)

function stressBody(input, shocks, horizon, reverse) {
  return { holdings: input.tickers.map((t, i) => ({ ticker: t, weight: input.weights[i] })), value: input.value, source: input.source,
    shocks: shocks.filter((x) => x.ticker.trim() && x.shock !== "").map((x) => ({ ticker: x.ticker.trim(), shock: Number(x.shock) / 100 })),
    horizon_days: Number(horizon), reverse_loss: Number(reverse) / 100, confidence: 0.99 };
}

function worstCrisis(res) {
  const avail = res ? res.scenarios.filter((s) => s.available && s.total_return != null) : [];
  return avail.length ? avail.reduce((a, b) => (b.total_return < a.total_return ? b : a)) : null;
}

function Summary({ r, stress, simple }) {
  const value = r.input.value, top = Math.max(...r.input.confidence);
  const comb = r.risk.next_day.find((x) => x.model === "combined" && x.confidence === top);
  const v = r.analytics.volatility;
  const bt = r.risk.backtest.find((b) => b.model === "combined" && Math.abs(b.confidence - top) < 1e-9);
  const days = bt ? Math.round(bt.expected / (1 - top)) : 0;
  const worst = worstCrisis(stress.res);
  const assets = r.analytics.assets.filter((a) => a.weight > 0);
  const lop = assets.length > 1 ? assets.reduce((a, b) => (b.risk_contribution - b.weight > a.risk_contribution - a.weight ? b : a)) : null;
  const forecast = !bt ? null
    : bt.kupiec_p < 0.05 && bt.breaches < bt.expected
      ? html`The <${T} k="backtest">forecasts have been cautious<//>: in the last ${days} trading days, losses were worse than the bad-day figure on ${bt.breaches} days, against about ${num(bt.expected, 1)} expected.`
      : bt.traffic_light === "green"
        ? html`The <${T} k="backtest">forecasts have held up<//>: in the last ${days} trading days, losses were worse than the bad-day figure on ${bt.breaches} days, against about ${num(bt.expected, 1)} expected.`
        : html`Treat the figures as optimistic: in a <${T} k="backtest">check of past forecasts<//> over the last ${days} trading days, losses were worse than the bad-day figure on ${bt.breaches} days, against about ${num(bt.expected, 1)} expected.`;
  return html`<section class="panel summary" aria-labelledby="sum-h">
    <h3 id="sum-h">In plain terms</h3>
    ${simple ? html`<div class="headline">
      <div><div class="k"><${T} k="var">Bad day<//> (1 in ${oneIn(top)})</div><div class="v neg">−${money(comb.var * value)}</div><div class="d">${pct(comb.var, 1)} of ${money(value)}</div></div>
      <div><div class="k"><${T} k="stress">Worst past crisis<//>, replayed</div><div class="v neg">${worst ? "−" + money(-worst.pnl) : stress.busy ? "…" : "–"}</div><div class="d">${worst ? `${worst.name}, ${signed(worst.total_return, 0)}` : stress.busy ? "checking past crises" : "not available"}</div></div>
      <div><div class="k"><${T} k="volatility">Typical yearly swing<//></div><div class="v">±${pct(v.realized_250, 0)}</div><div class="d">based on the last year</div></div>
    </div>` : null}
    <ul class="plain">
      <li>On a bad day, the worst 1 day in ${oneIn(top)}, this ${money(value)} portfolio could lose about <b>${money(comb.var * value)}</b> (${pct(comb.var, 1)}). On those worst days the <${T} k="es">average loss<//> is about <b>${money(comb.es * value)}</b>.</li>
      <li>${worst ? html`If the ${worst.name} (${worst.from.slice(0, 7)} to ${worst.to.slice(0, 7)}) happened again, it would lose about <b>${money(-worst.pnl)}</b> (${pct(-worst.total_return, 0)}), ${num(-worst.total_return / comb.var, 0)} times the bad-day figure. Crises are rare but much bigger than ordinary bad days.`
        : stress.busy ? html`<span class="spinner"></span>Replaying past crises…` : stress.err ? "Past crises could not be replayed for this portfolio." : "None of the past crises in the list covers these holdings."}</li>
      ${forecast ? html`<li>${forecast}</li>` : null}
      ${lop ? html`<li>${lop.risk_contribution - lop.weight > 0.05
        ? html`<b>${lop.ticker}</b> is ${pct(lop.weight, 0)} of the money but ${pct(lop.risk_contribution, 0)} of the day-to-day <${T} k="risk_share">risk<//>.`
        : html`Each holding's share of the <${T} k="risk_share">risk<//> is close to its share of the money.`}</li>` : null}
    </ul>
    <p class="caption">From daily prices ${r.data.start} to ${r.data.end}. Past patterns can break: these are estimates, not predictions or investment advice.${simple && r.data.notes.length ? " " + r.data.notes.join(" ") : ""}</p>
  </section>`;
}

const TABS = [["overview", "Overview"], ["risk", "Risk detail"], ["stress", "Stress tests"], ["options", "Options"], ["improve", "Improve"], ["live", "Live"]];

function TabBar({ tab, setTab }) {
  const onKey = (e, i) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const next = TABS[(i + step + TABS.length) % TABS.length][0];
    setTab(next);
    document.getElementById("tab-" + next).focus();
  };
  return html`<div class="tabbar" role="tablist" aria-label="Result sections">
    ${TABS.map(([k, name], i) => html`<button key=${k} id=${"tab-" + k} role="tab" type="button" aria-selected=${tab === k} aria-controls=${"panel-" + k}
      tabIndex=${tab === k ? 0 : -1} class=${tab === k ? "on" : ""} onClick=${() => setTab(k)} onKeyDown=${(e) => onKey(e, i)}>${name}</button>`)}
  </div>`;
}

// panels stay mounted while hidden, so a running live stream or a chosen scenario survives switching tabs
const Panel = ({ k, tab, children }) => html`<div role="tabpanel" id=${"panel-" + k} aria-labelledby=${"tab-" + k} hidden=${tab !== k} class="tabpanel">${children}</div>`;

function Results({ r, liveRunning, onApply, status, simple, tab, setTab, shownJob, onResult, onSignIn }) {
  const levels = Object.keys(r.risk.forecasts);
  const [lvl, setLvl] = useState(levels[0]);
  const a = r.analytics, v = a.volatility, value = r.input.value;
  const next = r.risk.next_day;
  const top = Math.max(...r.input.confidence);
  const comb = next.find((x) => x.model === "combined" && x.confidence === top);
  const fc = r.risk.forecasts[lvl];
  const breaches = useMemo(() => fc.loss.map((l, i) => (fc.combined_var[i] != null && l > fc.combined_var[i] ? { i, v: 100 * l, color: css("--bad") } : null)).filter(Boolean), [fc]);
  const bt = r.risk.backtest.filter((b) => (100 * b.confidence).toString() === lvl || (100 * b.confidence).toFixed(1) === lvl);
  const btc = bt.find((b) => b.model === "combined");
  const tl = (t) => html`<span class=${"badge " + t}>${t}</span>`;
  const lt = r.latest;
  const h10 = a.horizon.rows.find((x) => x.method === "sqrt_time_fhs_ewma" && Math.abs(x.confidence - top) < 1e-9);
  const L = level(top);

  const [stress, setStress] = useState({ res: null, err: null, busy: true });
  const runStress = async (body) => {
    setStress((s) => ({ ...s, busy: true, err: null }));
    try {
      const resp = await fetch("/api/stress", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const out = await readJson(resp, "stress test failed");
      setStress({ res: out, err: null, busy: false });
    } catch (e) { setStress((s) => ({ ...s, err: e.message, busy: false })); }
  };
  useEffect(() => { runStress(stressBody(r.input, DEFAULT_SHOCKS, 10, 20)); }, []);
  const apply = (t, w) => { onApply(t, w); setTab("overview"); };

  return html`<div class="main">
    ${r.live ? html`<${LiveBar} live=${r.live} running=${liveRunning} />` : null}
    ${r.data.notes.length && !simple ? html`<div class="notes">${r.data.notes.map((n) => html`<p key=${n}>${n}</p>`)}</div>` : null}
    <${TabBar} tab=${tab} setTab=${setTab} />

    <${Panel} k="overview" tab=${tab}>
      <${Summary} r=${r} stress=${stress} simple=${simple} />
      ${simple ? null : html`<div class="kpis">
        <div class="kpi"><div class="k">${r.live && r.live.provisional ? "Today so far (provisional)" : "Latest day"}</div>
          <div class=${"v " + tone(lt.pnl)}>${lt.pnl > 0 ? "+" : ""}${money(lt.pnl)}</div><div class="d">${signed(lt.return)} · ${lt.date} vs ${lt.previous}</div></div>
        <div class="kpi"><div class="k">1-day ${L}% <${T} k="var">VaR<//> (combined)</div><div class="v">${money(comb.var * value)}</div><div class="d">${pct(comb.var)} of the portfolio</div></div>
        <div class="kpi"><div class="k">1-day ${L}% <${T} k="es">Expected Shortfall<//></div><div class="v">${money(comb.es * value)}</div><div class="d">average loss on the worst days, ${pct(comb.es)}</div></div>
        <div class="kpi"><div class="k"><${T} k="volatility">Volatility<//>, annualized</div><div class="v">${pct(v.realized_250, 1)}</div><div class="d">last year · GARCH next day ${pct(v.garch_next_day, 1)}</div></div>
        <div class="kpi"><div class="k"><${T} k="drawdown">Max drawdown<//></div><div class="v">${pct(-a.returns.max_drawdown, 1)}</div><div class="d">${a.returns.max_drawdown_peak} → ${a.returns.max_drawdown_trough}</div></div>
        <div class="kpi"><div class="k"><${T} k="horizon">10-day<//> ${L}% VaR</div><div class="v">${h10 ? money(h10.var * value) : "–"}</div><div class="d">${h10 ? pct(h10.var) + " · √10 × filtered historical" : "needs a 99% or 97.5% level"}</div></div>
        <div class="kpi"><div class="k"><${T} k="diversification">Diversification ratio<//></div><div class="v">${num(a.diversification_ratio)}×</div><div class="d">${a.short_exposure > 0 ? html`<${T} k="gross">gross exposure<//> ${pct(a.gross_exposure, 0)}, shorts ${pct(a.short_exposure, 0)}` : "1.00× means no diversification benefit"}</div></div>
      </div>`}
      <div class="grid2">
        <div class="panel"><h3>Portfolio value</h3><p class="caption">What 100 invested at the start would be worth, rebalanced to these weights every day.</p>
          <${LineChart} dates=${a.series.dates} series=${[{ name: "value", color: css("--s1"), values: a.series.value }]} yFormat=${(t) => t.toFixed(0)} /></div>
        ${simple ? html`<div class="panel"><h3>Where the risk comes from</h3>
          <p class="caption">Top bar: each holding's share of the money. Bottom bar: its <${T} k="risk_share">share of the risk<//>. A holding whose bottom bar is longer adds more risk than its size suggests.</p>
          <${ContributionBars} assets=${a.assets} /></div>` : html`<${ComponentsPanel} a=${a} value=${value} />`}
      </div>
    <//>

    <${Panel} k="risk" tab=${tab}>
      <${BacktestPanel} r=${r} simple=${simple} shownJob=${shownJob} onSignIn=${onSignIn} />
      <${FullAnalysisJob} r=${r} shownJob=${shownJob} onResult=${onResult} />
      ${simple ? null : html`<div class="panel">
        <h3>Next-day risk by model</h3>
        <p class="caption">Each model forecasts tomorrow's loss from the last 250 days. <${T} k="var">VaR<//>: the loss exceeded on only ${(100 * (1 - top)).toFixed(1)}% of days. <${T} k="es">ES<//>: the average loss on those days. Data ${r.data.start} to ${r.data.end} (${r.data.rows} days), ${r.risk.engine} engine.</p>
        <div class="scroll" tabIndex="0"><table>
          <thead><tr><th>Model</th>${r.input.confidence.map((c) => html`<th key=${"v" + c}>VaR ${level(c)}%</th><th key=${"e" + c}>ES ${level(c)}%</th>`)}<th>Weight</th></tr></thead>
          <tbody>${[...r.risk.models, "combined"].map((m) => html`<tr key=${m} class=${m === "combined" ? "total" : ""}><td><${T} k=${MODEL_TERM[m] || "combined"}>${MODEL_LABEL[m] || m}<//></td>
            ${r.input.confidence.map((c) => { const x = next.find((y) => y.model === m && y.confidence === c); return html`<td key=${"v" + c}>${pct(x.var)} <span class="caption">${money(x.var * value)}</span></td><td key=${"e" + c}>${pct(x.es)}</td>`; })}
            <td>${m === "combined" ? "" : pct(next.find((y) => y.model === m && y.confidence === top).weight, 0)}</td></tr>`)}</tbody>
        </table></div>
      </div>`}
      <div class="panel">
        <h3>Did the forecasts hold?</h3>
        <p class="caption">Bars: each day's real loss. Line: the forecast made the day before (combined <${T} k="var">VaR<//>). Red dots: <${T} k="breach">breaches<//>, days the loss was bigger than the forecast.</p>
        ${levels.length > 1 ? html`<div class="tabs">${levels.map((l) => html`<button type="button" key=${l} class=${l === lvl ? "on" : ""} aria-pressed=${l === lvl} onClick=${() => setLvl(l)}>${l}%</button>`)}</div>` : null}
        <${LineChart} dates=${fc.dates} width=${1100} height=${260} bars=${{ name: "daily loss", color: css("--line"), values: fc.loss.map((l) => 100 * l) }}
          series=${[{ name: "combined VaR", color: css("--s1"), values: fc.combined_var.map((x) => (x == null ? null : 100 * x)) }]} markers=${breaches} yFormat=${(t) => t.toFixed(1) + "%"} />
        ${simple ? (btc ? html`<p class="plainline">${btc.breaches} breaches where about ${num(btc.expected, 1)} were expected: ${btc.traffic_light === "green" ? "about right." : btc.breaches > btc.expected ? "the forecasts were too low." : "the forecasts were cautious."}</p>` : null) : html`
        <div class="scroll" tabIndex="0" style=${{ marginTop: "12px" }}><table>
          <thead><tr><th>Model</th><th><${T} k="breach">Breaches<//></th><th>Expected</th><th><${T} k="kupiec">Kupiec p<//></th><th><${T} k="christoffersen">Clustering p<//></th><th><${T} k="basel">Basel light<//></th><th><${T} k="z2">ES test Z2<//></th></tr></thead>
          <tbody>${bt.map((b) => html`<tr key=${b.model} class=${b.model === "combined" ? "total" : ""}><td>${MODEL_LABEL[b.model] || b.model}</td><td>${b.breaches}</td><td>${num(b.expected, 1)}</td>
            <td class=${b.kupiec_p < 0.05 ? "flag" : ""}>${num(b.kupiec_p, 3)}</td><td class=${b.christoffersen_p < 0.05 ? "flag" : ""}>${num(b.christoffersen_p, 3)}</td><td>${tl(b.traffic_light)}</td><td>${num(b.z2, 2)}</td></tr>`)}</tbody>
        </table></div>
        <p class="caption" style=${{ marginTop: "8px" }}>p below 0.05 (red) flags a model: too many or too few breaches (Kupiec) or breaches that cluster (Christoffersen). Z2 above 0 means ES was too small.</p>`}
      </div>
      <div class="grid2">
        <div class="panel"><h3><${T} k="volatility">Volatility<//> over time</h3><p class="caption">How rough the market has been, as a yearly figure: over the last 20 and 60 days, and the <${T} k="ewma">EWMA<//> estimate, which reacts fastest.</p>
          <${LineChart} dates=${a.series.return_dates} series=${[{ name: "20-day", color: css("--s2"), values: a.series.vol20, width: 1.2 }, { name: "60-day", color: css("--s1"), values: a.series.vol60 }, { name: "EWMA", color: css("--s3"), values: a.series.ewma, dash: "4 3" }]} yFormat=${(t) => (100 * t).toFixed(0) + "%"} /></div>
        <div class="panel"><h3><${T} k="correlation">Correlations<//></h3><p class="caption">Daily returns, last 250 days. Low or negative numbers are what spread the risk.</p>
          ${a.assets.length > 1 ? html`<${Heatmap} tickers=${a.assets.map((x) => x.ticker)} corr=${a.correlation} />` : html`<p class="caption">Add a second holding to see correlations.</p>`}</div>
      </div>
      ${simple ? html`<p class="caption center">Expert mode adds the model-by-model forecasts, the statistical tests, <${T} k="horizon">10-day risk<//> and tail statistics.</p>` : html`
      <div class="grid2">
        <${HorizonPanel} h=${a.horizon} value=${value} />
        <div class="panel"><h3>Volatility models</h3><div class="facts">
          <span>Realized, whole period</span><span>${pct(v.realized_full, 1)}</span>
          <span>Realized, last 250 / 60 / 20 days</span><span>${pct(v.realized_250, 1)} / ${pct(v.realized_60, 1)} / ${pct(v.realized_20, 1)}</span>
          <span><${T} k="ewma">EWMA<//> today (λ = 0.94)</span><span>${pct(v.ewma_now, 1)}</span>
          <span><${T} k="garch">GARCH(1,1)<//> next day</span><span>${pct(v.garch_next_day, 1)}</span>
          <span>GARCH long-run level</span><span>${pct(v.garch_long_run, 1)}</span>
          <span>GARCH <${T} k="persistence">persistence α + β<//></span><span>${num(v.garch_persistence, 3)}</span>
          <span><${T} k="half_life">Half-life<//> of a volatility shock</span><span>${v.garch_half_life_days == null ? "–" : num(v.garch_half_life_days, 0) + " days"}</span>
        </div></div>
      </div>
      <div class="panel"><h3>Tail facts</h3><div class="facts">
        <span>Annualized return</span><span>${pct(a.returns.annualized_return, 1)}</span>
        <span><${T} k="tails">Skewness / excess kurtosis<//></span><span>${num(a.returns.skew)} / ${num(a.returns.excess_kurtosis)}</span>
        <span>Worst 5-day stretch (from ${a.returns.worst_week.start})</span><span>${pct(a.returns.worst_week.return)} · ${money(a.returns.worst_week.return * value)}</span>
        ${a.returns.worst_days.map((d) => html`<${React.Fragment} key=${d.date}><span>Worst day ${d.date}</span><span>${pct(d.return)} · ${money(d.return * value)}</span><//>`)}
        <span>Current drawdown</span><span>${pct(-a.returns.current_drawdown, 1)}</span>
      </div></div>`}
    <//>

    <${Panel} k="stress" tab=${tab}><${StressPanel} input=${r.input} stress=${stress} run=${runStress} simple=${simple} /><//>
    <${Panel} k="options" tab=${tab}><${OptionsPanel} input=${r.input} years=${r.input.years} simple=${simple} /><//>
    <${Panel} k="improve" tab=${tab}><${OptimizerPanel} input=${r.input} onApply=${apply} simple=${simple} /><//>
    <${Panel} k="live" tab=${tab}><${StreamPanel} input=${r.input} demo=${status && status.demo} simple=${simple} /><//>
  </div>`;
}

// errors from the server are sentences; busy (503) and rate limits (429) also say when to try again
async function readJson(resp, fallback) {
  let body = null;
  try { body = await resp.json(); } catch (e) { /* not JSON: a proxy or a server that is waking up */ }
  if (resp.ok && body) return body;
  const wait = resp.headers.get("Retry-After");
  const msg = (body && body.error) || (resp.status >= 500 ? "the server did not answer properly; it may be waking up, so try again in a minute" : fallback);
  throw new Error(wait && (resp.status === 503 || resp.status === 429) ? `${msg} (try again in about ${wait} seconds)` : msg);
}

// ------------------------------------------------------------------ Phase 26: accounts, saved portfolios, jobs
// The session lives in an HttpOnly cookie the page never sees; every change is a JSON request, which the server
// requires so that another site cannot submit a form here.
const Account = createContext({ me: null, enabled: false });
async function api(method, path, body) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== undefined) opts.body = JSON.stringify(body);
  return readJson(await fetch(path, opts), "the request failed");
}
const JOB_STATE = { queued: "waiting", running: "running", failed: "retrying", done: "done", dead: "failed" };
const BT_LABEL = { historical: "Historical", parametric: "Normal (parametric)", ewma: "EWMA", fhs: "Filtered historical", monte_carlo: "Monte Carlo",
  garch: "GARCH", fhs_garch: "GARCH filtered", garch_t: "GARCH Student-t", garch_evt: "GARCH + EVT" };
const holdingsOf = (inp) => inp.tickers.map((t, i) => ({ ticker: t, weight: inp.weights[i] }));
const when = (iso) => (iso ? iso.slice(0, 16).replace("T", " ") : "");

function Modal({ label, onClose, children }) {
  const ref = useRef(null);
  useEffect(() => {
    const prev = document.activeElement;
    const f = ref.current && ref.current.querySelector("input, button");
    if (f) f.focus();
    const key = (e) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", key);
    return () => { document.removeEventListener("keydown", key); if (prev && prev.focus) prev.focus(); };
  }, []);
  return html`<div class="scrim center" onMouseDown=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
    <div ref=${ref} class="modal" role="dialog" aria-modal="true" aria-label=${label}>
      <div class="drawer-head"><h3>${label}</h3><button type="button" class="icon" aria-label="Close" onClick=${onClose}>✕</button></div>
      ${children}
    </div></div>`;
}

function AuthModal({ onDone, onClose }) {
  const [mode, setMode] = useState("login");
  const [name, setName] = useState("");
  const [pw, setPw] = useState("");
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault(); setBusy(true); setErr(null);
    try { const r = await api("POST", mode === "login" ? "/api/auth/login" : "/api/auth/signup", { username: name, password: pw }); onDone(r.user); }
    catch (x) { setErr(x.message); } finally { setBusy(false); }
  };
  return html`<${Modal} label=${mode === "login" ? "Sign in" : "Create an account"} onClose=${onClose}>
    <form onSubmit=${submit}>
      <label for="a-name">Username</label>
      <input id="a-name" autocomplete="username" value=${name} onInput=${(e) => setName(e.target.value)} />
      <label for="a-pw">Password</label>
      <input id="a-pw" type="password" autocomplete=${mode === "login" ? "current-password" : "new-password"} value=${pw} onInput=${(e) => setPw(e.target.value)} />
      ${mode === "signup" ? html`<p class="caption">3 to 32 lowercase letters, digits, - or _; a password of at least 10 characters. No email is asked for, so a forgotten password cannot be reset.</p>` : null}
      ${err ? html`<div class="error" role="alert" style=${{ marginTop: "10px" }}>${err}</div>` : null}
      <button class="run" disabled=${busy}>${busy ? "…" : mode === "login" ? "Sign in" : "Create account"}</button>
    </form>
    <button type="button" class="link" style=${{ marginTop: "10px" }} onClick=${() => { setMode(mode === "login" ? "signup" : "login"); setErr(null); }}>
      ${mode === "login" ? "No account? Create one" : "Have an account? Sign in"}</button>
    <p class="caption" style=${{ marginTop: "12px" }}>An account saves portfolios and runs long jobs in the background. It stores your username, a scrypt hash of the password, your portfolios and your jobs, nothing else; deleting the account deletes all of it.</p>
  <//>`;
}

function AccountDrawer({ me, onClose, onLoad, onShowJob, onSignedOut }) {
  const [ports, setPorts] = useState(null);
  const [jobs, setJobs] = useState(null);
  const [err, setErr] = useState(null);
  const [del, setDel] = useState(false);
  const [pw, setPw] = useState("");
  const ref = useRef(null);
  const load = () => {
    api("GET", "/api/portfolios").then((r) => setPorts(r.portfolios)).catch((e) => setErr(e.message));
    api("GET", "/api/jobs").then((r) => setJobs(r.jobs)).catch((e) => setErr(e.message));
  };
  useEffect(() => {
    load(); if (ref.current) ref.current.focus();
    const key = (e) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, []);
  const remove = async (id) => { try { setPorts((await api("DELETE", "/api/portfolios/" + id)).portfolios); } catch (e) { setErr(e.message); } };
  const signOut = async () => { try { await api("POST", "/api/auth/logout"); } finally { onSignedOut(); } };
  const deleteAccount = async (e) => {
    e.preventDefault();
    try { await api("DELETE", "/api/me", { password: pw }); onSignedOut(); } catch (x) { setErr(x.message); }
  };
  return html`<div class="scrim" onMouseDown=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
    <aside ref=${ref} class="drawer" role="dialog" aria-modal="true" aria-label="Your account" tabIndex="-1">
      <div class="drawer-head"><h3>${me.username}</h3><button type="button" class="icon" aria-label="Close account" onClick=${onClose}>✕</button></div>
      ${err ? html`<div class="error" role="alert">${err}</div>` : null}
      <div class="subhead">My portfolios</div>
      ${ports == null ? html`<p class="caption">Loading…</p>` : !ports.length ? html`<p class="caption">None yet. Use <b>Save</b> under the holdings.</p>`
        : html`<ul class="acctlist">${ports.map((p) => html`<li key=${p.id}>
            <button type="button" class="link" onClick=${() => { onLoad(p); onClose(); }}>${p.name}</button>
            <span class="caption">${p.holdings.map((h) => h.ticker).join(", ")}</span>
            <button type="button" class="icon" aria-label=${"delete " + p.name} title="Delete" onClick=${() => remove(p.id)}>✕</button></li>`)}</ul>`}
      <div class="subhead" style=${{ marginTop: "16px" }}>Run history</div>
      ${jobs == null ? html`<p class="caption">Loading…</p>` : !jobs.length ? html`<p class="caption">No jobs yet. Start a backtest from the Risk detail tab.</p>`
        : html`<ul class="acctlist">${jobs.map((j) => html`<li key=${j.id}>
            <button type="button" class="link" onClick=${() => { onShowJob(j); onClose(); }}>${j.kind === "backtest" ? `Backtest, ${j.request.years} years` : "Full analysis"}</button>
            <span class="caption">${j.request.holdings.map((h) => h.ticker).join(", ")} · ${when(j.created_at)}</span>
            <span class=${"jobstate " + j.status}>${JOB_STATE[j.status]}</span></li>`)}</ul>`}
      <div class="btnrow" style=${{ marginTop: "20px" }}><button type="button" class="secondary" onClick=${signOut}>Sign out</button><span></span></div>
      ${del ? html`<form onSubmit=${deleteAccount} style=${{ marginTop: "16px" }}>
          <label for="d-pw">Password, to delete the account and everything saved with it</label>
          <input id="d-pw" type="password" autocomplete="current-password" value=${pw} onInput=${(e) => setPw(e.target.value)} />
          <div class="inline" style=${{ gap: "10px", marginTop: "8px" }}><button class="secondary danger">Delete for good</button>
            <button type="button" class="link" onClick=${() => setDel(false)}>Cancel</button></div></form>`
        : html`<button type="button" class="link" style=${{ marginTop: "16px" }} onClick=${() => setDel(true)}>Delete account…</button>`}
    </aside></div>`;
}

// Poll a job until it ends; hand back its latest state
function useJob(id) {
  const [job, setJob] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    if (!id) { setJob(null); return undefined; }
    let stop = false, timer = null;
    const tick = async () => {
      try {
        const j = await api("GET", "/api/jobs/" + id);
        if (stop) return;
        setJob(j); setErr(null);
        if (j.status === "done" || j.status === "dead") return;
      } catch (e) { if (stop) return; setErr(e.message); }
      timer = setTimeout(tick, 1500);
    };
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, [id]);
  return [job, err];
}

function JobProgress({ job }) {
  if (!job || job.status === "done") return null;
  if (job.status === "dead") return html`<div class="error" role="alert"><b>The job failed:</b> ${job.error || "unknown error"}</div>`;
  const p = job.progress || 0;
  return html`<div role="status" style=${{ marginTop: "10px" }}>
    <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow=${Math.round(100 * p)}><i style=${{ width: `${Math.max(2, 100 * p)}%` }}></i></div>
    <p class="caption">${job.status === "queued" ? "Waiting for a worker…" : job.status === "failed" ? `Retrying (attempt ${job.attempts + 1}): ${job.error || ""}` : job.message || "Running…"}
      ${" "}You can leave this page; the job keeps running and appears under your account.</p></div>`;
}

function BacktestPanel({ r, simple, shownJob, onSignIn }) {
  const { me, enabled, status } = useContext(Account);
  const methodsAll = (status && status.backtest_methods) || [];
  const maxYears = (status && status.max_years) || 10;
  const [years, setYears] = useState(Math.min(5, maxYears));
  const [conf, setConf] = useState(0.99);
  const [methods, setMethods] = useState({ historical: true, ewma: true, fhs: true });
  const [id, setId] = useState(shownJob && shownJob.kind === "backtest" ? shownJob.id : null);
  const [err, setErr] = useState(null);
  useEffect(() => { if (shownJob && shownJob.kind === "backtest") setId(shownJob.id); }, [shownJob]);
  const [job, pollErr] = useJob(me ? id : null);
  if (!enabled) return null;
  const start = async () => {
    setErr(null);
    const chosen = methodsAll.filter((m) => methods[m]);
    try {
      const j = await api("POST", "/api/jobs", { kind: "backtest", request: { holdings: holdingsOf(r.input), source: r.input.source, value: r.input.value, years: Number(years), confidence: conf, methods: chosen } });
      setId(j.id);
    } catch (e) { setErr(e.message); }
  };
  const res = job && job.status === "done" ? job.result : null;
  const running = job && !["done", "dead"].includes(job.status);
  const names = res ? Object.keys(res.methods) : [];
  const colors = ["--s1", "--s2", "--s3", "--s4", "--muted"];
  return html`<div class="panel">
    <h3>Long <${T} k="backtest">backtest<//></h3>
    <p class="caption">${simple ? "Replay many years: every day, forecast the next day's bad-day figure from the year before, then count how often the real loss was worse. Runs in the background."
      : "Rolling 250-day window, re-estimated every day, over up to " + maxYears + " years; Kupiec and Christoffersen tests and the Basel traffic light per method. Runs as a job on a worker, retried if the worker dies."}</p>
    ${!me ? html`<p class="caption"><button type="button" class="link" onClick=${onSignIn}>Sign in</button> to run one; jobs are kept under your account.</p>` : html`
    <div class="row2">
      <div><label for="b-years">Years tested</label><input id="b-years" type="number" min="2" max=${maxYears} value=${years} onInput=${(e) => setYears(e.target.value)} /></div>
      <div><label for="b-conf">Confidence</label><select id="b-conf" value=${conf} onChange=${(e) => setConf(Number(e.target.value))}>
        ${[0.99, 0.975, 0.95].map((c) => html`<option key=${c} value=${c}>${level(c)}%</option>`)}</select></div>
    </div>
    <label>Methods</label>
    <div class="checks">${methodsAll.map((m) => html`<label key=${m}><input type="checkbox" checked=${!!methods[m]} onChange=${(e) => setMethods({ ...methods, [m]: e.target.checked })} />${BT_LABEL[m] || m}</label>`)}</div>
    <div><button type="button" class="secondary" style=${{ marginTop: "12px" }} disabled=${running} onClick=${start}>${running ? "Running…" : "Run backtest"}</button></div>
    ${err || pollErr ? html`<div class="error" role="alert" style=${{ marginTop: "10px" }}>${err || pollErr}</div>` : null}
    <${JobProgress} job=${job} />
    ${res ? html`<div style=${{ marginTop: "12px" }}>
      <div class="subhead">${res.input.holdings.map((h) => h.ticker).join(", ")} · ${res.dates[0]} to ${res.dates[res.dates.length - 1]} · ${level(res.input.confidence)}% · ${res.seconds.toFixed(1)} s</div>
      <${LineChart} dates=${res.dates} height=${220} bars=${{ name: "daily loss", color: css("--line"), values: res.loss.map((v) => v * res.input.value) }}
        series=${names.map((m, i) => ({ name: BT_LABEL[m] || m, color: css(colors[i % colors.length]), values: res.methods[m].var.map((v) => v * res.input.value) }))}
        yFormat=${(v) => money(v)} />
      <div class="scroll" tabIndex="0"><table><thead><tr><th>Method</th><th>Days</th><th><${T} k="breach">Breaches<//></th><th>Rate</th><th>Expected</th>
          ${simple ? null : html`<th>Kupiec p</th><th>Christoffersen p</th>`}<th>Traffic light</th></tr></thead>
        <tbody>${names.map((m) => { const s = res.methods[m]; return html`<tr key=${m}><td>${BT_LABEL[m] || m}</td><td>${s.n_obs}</td><td>${s.n_breaches}</td>
          <td>${pct(s.breach_rate, 2)}</td><td>${pct(1 - res.input.confidence, 1)}</td>
          ${simple ? null : html`<td>${s.kupiec_p == null ? "–" : s.kupiec_p.toFixed(3)}</td><td>${s.christoffersen_p == null ? "–" : s.christoffersen_p.toFixed(3)}</td>`}
          <td><span class=${"light " + s.traffic_light}>${s.traffic_light}</span></td></tr>`; })}</tbody></table></div>
      <p class="caption" style=${{ marginTop: "6px" }}>${simple ? "Close to the expected rate is good; far above means the method underestimated losses."
        : "p below 0.05 rejects the method at 5%: Kupiec on the breach count, Christoffersen on breaches clustering. Traffic light on the last 250 forecasts."}</p>
      ${res.notes && res.notes.length ? html`<div class="notes"><p>${res.notes.join(" ")}</p></div>` : null}
    </div>` : null}`}
  </div>`;
}

// Signed-in visitors can run the full set of models as a job, without the public demo's time limit
function FullAnalysisJob({ r, shownJob, onResult }) {
  const { me, enabled, demo } = useContext(Account);
  const [id, setId] = useState(shownJob && shownJob.kind === "analysis" ? shownJob.id : null);
  const [err, setErr] = useState(null);
  useEffect(() => { if (shownJob && shownJob.kind === "analysis") setId(shownJob.id); }, [shownJob]);
  const [job, pollErr] = useJob(me ? id : null);
  const shown = useRef(null);
  useEffect(() => { if (job && job.status === "done" && shown.current !== job.id) { shown.current = job.id; onResult(job.result); } }, [job]);
  if (!enabled || !me || !demo) return null;
  const start = async () => {
    setErr(null);
    try { setId((await api("POST", "/api/jobs", { kind: "analysis", request: { holdings: holdingsOf(r.input), source: r.input.source, value: r.input.value, years: r.input.years } })).id); }
    catch (e) { setErr(e.message); }
  };
  const running = job && !["done", "dead"].includes(job.status);
  return html`<div class="panel">
    <h3>All eight models</h3>
    <p class="caption">The demo answers at once with the fast models. As a background job the GARCH family runs too, at low priority, with no time limit.</p>
    <button type="button" class="secondary" disabled=${running} onClick=${start}>${running ? "Running…" : "Run all eight as a job"}</button>
    ${err || pollErr ? html`<div class="error" role="alert" style=${{ marginTop: "10px" }}>${err || pollErr}</div>` : null}
    <${JobProgress} job=${job} />
    ${job && job.status === "done" ? html`<p class="caption">Done: the results above now include all eight models.</p>` : null}
  </div>`;
}

function App() {
  const [status, setStatus] = useState(null);
  const [examples, setExamples] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [mode, setModeState] = useState(() => (store.get("qre-mode") === "expert" ? "expert" : "simple"));
  const setMode = (m) => { setModeState(m); store.set("qre-mode", m); };
  const simple = mode === "simple";
  const fromHash = () => { const h = location.hash.slice(1); return TABS.some(([k]) => k === h) ? h : "overview"; };
  const [tab, setTabState] = useState(fromHash);
  const setTab = (t) => { setTabState(t); history.replaceState(null, "", t === "overview" ? location.pathname + location.search : "#" + t); };
  useEffect(() => { const f = () => setTabState(fromHash()); window.addEventListener("hashchange", f); return () => window.removeEventListener("hashchange", f); }, []);
  const narrow = useMedia("(max-width: 960px)");
  const [pop, setPop] = useState(null);                 // { k, anchor }: one explanation open at a time
  const [drawer, setDrawer] = useState(false);
  const gloss = useMemo(() => ({ open: (k, anchor) => setPop((p) => (p && p.k === k && p.anchor === anchor ? null : { k, anchor })) }), []);
  useEffect(() => {
    fetch("/api/status").then((r) => r.json()).then(setStatus).catch(() => setError("Cannot reach the qre server."));
    fetch("/api/examples").then((r) => r.json()).then(setExamples).catch(() => {});
  }, []);
  const [live, setLive] = useState(false);
  const [liveRunning, setLiveRunning] = useState(false);
  const [apply, setApply] = useState(null);
  const onApply = (tickers, weights) => setApply({ holdings: tickers.map((t, i) => ({ ticker: t, weight: Math.round(10000 * weights[i]) / 100 })) });
  const lastReq = useRef(null);
  const inFlight = useRef(false);
  const post = async (req) => {
    const resp = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(req) });
    return readJson(resp, "analysis failed");
  };
  const run = async (req) => {
    const full = { ...req, live: live && req.source === "yahoo" };
    lastReq.current = full;
    setBusy(true); setError(null); inFlight.current = true;
    try { setResult(await post(full)); } catch (e) { setError(e.message); } finally { setBusy(false); inFlight.current = false; }
  };
  // Live mode: re-run the last analysis every minute in the background; the server only adds intraday prices
  // while the market is open, so outside trading hours this just keeps the last close
  useEffect(() => {
    if (!live) return undefined;
    const tick = async () => {
      const req = lastReq.current;
      if (!req || req.source !== "yahoo" || inFlight.current) return;
      inFlight.current = true; setLiveRunning(true);
      try { setResult(await post({ ...req, live: true })); setError(null); }
      catch (e) { setError("Live update failed: " + e.message); }
      finally { inFlight.current = false; setLiveRunning(false); }
    };
    tick();
    const id = setInterval(tick, LIVE_EVERY_MS);
    return () => clearInterval(id);
  }, [live]);
  const demo = status && status.demo;
  // Phase 26: who is signed in; null until known, and accounts may be off on this server
  const [me, setMe] = useState(null);
  const [acctOn, setAcctOn] = useState(false);
  const [auth, setAuth] = useState(false);
  const [acctDrawer, setAcctDrawer] = useState(false);
  const [loadPort, setLoadPort] = useState(null);
  const [shownJob, setShownJob] = useState(null);
  useEffect(() => {
    fetch("/api/me").then((r) => (r.ok ? r.json() : null)).then((b) => { if (b) { setAcctOn(true); setMe(b.user); } }).catch(() => {});
  }, []);
  const showJob = (j) => {
    setShownJob({ ...j, at: Date.now() });
    if (j.kind === "backtest") setTab("risk");
  };
  const acct = useMemo(() => ({ me, enabled: acctOn, status: status && status.accounts, demo: !!demo }), [me, acctOn, status, demo]);
  return html`<${Gloss.Provider} value=${gloss}><${Account.Provider} value=${acct}><div>
    <header>
      <h1>qre · Portfolio risk</h1><span class="sub">How much a portfolio could lose, and why</span>
      <div class="hright">
        <div class="modes" role="group" aria-label="Level of detail">
          ${[["simple", "Simple"], ["expert", "Expert"]].map(([k, n]) => html`<button key=${k} type="button" aria-pressed=${mode === k} class=${mode === k ? "on" : ""} onClick=${() => setMode(k)}>${n}</button>`)}
        </div>
        <button type="button" class="secondary small" onClick=${() => setDrawer(true)}>Glossary</button>
        ${!acctOn ? null : me ? html`<button type="button" class="secondary small" aria-haspopup="dialog" onClick=${() => setAcctDrawer(true)}>${me.username} ▾</button>`
          : html`<button type="button" class="secondary small" onClick=${() => setAuth(true)}>Sign in</button>`}
        ${simple ? null : html`<span class="pill">${status ? status.engine : "connecting…"}</span>`}
      </div>
    </header>
    ${demo ? html`<div class="demobar"><b>Public demo.</b> ${simple ? html`Prices are daily closes, updated each evening (latest ${demo.data_to}). Not investment advice. <a href="https://github.com/shivamsingh-12/risk-engine" target="_blank" rel="noopener">Source on GitHub</a>.`
      : html`Daily closes, updated each trading evening; latest close ${demo.data_to}. Prices do not move during the day. For any ticker, all eight models and live quotes, run it yourself: <a href="https://github.com/shivamsingh-12/risk-engine" target="_blank" rel="noopener">source on GitHub</a>. Not investment advice.`}</div>` : null}
    <div class="layout">
      <${PortfolioForm} status=${status} examples=${examples} onRun=${run} busy=${busy} live=${live} setLive=${setLive} apply=${apply}
        simple=${simple} narrow=${narrow} hasResult=${!!result} loadPort=${loadPort} onSignIn=${() => setAuth(true)} />
      <div class="main" aria-busy=${busy}>
        ${error ? html`<div class="error" role="alert"><b>Couldn't analyze this portfolio:</b> ${error}</div>` : null}
        ${busy && result ? html`<div class="updating" role="status"><span class="spinner"></span>Updating…</div>` : null}
        ${result ? html`<div class=${busy ? "stale" : ""}><${Results} key=${JSON.stringify({ ...result.input, live: undefined })} r=${result} liveRunning=${liveRunning} onApply=${onApply}
            status=${status} simple=${simple} tab=${tab} setTab=${setTab} shownJob=${shownJob} onResult=${setResult} onSignIn=${() => setAuth(true)} /></div>`
          : html`<div class="panel empty">${busy || (demo && !error) ? html`<span class="spinner"></span>${demo ? "Loading the first example…" : "Analyzing…"}`
            : html`Enter holdings and weights, then <b>Analyze risk</b>. The bundled six stocks work offline; any other ticker downloads from Yahoo Finance.`}</div>`}
      </div>
    </div>
    ${pop ? html`<${TermPopover} k=${pop.k} anchor=${pop.anchor} onClose=${() => setPop(null)} onAll=${() => { setPop(null); setDrawer(true); }} />` : null}
    ${drawer ? html`<${GlossaryDrawer} onClose=${() => setDrawer(false)} />` : null}
    ${auth ? html`<${AuthModal} onClose=${() => setAuth(false)} onDone=${(u) => { setMe(u); setAuth(false); }} />` : null}
    ${acctDrawer && me ? html`<${AccountDrawer} me=${me} onClose=${() => setAcctDrawer(false)} onLoad=${(p) => setLoadPort({ ...p, at: Date.now() })}
      onShowJob=${(j) => (j.kind === "analysis" && j.status === "done" ? api("GET", "/api/jobs/" + j.id).then((x) => setResult(x.result)).catch((e) => setError(e.message)) : showJob(j))}
      onSignedOut=${() => { setMe(null); setAcctDrawer(false); setShownJob(null); }} />` : null}
  </div><//><//>`;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);
