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
const MODEL_LABEL = { hmm: "Regimes (hidden Markov)", historical: "Historical", parametric: "Parametric (normal)", ewma: "EWMA", fhs: "Filtered historical",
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
  regime: ["Regime (market weather)", "A stretch of days with its own typical size of swings: calm, unsettled or stormy. Markets switch between them now and then; a regime model finds them from the daily ups and downs alone, and gives the chance of each one tomorrow."],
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
  tail_dependence: ["Falling together", "How often holdings have their worst days on the same day. If two holdings were unrelated, one's worst 1-in-20 day would also be the other's only 1 time in 20; holdings that crash together do it far more often, which is when spreading money around helps least."],
  factor: ["Factor", "A broad force that moves many investments at once: the stock market as a whole, interest rates, oil, tech stocks. Comparing a portfolio's daily moves with these shows how much of its risk comes from each force, and how much is specific to its own picks."],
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
  liquidity: ["Liquidity", "How easily something can be sold without moving its price. A holding that trades billions of dollars a day can absorb a small sale without noticing; a large sale of something thinly traded pushes the price down while you sell."],
  holding_period: ["Holding period", "How long you keep an investment before selling. Over a day almost anything can happen; over years the ups and downs tend to even out, but not always: some falls took years to recover."],
  safer_part: ["Safer part", "Money in short-term US government bonds (SHY, close to cash that earns interest) or medium-term ones (IEF). Both swing far less than stocks, but they earn less in the long run, and medium-term bonds can fall when interest rates jump, as in 2022."],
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

function PortfolioForm({ status, examples, onRun, busy, live, setLive, apply, simple, narrow, hasResult, loadPort, onSignIn, initial }) {
  const { me, enabled } = useContext(Account);
  const [saveName, setSaveName] = useState(null);        // null: closed; a string: the name being typed
  const [saveMsg, setSaveMsg] = useState(null);
  const [holdings, setHoldings] = useState(() => (initial ? initial.holdings.map((h) => ({ ...h })) : [{ ticker: "AAPL", weight: 1 }, { ticker: "JPM", weight: 1 }, { ticker: "XOM", weight: 1 }]));
  const [source, setSource] = useState(initial ? initial.source : "bundled");
  const [years, setYears] = useState(initial ? initial.years : 3);
  const [value, setValue] = useState(initial ? initial.value : 100000);
  const [conf, setConf] = useState(() => (initial ? Object.fromEntries(initial.confidence.map((c) => [c, true])) : { 0.99: true, 0.975: true }));
  const [models, setModels] = useState(initial ? initial.models : null);
  const [combination, setCombination] = useState("equal");
  const [editing, setEditing] = useState(false);          // phones: the form folds into one line once there are results
  const demo = status && status.demo;
  const options = (status && status.tickers) || [];
  // the demo opens on its first example, already analyzed
  useEffect(() => {
    if (!demo || !examples.length || initial) return;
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
      : html`Options on the holdings, on top of the shares. Positive contracts are long, negative short; one contract = 100 shares. Priced by Black-Scholes with no dividends and a zero rate. Blank <${T} k="implied_vol">implied volatility<//> is read from the market's implied-volatility surface for SPY, QQQ and AAPL, and is the holding's EWMA volatility otherwise (the VIX for SPY when the surface's date is not in the data).`}</p>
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
      ${res.tail ? html`<div class="subhead">What moves this book's bad days</div>
          <p class="caption">${simple ? `How the average of the worst 1-in-100 days (${money(res.tail.es)}) changes, and which positions it comes from.`
            : html`Sensitivities of the ${pct(res.confidence, 0)} <${T} k="es">ES<//> (${money(res.tail.es)}, ${res.tail.tail_days} tail days) under the ✓ method, by adjoint algorithmic differentiation: one backward pass for every input, exact for this estimator. Shares of the ES are Euler allocations (q · ∂ES/∂q) and add up to 100%.`}</p>
          <div class="tailgrid">
            <div class="scroll" tabIndex="0"><table class="tailtab">
              <thead><tr><th style=${{ textAlign: "left" }}>If this price rises 1%</th><th>Bad days change by</th></tr></thead>
              <tbody>${res.greeks.tickers.map((t, j) => html`<tr key=${t}><td style=${{ textAlign: "left" }}>${t}</td>
                <td class=${res.tail.es_per_1pct[j] > 0 ? "neg" : "pos"}>${res.tail.es_per_1pct[j] >= 0 ? "+" : "−"}${money(Math.abs(res.tail.es_per_1pct[j]))}</td></tr>`)}</tbody>
            </table></div>
            <div class="scroll" tabIndex="0"><table class="tailtab">
              <thead><tr><th style=${{ textAlign: "left" }}>Position</th><th>Share of the bad days</th><th>If its implied vol rises 1 point</th></tr></thead>
              <tbody>${res.positions.map((p) => html`<tr key=${p.label}><td style=${{ textAlign: "left" }}>${p.label}</td>
                <td>${pct(p.es_share, 0)}</td>
                <td>${p.es_per_vol_point == null ? "" : html`<span class=${p.es_per_vol_point > 0 ? "neg" : "pos"}>${p.es_per_vol_point >= 0 ? "+" : "−"}${money(Math.abs(p.es_per_vol_point))}</span>`}</td></tr>`)}</tbody>
            </table></div>
          </div>
          <p class="caption">A negative share is a hedge: that position makes the bad days smaller.</p>` : null}
      ${res.smiles && res.smiles.length ? html`<div class="subhead">The market's implied volatility, by strike</div>
        <p class="caption">${simple ? `Options further below today's price cost more, in volatility terms: the market pays up for protection against falls. Blank implied vols for ${res.smiles.map((x) => x.ticker).join(", ")} are read from these curves.`
          : html`From ${res.smiles.map((x) => x.ticker).join(", ")} option prices on ${res.smiles[0].asof}: an <${T} k="implied_vol">implied-volatility<//> surface fitted by SVI (Experiment 46), its smile kept and its level moved to today's (${res.smiles.map((x) => `${x.ticker} ×${num(x.level, 2)} by the ${x.level_by}`).join(", ")}). Blank implied vols for these underlyings come from it.`}</p>
        ${res.smiles.map((sm) => html`<div key=${sm.ticker}>
          ${res.smiles.length > 1 ? html`<p class="caption" style=${{ margin: "6px 0 0" }}><b>${sm.ticker}</b></p>` : null}
          <${LineChart} dates=${sm.moneyness.map((m) => Math.round(100 * m) + "%")} xLabel=${(d) => d} width=${1100} height=${200}
            series=${sm.days.map((d, k) => ({ name: `${d} days`, color: css(["--s1", "--s2", "--s3"][k]), values: sm.vols[k].map((v) => 100 * v) }))}
            yFormat=${(t) => t.toFixed(0) + "%"} />
        </div>`)}` : null}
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

// ------------------------------------------------------------------ Phase 29: settings, remembered
// One place for what a visitor chooses once and keeps: how much detail, their usual amount and caution, light or
// dark, motion. Stored in this browser only (localStorage), never sent anywhere.
const DETAIL = {
  gist: { label: "Just the gist", line: "The few things that matter most, in plain words." },
  more: { label: "Show me more", line: "The whole story, with how each number was worked out." },
  all: { label: "Everything", line: "Adds the models, tests and figures behind each number, and the expert view." },
};
const DEFAULT_SETTINGS = { detail: "more", value: 100000, caution: "cautious", theme: "system", motion: "system" };
function loadSettings() {
  let s = {};
  try { s = JSON.parse(store.get("qre-settings") || "{}") || {}; } catch (e) { s = {}; }
  if (!s.detail && store.get("qre-mode") === "expert") s.detail = "all";      // Phase 24's switch, carried over
  const out = { ...DEFAULT_SETTINGS, ...s };
  if (!DETAIL[out.detail]) out.detail = "more";
  if (!CAUTION[out.caution]) out.caution = "cautious";
  if (!(Number(out.value) > 0)) out.value = 100000;
  return out;
}
function applyLook(s) {
  const root = document.documentElement;
  if (s.theme === "light" || s.theme === "dark") root.dataset.theme = s.theme; else delete root.dataset.theme;
  if (s.motion === "reduce" || s.motion === "full") root.dataset.motion = s.motion; else delete root.dataset.motion;
}
function loadLast() {
  try { const l = JSON.parse(store.get("qre-last") || "null"); return l && l.pick && Array.isArray(l.pick.holdings) ? l : null; } catch (e) { return null; }
}

function Segmented({ label, value, options, onChange, id }) {
  return html`<div class="seg" role="radiogroup" aria-label=${label} id=${id}>
    ${options.map(([k, n]) => html`<button key=${k} type="button" role="radio" aria-checked=${value === k} class=${value === k ? "on" : ""} onClick=${() => onChange(k)}>${n}</button>`)}
  </div>`;
}

function SettingsDrawer({ settings, setSettings, onClose, onForget }) {
  const ref = useRef(null);
  useEffect(() => {
    if (ref.current) ref.current.focus();
    const key = (e) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, []);
  const set = (k, v) => setSettings({ ...settings, [k]: v });
  return html`<div class="scrim" onMouseDown=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
    <aside ref=${ref} class="drawer settings" role="dialog" aria-modal="true" aria-label="Settings" tabIndex="-1">
      <div class="drawer-head"><h3>Settings</h3><button type="button" class="icon" aria-label="Close settings" onClick=${onClose}>✕</button></div>
      <div class="subhead">How much detail</div>
      <div class="choices">${Object.entries(DETAIL).map(([k, d]) => html`<button type="button" role="radio" aria-checked=${settings.detail === k} key=${k}
        class=${"choice" + (settings.detail === k ? " on" : "")} onClick=${() => set("detail", k)}><b>${d.label}</b><span>${d.line}</span></button>`)}</div>
      <div class="subhead" style=${{ marginTop: "16px" }}>Usual amount</div>
      <div class="valuerow"><span class="dollar">$</span><input aria-label="usual amount" type="number" min="1" step="any" value=${settings.value}
        onInput=${(e) => set("value", e.target.value)} /></div>
      <div class="subhead" style=${{ marginTop: "16px" }}>How cautious</div>
      <${Segmented} label="How cautious" value=${settings.caution} options=${Object.entries(CAUTION).map(([k, c]) => [k, c.label])} onChange=${(v) => set("caution", v)} />
      <div class="subhead" style=${{ marginTop: "16px" }}>Appearance</div>
      <${Segmented} label="Appearance" value=${settings.theme} options=${[["system", "Like my device"], ["light", "Light"], ["dark", "Dark"]]} onChange=${(v) => set("theme", v)} />
      <div class="subhead" style=${{ marginTop: "16px" }}>Motion</div>
      <${Segmented} label="Motion" value=${settings.motion} options=${[["system", "Like my device"], ["full", "Animate"], ["reduce", "Keep still"]]} onChange=${(v) => set("motion", v)} />
      <p class="caption" style=${{ marginTop: "18px" }}>Kept in this browser only. Nothing here is sent to the server.</p>
      <button type="button" class="link" onClick=${onForget}>Forget my settings and last portfolio</button>
    </aside></div>`;
}

// The landing preview: a real preset's results (the demo's first example, already computed), one idea at a time
function samplePreview(name, r, stress) {
  const v = r.input.value;
  const head = r.risk.next_day.find((x) => x.model === "combined" && Math.abs(x.confidence - 0.99) < 1e-9);
  const scen = stress && stress.scenarios ? stress.scenarios.filter((x) => x.available && x.total_return != null) : [];
  const worst = scen.length ? scen.reduce((a, b) => (b.total_return < a.total_return ? b : a)) : null;
  const a = r.analytics.assets;
  const top = a.length > 1 ? a.reduce((x, y) => (y.risk_contribution - y.weight > x.risk_contribution - x.weight ? y : x)) : null;
  const out = [];
  if (head) out.push({ t: "Your bad day", n: head.var * v, p: "lost on no more than 1 trading day in 100" });
  if (worst) out.push({ t: `If the ${worst.name} happened again`, n: -worst.total_return * v, p: "held through it, on today's holdings" });
  if (top) out.push({ t: "Where the risk comes from", bars: [top.risk_contribution, top.weight],
    p: `${top.ticker} is ${pct(top.weight, 0)} of the money but ${pct(top.risk_contribution, 0)} of the swings` });
  return { name, value: v, cards: out };
}
function Preview({ sample }) {
  const [i, setI] = useState(0);
  const cards = sample ? sample.cards : [];
  useEffect(() => {
    if (reduceMotion() || cards.length < 2) return undefined;
    const t = setInterval(() => setI((k) => (k + 1) % cards.length), 3400);
    return () => clearInterval(t);
  }, [cards.length]);
  const c = cards[i % Math.max(1, cards.length)];
  const n = useCountUp(c && c.n != null ? c.n : null, 800);
  if (!c) return html`<div class="preview" aria-hidden="true"><div class="pcard skeleton"></div></div>`;
  return html`<div class="preview" aria-hidden="true">
    <div class="pcard" key=${i}>
      <span class="eyebrow">Example · ${sample.name} · ${money(sample.value)}</span>
      <b class="pt">${c.t}</b>
      ${c.n != null ? html`<span class="pn neg">${money(n)}</span>`
        : html`<span class="pbars"><i style=${{ width: `${100 * c.bars[0]}%` }}></i><i class="w" style=${{ width: `${100 * c.bars[1]}%` }}></i></span>`}
      <span class="pp">${c.p}</span>
    </div>
    <div class="pdots">${cards.map((_, k) => html`<i key=${k} class=${k === i % cards.length ? "on" : ""}></i>`)}</div>
  </div>`;
}

// ------------------------------------------------------------------ Phase 30: bring holdings in from a broker
// A broker's export file, a table copied from its website, or a screenshot. All of it is read here in the browser
// (imports.js; screenshots by Tesseract.js); only the ticker symbols are sent, to look up their latest prices.
const BROKER_HELP = [
  ["Fidelity", "Positions page, then the download icon (CSV)."],
  ["Charles Schwab", "Positions, then Export (CSV)."],
  ["Vanguard", "Balances & holdings, then download (CSV)."],
  ["E*TRADE", "Portfolios, then Download (CSV)."],
  ["Robinhood", "Account → Reports and statements → Account activity report, starting from when you opened the account (CSV). There is no holdings download, so holdings are added up from your buys and sells."],
  ["Any other", "A CSV or spreadsheet saved as CSV with a symbol column and a shares or value column, or a screenshot of your holdings."],
];

async function priceUp(positions, source, demoTickers) {
  //only the symbols leave the device, to fetch their latest closes
  const syms = positions.map((p) => p.symbol);
  let prices = {}, missing = [];
  if (syms.length) {
    try {
      const r = await fetch("/api/quotes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tickers: syms.slice(0, 100), source }) });
      const b = await readJson(r, "could not look up prices");
      prices = b.prices || {};
      missing = b.missing || [];
    } catch (e) { missing = syms; }
  }
  const known = demoTickers ? new Set(demoTickers) : null;
  return positions.map((p) => {
    const q = prices[p.symbol];
    const out = { ...p, latest: q ? q.price : null, asOf: q ? q.date : null };
    if (out.value == null && out.quantity != null && q) { out.value = out.quantity * q.price; out.priced = true; }
    if (known && !known.has(p.symbol)) out.problem = "not in this demo's prices";
    else if (!q && out.value == null) out.problem = "no price found";
    else if (!q) out.problem = missing.includes(p.symbol) ? "no prices to analyze" : null;
    out.use = !out.problem && out.value != null && out.value > 0;
    return out;
  });
}

let ocrWorker = null;
async function readScreenshot(file, onProgress) {
  if (!window.Tesseract) {
    await new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = "vendor/ocr/tesseract.min.js";
      s.onload = ok;
      s.onerror = () => fail(new Error("the screenshot reader is not installed on this server"));
      document.head.appendChild(s);
    });
  }
  if (!ocrWorker) {
    ocrWorker = await window.Tesseract.createWorker("eng", 1, {
      workerPath: "vendor/ocr/worker.min.js", corePath: "vendor/ocr/", langPath: "vendor/ocr/lang",
      workerBlobURL: false, gzip: true, logger: (m) => onProgress && m.status === "recognizing text" && onProgress(m.progress),
    });
  }
  const { data } = await ocrWorker.recognize(await prepareShot(file), {}, { blocks: true, text: true });
  return wordsToRows(data.blocks) || data.text;
}

//Experiment 35: Tesseract's own reading order broke on tall phone screenshots (symbols lost, lines merged). It reads
//best on a large, grey, dark-on-light image in "sparse text" mode; the rows are then rebuilt from the words' positions.
async function prepareShot(file) {
  if (!window.createImageBitmap || !window.OffscreenCanvas) return file;
  const bmp = await createImageBitmap(file);
  const k = Math.max(1, Math.min(3, 1600 / bmp.width));           // small screenshots are enlarged, up to 3x
  const c = new OffscreenCanvas(Math.round(bmp.width * k), Math.round(bmp.height * k)), g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(bmp, 0, 0, c.width, c.height);
  const d = g.getImageData(0, 0, c.width, c.height), px = d.data;
  let sum = 0;
  for (let i = 0; i < px.length; i += 4) { const y = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]; px[i] = px[i + 1] = px[i + 2] = y; sum += y; }
  if (sum / (px.length / 4) < 128) for (let i = 0; i < px.length; i += 4) px[i] = px[i + 1] = px[i + 2] = 255 - px[i];   // dark mode
  g.putImageData(d, 0, 0);
  //sparse text: find every word, wherever it is; a fixed resolution stops the reader logging its own estimate
  await ocrWorker.setParameters({ tessedit_pageseg_mode: "11", user_defined_dpi: "300" });
  return c.convertToBlob({ type: "image/png" });
}

//words -> lines by their vertical centres, left to right; a wide gap becomes a tab so a table reads as columns
function wordsToRows(blocks) {
  const words = [];
  for (const b of blocks || []) for (const p of b.paragraphs || []) for (const l of p.lines || []) for (const w of l.words || [])
    if (w.text.trim()) words.push({ t: w.text.trim(), x0: w.bbox.x0, x1: w.bbox.x1, y: (w.bbox.y0 + w.bbox.y1) / 2, h: w.bbox.y1 - w.bbox.y0 });
  if (!words.length) return "";
  const hs = words.map((w) => w.h).sort((a, b) => a - b), h = hs[hs.length >> 1];
  words.sort((a, b) => a.y - b.y);
  const rows = [];
  for (const w of words) {
    const r = rows[rows.length - 1];
    if (r && Math.abs(w.y - r.y) < 0.5 * h) { r.w.push(w); r.y = (r.y * (r.w.length - 1) + w.y) / r.w.length; } else rows.push({ y: w.y, w: [w] });
  }
  return rows.map((r) => r.w.sort((a, b) => a.x0 - b.x0).map((w, i, a) => (i ? (w.x0 - a[i - 1].x1 > 2.2 * h ? "\t" : " ") : "") + w.t).join("")).join("\n");
}

function ImportBox({ status, limit, onUse }) {
  const demo = status && status.demo;
  const source = demo ? "stored" : "yahoo";
  const demoTickers = demo && status.tickers ? status.tickers.map((t) => t.symbol) : null;
  const [mode, setMode] = useState(null);          // "paste" opens the text box
  const [paste, setPaste] = useState("");
  const [busy, setBusy] = useState(null);
  const [err, setErr] = useState(null);
  const [res, setRes] = useState(null);           // { broker, rows, skipped, notes, from }
  const [help, setHelp] = useState(false);
  const [drag, setDrag] = useState(false);
  const fileRef = useRef(null), shotRef = useRef(null);

  const finish = async (parsed, from) => {
    if (!parsed.positions.length) { setErr(parsed.notes[0] || "No holdings found there."); setRes(null); return; }
    setBusy("Looking up the latest prices…");
    const rows = await priceUp(parsed.positions, source, demoTickers);
    setRes({ broker: parsed.broker, rows, skipped: parsed.skipped, notes: parsed.notes, from });
    setBusy(null);
  };
  const readFile = async (file) => {
    setErr(null); setRes(null);
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) { setErr("That file is over 5 MB; a holdings export is usually far smaller."); return; }
    try {
      if (/^image\//.test(file.type)) {
        setBusy("Reading the screenshot… 0%");
        const text = await readScreenshot(file, (p) => setBusy(`Reading the screenshot… ${Math.round(100 * p)}%`));
        await finish(QreImport.parseText(text, null, { ocr: true }), "screenshot");   // no filter by known tickers: it would hide real holdings
      } else if (/\.(xlsx?|pdf|ofx|qfx)$/i.test(file.name)) {
        setErr("Save it as CSV first (in Excel: File → Save As → CSV). PDF statements are not read yet.");
      } else {
        setBusy("Reading the file…");
        await finish(QreImport.parseFile(await file.text(), file.name), file.name);
      }
    } catch (e) { setErr(e.message || String(e)); setBusy(null); }
  };
  const readPaste = async () => { setErr(null); setRes(null); setBusy("Reading…"); try { await finish(QreImport.parseText(paste, null), "pasted text"); } catch (e) { setErr(e.message); setBusy(null); } };

  const usable = res ? res.rows.filter((r) => r.use) : [];
  const total = usable.reduce((a, r) => a + r.value, 0);
  const sorted = [...usable].sort((a, b) => b.value - a.value);
  const kept = sorted.slice(0, limit);
  const keptShare = total > 0 ? kept.reduce((a, r) => a + r.value, 0) / total : 1;
  const toggle = (i) => setRes({ ...res, rows: res.rows.map((r, j) => (j === i ? { ...r, use: !r.use } : r)) });

  return html`<div class="importbox">
    <div class="importhead"><b>Bring them in from your broker</b><span class="caption">Read on your device. Nothing is uploaded; only ticker symbols are sent, to look up prices.</span></div>
    <div class=${"drop" + (drag ? " over" : "")} onDragOver=${(e) => { e.preventDefault(); setDrag(true); }} onDragLeave=${() => setDrag(false)}
      onDrop=${(e) => { e.preventDefault(); setDrag(false); readFile(e.dataTransfer.files[0]); }}>
      <button type="button" class="secondary" onClick=${() => fileRef.current.click()}>Choose an export file</button>
      ${status && status.ocr ? html`<button type="button" class="secondary" onClick=${() => shotRef.current.click()}>Choose a screenshot</button>` : null}
      <button type="button" class="secondary" aria-expanded=${mode === "paste"} onClick=${() => setMode(mode === "paste" ? null : "paste")}>Paste a table</button>
      <span class="caption">or drop a file here</span>
      <input ref=${fileRef} type="file" accept=".csv,.txt,.tsv,text/csv,text/plain" hidden onChange=${(e) => { readFile(e.target.files[0]); e.target.value = ""; }} />
      <input ref=${shotRef} type="file" accept="image/*" hidden onChange=${(e) => { readFile(e.target.files[0]); e.target.value = ""; }} />
    </div>
    ${mode === "paste" ? html`<div class="pastebox">
      <label for="imp-paste">Copy your holdings table from your broker's website and paste it here</label>
      <textarea id="imp-paste" rows="5" value=${paste} onInput=${(e) => setPaste(e.target.value)} placeholder="Symbol   Shares   Market value"></textarea>
      <button type="button" class="secondary small" disabled=${!paste.trim()} onClick=${readPaste}>Read it</button></div>` : null}
    <button type="button" class="link" aria-expanded=${help} onClick=${() => setHelp(!help)}>Where do I find this file?</button>
    ${help ? html`<dl class="brokerhelp">${BROKER_HELP.map(([b, t]) => html`<${React.Fragment} key=${b}><dt>${b}</dt><dd>${t}</dd><//>`)}</dl>` : null}
    ${busy ? html`<p class="caption" role="status"><span class="spinner"></span> ${busy}</p>` : null}
    ${err ? html`<div class="error" role="alert">${err}</div>` : null}
    ${res ? html`<div class="review" role="region" aria-label="Holdings found">
      <p class="caption"><b>${res.rows.length} holding${res.rows.length === 1 ? "" : "s"} found</b>${res.broker ? ` in a ${res.broker} file` : ` in ${res.from}`}. Untick any you don't want.</p>
      <div class="scroll" tabIndex="0"><table><thead><tr><th></th><th>Symbol</th><th>Shares</th><th>Value</th><th></th></tr></thead>
        <tbody>${res.rows.map((r, i) => html`<tr key=${r.symbol} class=${r.use ? "" : "off"}>
          <td><input type="checkbox" aria-label=${"use " + r.symbol} checked=${r.use} disabled=${!!r.problem || r.value == null} onChange=${() => toggle(i)} /></td>
          <td><b>${r.symbol}</b>${r.name ? html`<span class="caption"> ${r.name.slice(0, 32)}</span>` : null}</td>
          <td>${r.quantity == null ? "–" : r.quantity.toLocaleString(undefined, { maximumFractionDigits: 4 })}</td>
          <td>${r.value == null ? "–" : money(r.value)}</td>
          <td class="caption">${r.problem || (r.priced ? `shares × ${money(r.latest)}, close of ${r.asOf}` : "")}</td></tr>`)}</tbody></table></div>
      ${res.skipped.length ? html`<details class="setaside"><summary>${res.skipped.length} line${res.skipped.length === 1 ? "" : "s"} set aside</summary>
        <ul>${res.skipped.map((s, i) => html`<li key=${i}><b>${s.symbol}</b>: ${s.reason}</li>`)}</ul></details>` : null}
      ${res.notes.map((n, i) => html`<p class="caption" key=${i}>${n}</p>`)}
      ${usable.length > limit ? html`<p class="caption">The analysis takes up to ${limit} holdings: your ${limit} largest, ${pct(keptShare, 0)} of the money, will be used.</p>` : null}
      <button type="button" class="run" disabled=${!usable.length} onClick=${() => onUse(kept.map((r) => ({ ticker: r.symbol, weight: +r.value.toFixed(2) })), Math.round(kept.reduce((a, r) => a + r.value, 0)))}>
        Use ${Math.min(usable.length, limit)} holding${usable.length === 1 ? "" : "s"}, ${money(kept.reduce((a, r) => a + r.value, 0))} in all</button>
    </div>` : null}
  </div>`;
}

// ------------------------------------------------------------------ Phase 28: the guided flow
// Opening the site asks for a portfolio (a preset or your own), then two settings, then tells the results as a story,
// one idea per card, before the full dashboard. Each card has one number, one picture and a plain paragraph; its terms
// are explained on the card ("What does this mean?"), not in a glossary.
const PRESET_NOTES = {
  "Six large stocks": "One big company from each corner of the market.",
  "Bundled six stocks (offline)": "One big company from each corner of the market (offline).",
  "Big tech": "The six largest tech companies.",
  "60/40 stocks and bonds": "The classic balanced fund.",
  "Multi-asset": "Stocks worldwide, bonds, gold and property.",
  "Long stocks, short financials": "Stocks and bonds, with a bet against banks.",
  "Defensive consumer": "Everyday brands people buy in any economy.",
  "All-in on one stock": "Everything in Tesla.",
};
const CAUTION = {
  normal: { label: "Normal", line: "A bad day: about 1 trading day in 20.", c: 0.95, es: false },
  cautious: { label: "Cautious", line: "A very bad day: about 1 in 100.", c: 0.99, es: false },
  very: { label: "Very cautious", line: "The average of those very bad days.", c: 0.99, es: true },
};
const FLOW_CONFIDENCE = [0.99, 0.975, 0.95];    // the demo stores its examples for exactly these levels
//the visitor's own choice (Settings) wins over the device's
const reduceMotion = () => {
  const m = document.documentElement.dataset.motion;
  if (m === "reduce" || m === "full") return m === "reduce";
  return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
};

function useCountUp(target, ms = 900) {
  const [v, setV] = useState(reduceMotion() ? target : 0);
  useEffect(() => {
    if (target == null || !isFinite(target) || reduceMotion()) { setV(target); return undefined; }
    let raf, start = null;
    const step = (t) => {
      if (start == null) start = t;
      const f = Math.min(1, (t - start) / ms);
      setV(target * (1 - Math.pow(1 - f, 3)));
      if (f < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target]);
  return v;
}

// A card's own explanations, opened on demand: [term key, ...] from the glossary
function Explain({ terms }) {
  const [open, setOpen] = useState(false);
  return html`<div class="explain">
    <button type="button" class="link" aria-expanded=${open} onClick=${() => setOpen(!open)}>${open ? "Hide the explanation" : "What does this mean?"}</button>
    ${open ? html`<dl>${terms.map((k) => html`<${React.Fragment} key=${k}><dt>${GLOSSARY[k][0]}</dt><dd>${GLOSSARY[k][1]}</dd><//>`)}</dl>` : null}
  </div>`;
}

// Daily gains and losses as a histogram, in dollars, with the bad-day line and the days beyond it in red
function DayHistogram({ returns, value, cut, zoomTail = false }) {
  const W = 640, H = 220, L = 10, R = 10, T = 14, B = 30;
  const losses = returns.map((r) => -r * value);
  const sorted = [...losses].sort((a, b) => a - b);
  let lo = sorted[Math.floor(0.005 * sorted.length)], hi = sorted[sorted.length - 1];      //the best 0.5% of days are left off
  if (zoomTail) lo = cut * 0.6;
  const nb = 44, width = (hi - lo) / nb || 1;
  const counts = new Array(nb).fill(0);
  losses.forEach((x) => { if (x >= lo) counts[Math.min(nb - 1, Math.floor((x - lo) / width))]++; });
  const max = Math.max(...counts, 1);
  const x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const bw = (W - L - R) / nb;
  const zero = !zoomTail && lo < 0 && hi > 0 ? x(0) : null;
  return html`<svg class="hist" viewBox=${`0 0 ${W} ${H}`} role="img" aria-label="How often past days lost each amount">
    ${counts.map((n, i) => { const left = lo + i * width; const h = ((H - T - B) * n) / max;
      return html`<rect key=${i} class=${left + width / 2 > cut ? "tail" : "body"} x=${L + i * bw + 0.5} y=${H - B - h} width=${Math.max(0.5, bw - 1)} height=${h}
        style=${{ animationDelay: `${(i * 12)}ms` }} />`; })}
    ${zero != null ? html`<line class="zero" x1=${zero} x2=${zero} y1=${T} y2=${H - B} />` : null}
    <line class="cut" x1=${x(cut)} x2=${x(cut)} y1=${T - 6} y2=${H - B} />
    <text class="cutlabel" x=${x(cut) > W - 140 ? x(cut) - 6 : x(cut) + 6} text-anchor=${x(cut) > W - 140 ? "end" : "start"} y=${T + 6}>${money(cut)} line</text>
    <text class="axis" x=${L} y=${H - 8}>${zoomTail ? money(lo) + " lost" : "gains"}</text>
    <text class="axis" x=${W - R} y=${H - 8} text-anchor="end">${money(hi)} lost</text>
  </svg>`;
}

// A level from 0 to max with a needle, for "calm or rough right now"
function Gauge({ now, usual }) {
  const max = Math.max(now, usual) * 1.6;
  const p = (v) => `${Math.min(100, (100 * v) / max)}%`;
  return html`<div class="gauge" role="img" aria-label=${`Volatility now ${pct(now, 0)}, usually ${pct(usual, 0)}`}>
    <div class="track"><i class="usual" style=${{ left: p(usual) }}></i><i class="now" style=${{ left: p(now) }}></i></div>
    <div class="legend"><span><i class="dot now"></i>now ${pct(now, 0)} a year</span><span><i class="dot usual"></i>usual ${pct(usual, 0)} a year</span></div>
  </div>`;
}

function Bars({ rows, value, unit = "money" }) {
  const max = Math.max(...rows.map((r) => Math.abs(r.v)), 1e-12);
  return html`<div class="hbars">${rows.map((r, i) => html`<div class="hbar" key=${r.k}>
    <span class="name">${r.k}</span>
    <span class="track"><i class=${r.v < 0 ? "neg" : "pos"} style=${{ width: `${(100 * Math.abs(r.v)) / max}%`, animationDelay: `${i * 60}ms` }}></i></span>
    <span class="val">${unit === "money" ? (r.v < 0 ? "−" : "+") + money(Math.abs(r.v) * value) : pct(r.v, 0)}</span></div>`)}</div>`;
}

// ---- step 1: the portfolio
function Welcome({ examples, status, onPick, onTell, onExample, savedPortfolios, sample, last, onResume, plan, setPlan, onWatch }) {
  const [own, setOwn] = useState(false);
  const [rows, setRows] = useState([{ ticker: "", weight: "" }, { ticker: "", weight: "" }]);
  const options = (status && status.tickers) || [];
  const demo = status && status.demo;
  //filling the last row adds an empty one, so nobody has to press "Add"
  const set = (i, k, v) => setRows((rs) => {
    const next = rs.map((r, j) => (j === i ? { ...r, [k]: v } : r));
    return k === "ticker" && v && i === rs.length - 1 && rs.length < 20 ? [...next, { ticker: "", weight: "" }] : next;
  });
  const filled = rows.filter((r) => r.ticker.trim());
  const [imported, setImported] = useState(null);       //the total of the holdings just brought in
  const go = (e) => {
    e.preventDefault();
    if (!filled.length || !(Number(plan.value) > 0)) return;
    //the two questions are on this screen, so this goes straight to the story
    onTell({ name: "Your portfolio", source: demo ? "stored" : "yahoo",
      holdings: filled.map((r) => ({ ticker: r.ticker.trim().toUpperCase(), weight: r.weight === "" ? 1 : parseFloat(r.weight) || 0 })) });
  };
  //Enter in a ticker box takes the suggestion (TickerInput) and moves to the next box; it never submits the form
  const onKey = (e) => {
    if (e.key !== "Enter" || e.target.tagName !== "INPUT") return;
    e.preventDefault();
    const m = /^o(\d+)$/.exec(e.target.id || "");
    if (m) setTimeout(() => { const n = document.getElementById("o" + (Number(m[1]) + 1)); if (n) n.focus(); }, 0);
  };
  useEffect(() => { if (own) setTimeout(() => { const f = document.getElementById("o0"); if (f) f.focus({ preventScroll: true }); }, 50); }, [own]);
  const pickRef = useRef(null);
  const toPicks = (ownToo) => { if (ownToo) setOwn(true); setTimeout(() => pickRef.current && pickRef.current.scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "start" }), 0); };
  return html`<section class="flow" aria-labelledby="w-h">
    <div class="hero">
      <div class="herotext">
        <h2 id="w-h" class="pitch">See how much your investments could lose on a bad day, and why, in under a minute.</h2>
        <p class="lede">No sign-up and no jargon. Pick a sample portfolio or add your own, answer two questions, then swipe through what it means for you.</p>
        <div class="herobtns">
          <button type="button" class="run" disabled=${!examples.length} onClick=${onExample}>Show me an example</button>
          <button type="button" class="secondary" onClick=${() => toPicks(true)}>Use my own holdings</button>
        </div>
        <button type="button" class="link" onClick=${() => toPicks(false)}>or choose from ${examples.length || "the"} sample portfolios ↓</button>
      </div>
      <${Preview} sample=${sample} />
    </div>
    <${Watches} onOpen=${onWatch} />
    ${last ? html`<div class="resume" role="region" aria-label="Pick up where you left off">
      <span><b>Welcome back.</b> Pick up where you left off: ${last.pick.name}, ${money(last.plan.value)}.</span>
      <button type="button" class="run" onClick=${onResume}>See my story again →</button></div>` : null}
    <ol class="how3">
      <li><b>1</b><span><strong>Pick a portfolio</strong> a sample, your own holdings, or one you saved</span></li>
      <li><b>2</b><span><strong>Answer two questions</strong> how much is invested and how cautious to be</span></li>
      <li><b>3</b><span><strong>Swipe through the story</strong> one idea per card, then explore everything</span></li>
    </ol>
    <ul class="benefits">
      <li><strong>In plain words.</strong> Every number comes with what it means for you, and how we worked it out.</li>
      <li><strong>Checked against the past.</strong> We test each estimate on days it didn't see, and tell you how it did.</li>
      <li><strong>Your own amounts.</strong> Results are scaled to what you hold; nothing is stored unless you sign in.</li>
    </ul>
    <div ref=${pickRef} class="pickhead"><p class="eyebrow">Step 1 of 3</p><h2>${own ? "Enter what you hold" : "Pick a portfolio"}</h2></div>
    ${!own ? html`
      <div class="presets">${examples.map((e, i) => html`<button type="button" key=${e.name} class="preset" style=${{ animationDelay: `${i * 50}ms` }} onClick=${() => onPick(e)}>
        <b>${e.name}</b><span>${PRESET_NOTES[e.name] || ""}</span>
        <span class="chips">${e.holdings.slice(0, 7).map((h) => html`<i key=${h.ticker}>${h.ticker}</i>`)}</span></button>`)}</div>
      ${savedPortfolios && savedPortfolios.length ? html`<p class="eyebrow" style=${{ marginTop: "18px" }}>Your saved portfolios</p>
        <div class="presets">${savedPortfolios.map((p) => html`<button type="button" key=${p.id} class="preset" onClick=${() => onPick({ name: p.name, source: demo ? "stored" : p.source, holdings: p.holdings, value: p.value })}>
          <b>${p.name}</b><span class="chips">${p.holdings.slice(0, 7).map((h) => html`<i key=${h.ticker}>${h.ticker}</i>`)}</span></button>`)}</div>` : null}
      <button type="button" class="secondary big" onClick=${() => setOwn(true)}>Enter my own holdings →</button>`
    : html`<${ImportBox} status=${status} limit=${demo ? demo.max_holdings : 25}
        onUse=${(hs, total) => { setRows([...hs.map((h) => ({ ticker: h.ticker, weight: String(h.weight) })), { ticker: "", weight: "" }]); if (total > 0) setPlan({ ...plan, value: total }); setImported(total); }} />
      <p class="or"><span>or type them in</span></p>
      <form class="own" onSubmit=${go} onKeyDown=${onKey}>
      <div class="ownrows">
        <span class="hdr">Ticker or company</span><span class="hdr">How much (any units: $, shares of 100…)</span><span></span>
        ${rows.map((r, i) => html`<${React.Fragment} key=${i}>
          <${TickerInput} id=${"o" + i} value=${r.ticker} options=${options} onChange=${(v) => set(i, "ticker", v)} label=${`holding ${i + 1}`} />
          <input type="number" step="any" placeholder="equal" value=${r.weight} onInput=${(e) => set(i, "weight", e.target.value)} aria-label=${`holding ${i + 1} amount`} />
          <button type="button" class="icon" aria-label=${`remove holding ${i + 1}`} onClick=${() => setRows(rows.filter((_, j) => j !== i))}>✕</button><//>`)}
      </div>
      <button type="button" class="link" onClick=${() => setRows([...rows, { ticker: "", weight: "" }])}>+ Add a holding</button>
      <p class="caption">${demo ? `This demo has daily prices for about ${options.length} large US stocks and funds; type a name to find one.` : "Any ticker Yahoo Finance knows. Leave amounts empty to split equally; a negative amount is a short position."}</p>
      ${imported ? html`<p class="caption imported">The amounts come from your broker, and "How much is invested" is set to their total, ${money(imported)}.</p>` : null}
      <${TwoQuestions} plan=${plan} setPlan=${setPlan} compact=${true} />
      <div class="flownav"><button type="button" class="secondary" onClick=${() => setOwn(false)}>← Samples</button>
        <button class="run" disabled=${!filled.length || !(Number(plan.value) > 0)}>Show me →</button></div>
    </form>`}
  </section>`;
}

// ---- step 2: two questions
//How much is invested, and how cautious to be: the guided flow's two questions (also on the own-holdings screen
//and inside the story, to change them without starting again)
function TwoQuestions({ plan, setPlan, compact = false, idp = "s" }) {
  const chips = [10000, 100000, 1000000];
  return html`<div class=${compact ? "twoq compact" : "twoq"}>
    <label class="q" for=${idp + "-value"}>How much is invested?</label>
    <div class="valuerow">
      <span class="dollar">$</span><input id=${idp + "-value"} type="number" min="1" step="any" value=${plan.value} onInput=${(e) => setPlan({ ...plan, value: e.target.value })} />
      ${chips.map((c) => html`<button type="button" key=${c} class=${"chip" + (Number(plan.value) === c ? " on" : "")} onClick=${() => setPlan({ ...plan, value: c })}>${money(c)}</button>`)}
    </div>
    <p class="q">How cautious should we be?</p>
    ${compact ? html`<${Segmented} label="How cautious" value=${plan.caution} options=${Object.entries(CAUTION).map(([k, c]) => [k, c.label])} onChange=${(v) => setPlan({ ...plan, caution: v })} />
      <p class="caption" style=${{ marginTop: "6px" }}>${CAUTION[plan.caution].line}</p>`
    : html`<div class="choices" role="radiogroup" aria-label="How cautious">
      ${Object.entries(CAUTION).map(([k, c]) => html`<button type="button" role="radio" aria-checked=${plan.caution === k} key=${k}
        class=${"choice" + (plan.caution === k ? " on" : "")} onClick=${() => setPlan({ ...plan, caution: k })}><b>${c.label}</b><span>${c.line}</span></button>`)}
    </div>`}
  </div>`;
}

function Settings({ pick, plan, setPlan, status, onBack, onGo }) {
  const demo = status && status.demo;
  return html`<section class="flow" aria-labelledby="s-h">
    <p class="eyebrow">Step 2 of 3 · ${pick.name}</p>
    <h2 id="s-h">Two quick questions</h2>
    <${TwoQuestions} plan=${plan} setPlan=${setPlan} />
    <details class="more"><summary>More options</summary>
      <div class="row2">
        <div><label for="s-years">Years of price history</label><input id="s-years" type="number" min="2" max=${demo ? demo.max_years : 15} value=${plan.years} onInput=${(e) => setPlan({ ...plan, years: e.target.value })} /></div>
        ${demo ? html`<div><label>Prices</label><div class="static">Daily closes to ${demo.data_to}</div></div>`
          : html`<div><label for="s-source">Data source</label><select id="s-source" value=${pick.source} disabled=${true}><option>${pick.source === "bundled" ? "Bundled (offline)" : "Yahoo Finance"}</option></select></div>`}
      </div>
      ${demo ? null : html`<label for="s-models">Models</label><select id="s-models" value=${plan.models || (status ? status.default_models : "fast")} onChange=${(e) => setPlan({ ...plan, models: e.target.value })}>
        <option value="all">All 8 (slower)</option><option value="fast">The 4 fast ones</option></select>`}
    </details>
    <div class="flownav"><button type="button" class="secondary" onClick=${onBack}>← Portfolio</button>
      <button type="button" class="run" disabled=${!(Number(plan.value) > 0)} onClick=${onGo}>Show me →</button></div>
  </section>`;
}

// ------------------------------------------------------------------ Phase 31: drag to see
// The same C++ kernel the server uses, compiled to WebAssembly (engine.js, engine/qre.wasm), recomputes the bad day
// on the visitor's device while they drag: the daily returns come once from /api/scenarios, then nothing more is
// sent. Long-only portfolios only; each slider is that holding's share of the money and the others make room.
let enginePromise = null;
const loadEngine = () => (enginePromise = enginePromise || window.QreEngine.load());
const fmtMs = (ms) => (ms < 1 ? `${Math.round(ms * 1000)} µs` : `${ms.toFixed(1)} ms`);

function rebalance(shares, i, x) {
  const n = shares.length, rest = shares.reduce((a, v, j) => (j === i ? a : a + v), 0);
  return shares.map((v, j) => (j === i ? x : rest > 1e-9 ? v * (1 - x) / rest : (1 - x) / (n - 1)));
}

function WhatIf({ r, caution, detail, onTry }) {
  const cfg = CAUTION[caution];
  const value = r.input.value;
  const tickers = r.input.tickers;
  const start = r.input.weights;
  const longOnly = start.every((w) => w >= 0);
  const [shares, setShares] = useState(start);
  const [bound, setBound] = useState(null);         // { s: engine binding, kind, rows }
  const [err, setErr] = useState(null);
  const [out, setOut] = useState(null);
  useEffect(() => {
    if (!longOnly || tickers.length < 2) return undefined;
    let gone = false;
    (async () => {
      try {
        const [eng, d] = await Promise.all([loadEngine(), api("POST", "/api/scenarios",
          { holdings: tickers.map((t, i) => ({ ticker: t, weight: start[i] })), years: r.input.years, source: r.input.source })]);
        if (gone) return;
        const R = window.QreEngine.decodeReturns(d.returns, d.rows, d.cols);
        setBound({ s: eng.bind(R, d.rows, d.cols), rows: d.rows, dates: d.dates });
      } catch (e) { if (!gone) setErr(e.message || String(e)); }
    })();
    return () => { gone = true; };
  }, [tickers.join(), r.input.years, r.input.source]);
  useEffect(() => {
    if (!bound) return;
    const t0 = performance.now();
    const x = bound.s.risk(Float64Array.from(shares), cfg.c, 1);
    setOut({ ...x, ms: performance.now() - t0 });
  }, [bound, shares.join(), caution]);
  const base = useMemo(() => (bound ? bound.s.risk(Float64Array.from(start), cfg.c, 1) : null), [bound, caution]);
  if (!longOnly) return html`<p class="caption">The sliders work for portfolios without short positions.</p>`;
  if (err) return html`<p class="caption">The sliders could not start: ${err}</p>`;
  if (!bound || !out) return html`<p class="caption" role="status"><span class="spinner"></span> Getting the past days ready…</p>`;
  const head = (x) => (cfg.es ? x.es : x.var) * value;
  const now = head(out), was = head(base);
  const moved = shares.some((v, i) => Math.abs(v - start[i]) > 0.0005);
  const esShare = (i) => (out.es > 0 ? out.contrib[i] / out.es : 0);
  const max = Math.max(...shares, ...tickers.map((_, i) => esShare(i)), 0.01);
  return html`<div class="whatif">
    <div class="wi-number" aria-live="polite">
      <span class=${"wi-big " + (now > was * 1.005 ? "neg" : now < was * 0.995 ? "pos" : "")}>${money(now)}</span>
      <span class="caption">${moved ? html`${now >= was ? "▲" : "▼"} ${money(Math.abs(now - was))} from ${money(was)} with today's mix` : "today's mix: drag a slider"}</span>
    </div>
    <div class="wi-rows">${tickers.map((t, i) => html`<div class="wi-row" key=${t}>
      <label for=${"wi-" + i}><b>${t}</b></label>
      <input id=${"wi-" + i} type="range" min="0" max="100" step="1" value=${Math.round(shares[i] * 100)}
        aria-valuetext=${`${pct(shares[i], 0)} of the money, ${pct(esShare(i), 0)} of the bad days`}
        onInput=${(e) => setShares(rebalance(shares, i, Number(e.target.value) / 100))} />
      <span class="wi-pct">${pct(shares[i], 0)}</span>
      <div class="wi-bar" aria-hidden="true">
        <i style=${{ width: (100 * shares[i] / max) + "%" }}></i>
        <i class="bad" style=${{ width: (100 * Math.max(0, esShare(i)) / max) + "%" }}></i></div>
      <span class="wi-pct caption">${pct(Math.abs(esShare(i)) < 0.005 ? 0 : esShare(i), 0)}</span>
    </div>`)}</div>
    <p class="caption wi-legend"><span class="wi-key"></span> share of the money · <span class="wi-key bad"></span> share of the losses on the bad days</p>
    <div class="flownav wi-actions">
      <button type="button" class="secondary small" disabled=${!moved} onClick=${() => setShares(start)}>Back to today's mix</button>
      ${onTry ? html`<button type="button" class="run small" disabled=${!moved} onClick=${() => onTry({ tickers, weights: shares })}>Retell the story with this mix</button>` : null}
    </div>
    ${detail === "all" ? html`<p class="tech">Recomputed in ${fmtMs(out.ms)} on this device (${bound.s.kind === "webassembly" ? "C++ compiled to WebAssembly" : "JavaScript fallback"}), historical simulation over ${bound.rows.toLocaleString()} days; ${level(cfg.c)}% ${cfg.es ? "ES" : "VaR"} ${pct(cfg.es ? out.es : out.var, 2)}, ES split by Euler allocation.</p>` : null}
  </div>`;
}

// ------------------------------------------------------------------ Phase 32: portfolio weather
// The engine's regime report (a hidden Markov model of the portfolio's daily returns, C++ and Python agree) as a
// forecast: today's regime, the next five days, how long each regime lasts and what a bad day looks like in each.
const WEATHER = { Calm: { label: "Calm", icon: "sun" }, Unsettled: { label: "Unsettled", icon: "cloud" },
  Stormy: { label: "Stormy", icon: "storm" }, Normal: { label: "Normal", icon: "cloud" } };
function WeatherIcon({ kind, size = 64, still = false }) {
  const anim = still || reduceMotion() ? "" : " moving";
  return html`<svg class=${"wx wx-" + kind + anim} width=${size} height=${size} viewBox="0 0 64 64" aria-hidden="true">
    ${kind === "sun" ? html`<g class="rays">${[0, 45, 90, 135, 180, 225, 270, 315].map((a) => html`<line key=${a} x1="32" y1="6" x2="32" y2="13" transform=${`rotate(${a} 32 32)`} />`)}</g><circle cx="32" cy="32" r="12" class="disc" />` : null}
    ${kind !== "sun" ? html`<path class="cloudshape" d="M18 44 h28 a9 9 0 0 0 0-18 a13 13 0 0 0-25-3 a9 9 0 0 0-3 21z" />` : null}
    ${kind === "storm" ? html`<g class="rain">${[22, 32, 42].map((x, i) => html`<line key=${x} x1=${x} y1="48" x2=${x - 3} y2="56" style=${{ animationDelay: i * 0.25 + "s" }} />`)}</g><path class="bolt" d="M33 44 l-5 9 h5 l-3 8 l9-11 h-5 l3-6z" />` : null}
  </svg>`;
}
const wxOf = (st) => (WEATHER[st.name] || WEATHER.Normal).icon;

// tomorrow's bad day when tomorrow is a mixture of the regimes (the same bisection as the engine's model)
function mixtureVar(states, w, c) {
  const sf = (a) => 0.5 * erfc(a / Math.SQRT2);
  const exceed = (v) => states.reduce((s, st, k) => s + w[k] * sf((v + st.mean) / st.vol), 0);
  let lo = Math.min(...states.map((s) => -s.mean - 40 * s.vol)), hi = Math.max(...states.map((s) => -s.mean + 40 * s.vol));
  for (let i = 0; i < 200; i++) { const mid = 0.5 * (lo + hi); if (exceed(mid) > 1 - c) lo = mid; else hi = mid; }
  return 0.5 * (lo + hi);
}
function erfc(x) {                                  // Numerical Recipes erfcc, |error| < 1.2e-7: enough for a picture
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

function RegimeStrip({ reg }) {
  const n = reg.path.dates.length;
  const most = reg.path.probs.map((p) => p.indexOf(Math.max(...p)));
  const runs = [];
  for (let i = 0; i < n; i++) { if (!runs.length || runs[runs.length - 1].k !== most[i]) runs.push({ k: most[i], from: i, to: i }); else runs[runs.length - 1].to = i; }
  const years = [];
  for (let i = 1; i < n; i++) if (reg.path.dates[i].slice(0, 4) !== reg.path.dates[i - 1].slice(0, 4)) years.push({ i, y: reg.path.dates[i].slice(0, 4) });
  const color = (k) => ["--wx-calm", "--wx-mid", "--wx-storm"][reg.k === 2 && k === 1 ? 2 : k];
  return html`<div class="wxstrip" role="img" aria-label=${`Past regimes from ${reg.path.dates[0]} to ${reg.path.dates[n - 1]}: ` +
      reg.states.map((st, k) => `${st.name} ${pct(most.filter((x) => x === k).length / n, 0)} of days`).join(", ")}>
    <svg viewBox=${`0 0 ${n} 30`} preserveAspectRatio="none" width="100%" height="30">
      ${runs.map((u, i) => html`<rect key=${i} x=${u.from} y="0" width=${u.to - u.from + 1} height="30" fill=${css(color(u.k))} />`)}
    </svg>
    <div class="wxyears">${years.map((y) => html`<span key=${y.y} style=${{ left: (100 * y.i / n) + "%" }}>${y.y}</span>`)}</div>
    <div class="wxlegend caption">${reg.states.map((st, k) => html`<span key=${k}><i style=${{ background: css(color(k)) }}></i>${st.name}</span>`)}</div>
  </div>`;
}

function WeatherForecast({ reg }) {
  return html`<ol class="wxdays" aria-label="The next five trading days">${[0, 1, 2, 3, 4].map((h) => {
    const p = reg.states.map((st) => st.ahead[h]);
    const k = p.indexOf(Math.max(...p));
    const storm = reg.states[reg.k - 1].ahead[h];
    return html`<li key=${h}><span class="caption">${h === 0 ? "Tomorrow" : `Day ${h + 1}`}</span>
      <${WeatherIcon} kind=${wxOf(reg.states[k])} size=${36} still=${true} />
      <b>${reg.states[k].name}</b><span class="caption">${pct(storm, 0)} stormy</span></li>`;
  })}</ol>`;
}

// ------------------------------------------------------------------ Phase 33: the track record
// Every trading evening the demo writes down tomorrow's forecast for each sample portfolio before tomorrow's prices
// exist, and the next evening what happened (data/ledger/forecasts.csv, hash-chained, in git). Beside the live record:
// the same forecasts replayed over 20 years. /api/scoreboard serves both.
const LIGHT = { green: "Held up", yellow: "A little optimistic", red: "Too optimistic" };
function Light({ light, small }) {
  return html`<span class=${"tl tl-" + light} title=${LIGHT[light] || light}><i aria-hidden="true"></i>${small ? null : LIGHT[light] || light}</span>`;
}
function Scoreboard({ caution, onClose }) {
  const [sb, setSb] = useState(null);
  const [err, setErr] = useState(null);
  const [level, setLevel] = useState(CAUTION[caution] ? CAUTION[caution].c : 0.99);
  useEffect(() => { api("GET", "/api/scoreboard").then(setSb).catch((e) => setErr(e.message)); }, []);
  const live = sb ? sb.live.filter((x) => Math.abs(x.confidence - level) < 1e-9) : [];
  const pooled = live.find((x) => x.portfolio === "all samples");
  const rp = sb && sb.replay ? sb.replay.portfolios.map((p) => ({ name: p.portfolio, ...p.levels.find((l) => Math.abs(l.confidence - level) < 1e-9) })) : [];
  return html`<${Modal} label="Our track record" onClose=${onClose}>
    <div class="scoreboard">
      <p class="caption">Every trading evening we write down tomorrow's bad-day figure for each sample portfolio, before tomorrow's prices exist; the next evening, what happened goes next to it. Nothing is rewritten. A "crossing" is a day that lost more than the figure.</p>
      <${Segmented} label="Bad day" id="sb-level" value=${String(level)} onChange=${(v) => setLevel(Number(v))}
        options=${[["0.95", "1 day in 20"], ["0.975", "1 in 40"], ["0.99", "1 in 100"]]} />
      ${err ? html`<div class="error" role="alert">${err}</div>` : !sb ? html`<p class="caption" role="status"><span class="spinner"></span> Loading…</p>` : html`
        <section aria-labelledby="sb-live"><h4 id="sb-live">${sb.started ? `Live, since ${sb.started}` : "Live record"}</h4>
          ${pooled ? html`<p class="sb-head"><b>${pooled.breaches}</b> crossings in ${pooled.days.toLocaleString()} portfolio-days; about ${num(pooled.expected, 1)} expected. <${Light} light=${pooled.traffic_light} /></p>`
            : html`<p class="caption">${sb.latest_forecast ? `The first forecasts were made from prices to ${sb.latest_forecast}; they are settled the evening after the next close.` : "It starts with the next trading evening's forecast, and fills in one day at a time."}</p>`}
          ${live.length > 1 ? html`<table class="sbtable"><thead><tr><th>Portfolio</th><th>Days</th><th>Crossings</th><th>Expected</th><th></th></tr></thead>
            <tbody>${live.filter((x) => x.portfolio !== "all samples").map((x) => html`<tr key=${x.portfolio}><td>${x.portfolio}</td><td>${x.days}</td><td>${x.breaches}</td><td>${num(x.expected, 1)}</td><td><${Light} light=${x.traffic_light} small=${true} /></td></tr>`)}</tbody></table>` : null}
          <p class="caption sb-chain">${sb.chain.ok ? html`✓ Record intact: ${sb.chain.rows} entries, each sealed with the one before it (SHA-256).` : html`<b>The record failed its check:</b> ${sb.chain.problem}`}</p>
        </section>
        ${sb.replay ? html`<section aria-labelledby="sb-replay"><h4 id="sb-replay">The same forecasts, replayed over ${rp[0] ? rp[0].from.slice(0, 4) : ""} to ${rp[0] ? rp[0].to.slice(0, 4) : ""}</h4>
          <p class="caption">Each square is a calendar year: did the crossings stay within what chance allows?</p>
          ${rp.map((p) => html`<div class="sbrow" key=${p.name}>
            <div class="sbname"><b>${p.name}</b><span class="caption">${p.breaches} crossings in ${p.days.toLocaleString()} days (${num(p.expected, 0)} expected)</span></div>
            <div class=${"sbyears"} role="img" aria-label=${`${p.name}: ` + ["green", "yellow", "red"].map((z) => `${p.years.filter((y) => y.light === z).length} ${LIGHT[z].toLowerCase()} years`).join(", ")}>
              ${p.years.map((y) => html`<i key=${y.year} class=${"tl-" + y.light} title=${`${y.year}: ${y.breaches} crossings, ${num(y.expected, 1)} expected`}></i>`)}</div>
          </div>`)}
          <p class="caption sblegend"><${Light} light="green" /> <${Light} light="yellow" /> <${Light} light="red" /></p>
          <p class="caption">Replayed by the C++ engine: each day's figure comes only from the 250 days before it. The years it fell behind most often were 2020, 2018 and 2008: sudden shocks after calm spells, which the estimate learns about only as the rough days arrive.</p>
        </section>` : null}`}
    </div>
  <//>`;
}

// ------------------------------------------------------------------ Phase 34: what drives it
// The engine's factor report: each factor's share of the portfolio's variance, split sequentially (Experiment 39:
// the factors orthogonalized in order, market first, so every share is what a factor adds and none is negative) and
// what is specific to the holdings themselves.
function FactorBars({ fr }) {
  const rows = fr.factors.filter((f) => Math.abs(f.share) >= 0.01).sort((a, b) => Math.abs(b.share) - Math.abs(a.share));
  const small = fr.factors.filter((f) => Math.abs(f.share) < 0.01).reduce((a, f) => a + f.share, 0);
  const all = [...rows.map((f) => ({ label: f.label, share: f.share, key: f.factor })),
    ...(Math.abs(small) >= 0.005 ? [{ label: "the rest of the yardsticks", share: small, key: "rest" }] : []),
    { label: "your own picks", share: fr.specific_share, key: "specific" }];
  const max = Math.max(...all.map((x) => Math.abs(x.share)), 0.01);
  return html`<div class="fbars" role="list" aria-label="Share of the portfolio's swings by source">${all.map((x) => html`
    <div class="fbar" role="listitem" key=${x.key}>
      <span class="fname">${x.label}</span>
      <span class="ftrack" aria-hidden="true"><i class=${(x.share < 0 ? "neg " : "") + (x.key === "specific" ? "spec" : "")}
        style=${{ width: (50 * Math.abs(x.share) / max) + "%", [x.share < 0 ? "right" : "left"]: "50%" }}></i></span>
      <span class="fval">${x.share < 0 ? "−" : ""}${pct(Math.abs(x.share), 0)}</span>
    </div>`)}</div>
    ${all.some((x) => x.share < -0.005) ? html`<p class="caption">Bars to the left offset the others: they tend to move the other way.</p>` : null}
    <p class="caption">Each yardstick counts what it adds beyond the ones above it in our list, starting with the stock market.</p>`;
}

// ------------------------------------------------------------------ Phase 35: do they fall together?
// The engine's dependence report drawn as a network: each holding a dot, each link as thick as the pair's
// correlation, on calm days or on rough days (split by the past 21 days' volatility, so a day's own return never
// decides its group). Switching between them shows the links tighten.
function LinkNetwork({ dep, assets }) {
  const [mode, setMode] = useState("calm");
  const show = assets.slice().sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, 12);
  const n = show.length, R = 80, C = 120;
  const pos = Object.fromEntries(show.map((a, i) => [a.ticker, [C + R * Math.cos(2 * Math.PI * i / n - Math.PI / 2), C + R * Math.sin(2 * Math.PI * i / n - Math.PI / 2)]]));
  const key = mode === "calm" ? "corr_calm" : "corr_stress";
  const links = dep.pairs.filter((p) => pos[p.a] && pos[p.b]);
  const maxW = Math.max(...show.map((a) => Math.abs(a.weight)), 1e-9);
  return html`<div class="netwrap">
    <${Segmented} label="Show" id="net-mode" value=${mode} onChange=${setMode} options=${[["calm", "Calm days"], ["stress", "Rough days"]]} />
    <svg class="net" viewBox="0 0 240 240" role="img" aria-label=${`Links between holdings on ${mode === "calm" ? "calm" : "rough"} days: average ${num(dep.avg[key], 2)}`}>
      ${links.map((p) => {
        const c = p[key], [x1, y1] = pos[p.a], [x2, y2] = pos[p.b];
        return html`<line key=${p.a + p.b} x1=${x1} y1=${y1} x2=${x2} y2=${y2} class=${"link" + (c < 0 ? " neg" : "")}
          style=${{ strokeWidth: (0.5 + 7 * Math.abs(c)).toFixed(2), opacity: (0.25 + 0.75 * Math.abs(c)).toFixed(2) }}><title>${p.a}–${p.b}: ${num(c, 2)}</title></line>`;
      })}
      ${show.map((a) => {
        const [x, y] = pos[a.ticker], rad = 7 + 9 * Math.abs(a.weight) / maxW;
        const ang = Math.atan2(y - C, x - C), lx = x + (rad + 8) * Math.cos(ang), ly = y + (rad + 8) * Math.sin(ang) + 3.5;
        const anchor = Math.abs(Math.cos(ang)) < 0.3 ? "middle" : Math.cos(ang) > 0 ? "start" : "end";
        return html`<g key=${a.ticker}><circle cx=${x} cy=${y} r=${rad.toFixed(1)} class="node" />
          <text x=${lx.toFixed(1)} y=${ly.toFixed(1)} text-anchor=${anchor} class="nodelabel">${a.ticker}</text></g>`; })}
    </svg>
    <p class="caption">Thicker lines: the two tend to move together${links.some((p) => p[key] < 0) ? "; dashed: they tend to move apart" : ""}. ${mode === "calm" ? `${dep.calm_days} calm days` : `${dep.stress_days} rough days`}, average link ${num(dep.avg[key], 2)}.</p>
  </div>`;
}

// ------------------------------------------------------------------ Phase 36: how we worked it out, playable
// Each explainer runs on the visitor's device: the histogram's line comes from the same C++ kernel as the sliders
// (compiled to WebAssembly, on the portfolio's own daily returns), the futures are resampled from those days, and the
// crisis replay walks the engine's stress path day by day. Every one has three layers: plain words, the formula,
// and the code that computes it.
function seeded(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }

function useMotion() { return !reduceMotion(); }

function HistogramPlay({ returns, value, c0, es }) {
  const [c, setC] = useState(c0);
  const [shown, setShown] = useState(useMotion() ? 0 : returns.length);
  const [eng, setEng] = useState(null);
  useEffect(() => { loadEngine().then((e) => setEng(e.bind(Float64Array.from(returns), returns.length, 1))).catch(() => setEng(false)); }, [returns]);
  useEffect(() => {
    if (shown >= returns.length) return undefined;
    const step = Math.max(1, Math.ceil(returns.length / 90));       // about 1.5 s at 60 frames a second
    const id = requestAnimationFrame(() => setShown((k) => Math.min(returns.length, k + step)));
    return () => cancelAnimationFrame(id);
  }, [shown, returns.length]);
  const losses = useMemo(() => returns.map((x) => -x), [returns]);      // gains on the left, losses on the right
  const lo = Math.min(...losses), hi = Math.max(...losses), nb = 40, wbin = (hi - lo) / nb || 1;
  const counts = new Array(nb).fill(0);
  for (let t = 0; t < shown; t++) counts[Math.min(nb - 1, Math.floor((losses[t] - lo) / wbin))]++;
  const full = eng ? eng.risk(Float64Array.of(1), c, 1) : null;     // same kernel, one "holding": the portfolio
  const v = full ? full.var : null;
  const cutX = v;
  const past = v != null ? returns.filter((x) => -x >= v).length : 0;
  const maxC = Math.max(...counts, 1), W = 320, H = 120;
  const X = (x) => ((x - lo) / (hi - lo)) * W;
  return html`<div class="play">
    <svg viewBox=${`0 0 ${W} ${H + 18}`} class="playsvg" role="img" aria-label=${`${shown} of ${returns.length} past days; ${past} of them lost more than the line`}>
      ${counts.map((k, i) => { const x0 = lo + i * wbin; const bad = cutX != null && x0 >= cutX - 1e-12;
        return html`<rect key=${i} x=${(i * W) / nb + 0.5} y=${H - (H * k) / maxC} width=${W / nb - 1} height=${(H * k) / maxC} class=${bad ? "bin bad" : "bin"} />`; })}
      ${cutX != null && shown >= returns.length ? html`<line x1=${X(cutX)} x2=${X(cutX)} y1="0" y2=${H} class="cut" />
        ${es ? html`<line x1=${X(full.es)} x2=${X(full.es)} y1="10" y2=${H} class="cut es" />` : null}
        <text x=${X(cutX) + 4} y="12" class="cutlabel">line</text>` : null}
      <text x="0" y=${H + 14} class="axislabel">gains</text><text x=${W} y=${H + 14} text-anchor="end" class="axislabel">losses: ${pct(hi, 0)} of the money</text>
    </svg>
    ${shown < returns.length ? html`<p class="caption" aria-live="polite">Dropping in day ${shown.toLocaleString()} of ${returns.length.toLocaleString()}…</p>` : html`
      <label class="playslider"><span>How rare is a bad day? <b>1 in ${oneIn(c)}</b></span>
        <input type="range" min="0.9" max="0.995" step="0.005" value=${c} aria-valuetext=${`1 day in ${oneIn(c)}`} onInput=${(e) => setC(Number(e.target.value))} /></label>
      <p aria-live="polite">${past} of the ${returns.length.toLocaleString()} past days lost more than the line, so on this past alone a ${oneIn(c) >= 100 ? "very " : ""}bad day loses <b>${v != null ? money(v * value) : "…"}</b>${es && full ? html`; the days past it lost <b>${money(full.es * value)}</b> on average (dashed line)` : null}.</p>
      <button type="button" class="link small" onClick=${() => setShown(0)}>Drop the days in again</button>`}
  </div>`;
}

function FanPlay({ returns, value, c }) {
  const [h, setH] = useState(20);
  const paths = useMemo(() => {
    const rnd = seeded(36), out = [];
    for (let p = 0; p < 20000; p++) {                 // Experiment 41: 2,000 paths left the 1-in-100 figure 13% off
      let v = 1; const path = [1];
      for (let d = 0; d < 60; d++) { v *= 1 + returns[Math.floor(rnd() * returns.length)]; path.push(v); }
      out.push(path);
    }
    return out;
  }, [returns]);
  const ends = paths.map((p) => p[h]).sort((a, b) => a - b);
  const k = Math.floor((1 - c) * ends.length), cut = ends[k];
  const shown = paths.slice(0, 80), W = 320, H = 140;
  const all = shown.flatMap((p) => p.slice(0, h + 1));
  const lo = Math.min(...all, cut), hi = Math.max(...all);
  const X = (d) => (d / h) * W, Y = (v) => H - ((v - lo) / (hi - lo || 1)) * H;
  return html`<div class="play">
    <svg viewBox=${`0 0 ${W} ${H}`} class="playsvg" role="img" aria-label=${`80 of 20,000 possible next ${h} days; in 1 of ${oneIn(c)} the portfolio ends below ${money((cut - 1) * value)}`}>
      <line x1="0" x2=${W} y1=${Y(1)} y2=${Y(1)} class="base" />
      ${shown.map((p, i) => html`<polyline key=${i} class=${p[h] <= cut ? "path bad" : "path"} points=${p.slice(0, h + 1).map((v, d) => `${X(d).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")} />`)}
      <line x1="0" x2=${W} y1=${Y(cut)} y2=${Y(cut)} class="cut" />
    </svg>
    <label class="playslider"><span>How far ahead? <b>${h} trading day${h > 1 ? "s" : ""}</b></span>
      <input type="range" min="1" max="60" step="1" value=${h} aria-valuetext=${`${h} trading days`} onInput=${(e) => setH(Number(e.target.value))} /></label>
    <p aria-live="polite">We built 20,000 possible next ${h} days by drawing past days at random, in any order. In 1 of ${oneIn(c)} of them the portfolio ends at least <b>${money((1 - cut) * value)}</b> down (the red lines).</p>
  </div>`;
}

function CrisisPlay({ scen, value }) {
  const path = scen.value;
  const [d, setD] = useState(useMotion() ? 0 : path.length - 1);
  const [playing, setPlaying] = useState(useMotion());
  useEffect(() => {
    if (!playing) return undefined;
    if (d >= path.length - 1) { setPlaying(false); return undefined; }
    const id = setTimeout(() => setD((k) => Math.min(path.length - 1, k + Math.max(1, Math.ceil(path.length / 120)))), 16);
    return () => clearTimeout(id);
  }, [d, playing]);
  const lo = Math.min(...path), hi = Math.max(...path), W = 320, H = 120;
  const X = (i) => (i / (path.length - 1)) * W, Y = (v) => H - ((v - lo) / (hi - lo || 1)) * H;
  const peak = Math.max(...path.slice(0, d + 1));
  return html`<div class="play">
    <svg viewBox=${`0 0 ${W} ${H}`} class="playsvg" role="img" aria-label=${`${scen.name}, day ${d + 1} of ${path.length}: ${money((path[d] - 1) * value)}`}>
      <polyline class="path dim" points=${path.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")} />
      <polyline class="path now" points=${path.slice(0, d + 1).map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")} />
      <circle cx=${X(d)} cy=${Y(path[d])} r="4" class="dot" />
    </svg>
    <label class="playslider"><span>${scen.name}: <b>${scen.path_dates ? scen.path_dates[d] : `day ${d + 1}`}</b> (day ${d + 1} of ${path.length})</span>
      <input type="range" min="0" max=${path.length - 1} step="1" value=${d} aria-valuetext=${`day ${d + 1}`} onInput=${(e) => { setPlaying(false); setD(Number(e.target.value)); }} /></label>
    <p aria-live="polite">${money(Math.abs(path[d] - 1) * value)} ${path[d] >= 1 ? "up" : "down"} so far; ${money((peak - path[d]) * value)} below the best point before it. Held to the end: <b>${money(Math.abs(path[path.length - 1] - 1) * value)} ${path[path.length - 1] >= 1 ? "up" : "lost"}</b>.</p>
    <button type="button" class="link small" onClick=${() => { setD(0); setPlaying(true); }}>Play it from the start</button>
  </div>`;
}

const FORMULA = {
  bad: "Portfolio return on day t: r_t = Σ w_i r_i,t\nBad-day line (VaR) at confidence c: the loss L = −r exceeded on a share 1 − c of days\nVaR_c = −Q_{1−c}(r), Q by linear interpolation between sorted returns\nThe story's figure averages eight such estimates, from past days, normal and t distributions, EWMA and GARCH volatility.",
  worse: "Expected Shortfall (the average past the line): ES_c = E[L | L ≥ VaR_c]\nOver h days, bootstrap: draw h past days with replacement, value = Π (1 + r), repeat 20,000 times; the (1 − c) quantile of the ends.",
  crisis: "Replay with today's weights w, held without trading: V_t = (1 − Σ w_i) + Σ w_i Π_{s≤t} (1 + r_i,s)\nA holding too young for the crisis moves as its beta times the market that day\nDrawdown_t = 1 − V_t / max_{s≤t} V_s",
};
FORMULA.ride = "A 1-in-20 month: L_21 = 1.645 · σ_EWMA · √21, with σ²_t+1 = 0.94 σ²_t + 0.06 r_t²\nShare of h-day holds that ended down: #{t : V_t+h < V_t} / (N − h), V = value of the portfolio\nDeepest fall: max_t (1 − V_t / max_{s≤t} V_s); recovery: first day after the low with V ≥ the old high";
FORMULA.comfort = "Mix with a share s in the safer bond fund b: r_t(s) = (1 − s) Σ w_i r_i,t + s r_b,t (rebalanced daily)\nAverage year = (Π (1 + r_t))^(252 / T) − 1\nBad day = −Q_{1−c}(r(s)), from the same kernel as the sliders";
const CODE = {
  bad: "// cpp/include/qre/kernel/scenario.hpp (the same code runs here, as WebAssembly)\nconst double h = (T - 1) * confidence;\nconst int lo = (int)h;\nconst double a = select(scratch, T, lo);          // lo-th smallest loss\ndouble b = a; /* … the next one up … */\nconst double var = a + (h - lo) * (b - a);",
  worse: "// the futures (static/app.js, FanPlay)\nfor (p = 0; p < 20000; p++) {\n  v = 1;\n  for (d = 0; d < h; d++) v *= 1 + returns[floor(rnd() * returns.length)];\n  ends.push(v);\n}\nends.sort(); cut = ends[floor((1 - c) * ends.length)];",
  crisis: "# python_reference/qre/risk/stress.py, replay()\ngrowth = np.vstack([np.ones(r.shape[1]), np.cumprod(1.0 + r, axis=0)])\nvalue = 1.0 - w.sum() + growth @ w      # weights not summing to 1: the rest is cash\npeak = np.maximum.accumulate(value)\nmax_drawdown = (1.0 - value / peak).max()",
};

CODE.ride = "# python_reference/qre/web/analytics.py, ride_out()\newma_now = float(ew.ewma_vol_path(r)[-1])\nloss_q = 1.6448536269514722 * ewma_now * math.sqrt(21)\nfor h, label in holds:\n    x = lv[h:] / lv[:-h] - 1.0      # every overlapping h-day hold\n    down_share = float((x < 0).mean())";
CODE.comfort = "// static/app.js, ComfortMix\nfor (let k = 0; k <= 100; k++) {\n  const s = k / 100;\n  w = holdings.map((x) => (1 - s) * x); w[bond] += s;\n  const x = kernel.risk(w, c, 1);          // C++ as WebAssembly\n  pts.push({ s, bad: x.var * value, annual: cagr(returnsOf(w)) });\n}";

function HowPanel({ card, detail }) {
  const [layer, setLayer] = useState("plain");
  const [play, setPlay] = useState(false);
  const has = !!card.play;
  return html`<section class="how" aria-label="How we worked it out">
    <div class="howhead"><span class="howlabel">How we worked it out</span>
      ${has ? html`<button type="button" class="playbtn" aria-expanded=${play} onClick=${() => setPlay(!play)}>${play ? "Hide" : "▸ Play with it"}</button>` : null}</div>
    ${has && play ? card.play : null}
    ${detail === "all" && FORMULA[card.key] ? html`<${Segmented} label="Show" id=${"layer-" + card.key} value=${layer} onChange=${setLayer}
        options=${[["plain", "In plain words"], ["formula", "The formula"], ["code", "The code"]]} />` : null}
    ${layer === "plain" || detail !== "all" ? html`<p>${card.how}</p>` : layer === "formula" ? html`<pre class="formula">${FORMULA[card.key]}</pre>` : html`<pre class="code">${CODE[card.key]}</pre>`}
  </section>`;
}


// ------------------------------------------------------------------ Phase 37: what's in it for you
// Shared by the comfort slider and the watch list: the past daily returns of some holdings, from /api/scenarios
async function pastReturns(tickers, years, source) {
  const d = await api("POST", "/api/scenarios", { holdings: tickers.map((t) => ({ ticker: t, weight: 1 })), years, source });
  return { R: window.QreEngine.decodeReturns(d.returns, d.rows, d.cols), rows: d.rows, cols: d.cols, tickers: d.tickers, dates: d.dates };
}
const { portfolioReturns, ewmaPath, growth: growthStats } = window.QreEngine.stats;
const Z95 = 1.6448536269514722;
const filteredBadDay = (r, c, es) => { const x = window.QreEngine.stats.filteredVaR(r, c); return es ? x.es : x.var; };

const SAFE = { SHY: "Short-term government bonds (close to cash)", IEF: "Medium-term government bonds" };
// Comfort against reward: move part of the money into a safer holding and watch the bad day, a bad month, the
// average year and the deepest fall change together. The bad day comes from the WebAssembly scenario kernel.
function ComfortMix({ r, caution, detail }) {
  const cfg = CAUTION[caution];
  const value = r.input.value;
  const [safe, setSafe] = useState(r.input.tickers.includes("SHY") ? "IEF" : "SHY");
  const [share, setShare] = useState(0);
  const [curve, setCurve] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    let gone = false;
    setCurve(null); setErr(null);
    (async () => {
      try {
        const tick = r.input.tickers.includes(safe) ? r.input.tickers : [...r.input.tickers, safe];
        const [eng, d] = await Promise.all([loadEngine(), pastReturns(tick, r.input.years, r.input.source)]);
        if (gone) return;
        const kernel = eng.bind(d.R, d.rows, d.cols);
        const js = d.tickers.indexOf(safe);
        const t0 = performance.now();
        const pts = [];
        for (let k = 0; k <= 100; k++) {
          const s = k / 100;
          const w = new Float64Array(d.cols);
          r.input.tickers.forEach((t, i) => { w[d.tickers.indexOf(t)] += (1 - s) * r.input.weights[i]; });
          w[js] += s;
          const x = kernel.risk(w, cfg.c, 1);
          const rp = portfolioReturns(d.R, d.rows, d.cols, w);
          const g = growthStats(rp), ew = ewmaPath(rp);
          pts.push({ s, bad: (cfg.es ? x.es : x.var) * value, month: Z95 * ew[rp.length] * Math.sqrt(21) * value, annual: g.annual, fall: g.fall });
        }
        setCurve({ pts, rows: d.rows, ms: performance.now() - t0, kind: kernel.kind });
      } catch (e) { if (!gone) setErr(e.message || String(e)); }
    })();
    return () => { gone = true; };
  }, [safe, caution, r.input.tickers.join(), r.input.weights.join()]);
  if (err) return html`<p class="caption">The comfort slider could not start: ${err}</p>`;
  const pick = html`<${Segmented} label="The safer part" id="cm-safe" value=${safe} onChange=${(v) => { setSafe(v); }}
    options=${Object.keys(SAFE).filter((k) => !(r.input.tickers.length === 1 && r.input.tickers[0] === k)).map((k) => [k, k === "SHY" ? "Near-cash bonds" : "Medium-term bonds"])} />`;
  if (!curve) return html`<div class="comfort">${pick}<p class="caption" role="status"><span class="spinner"></span> Replaying the past days with each mix…</p></div>`;
  const P = curve.pts, cur = P[Math.round(share * 100)], base = P[0];
  const W = 320, H = 92, pad = 6;
  const line = (key, lo, hi) => P.map((p, k) => `${k ? "L" : "M"}${(pad + (W - 2 * pad) * p.s).toFixed(1)},${(H - pad - (H - 2 * pad) * (hi > lo ? (p[key] - lo) / (hi - lo) : 0.5)).toFixed(1)}`).join("");
  const badHi = Math.max(...P.map((p) => p.bad)), annLo = Math.min(...P.map((p) => p.annual), 0), annHi = Math.max(...P.map((p) => p.annual), 0);
  const x = pad + (W - 2 * pad) * share;
  const diff = (a, b, f) => (Math.abs(a - b) < 1e-9 ? "" : ` (${a < b ? "▼" : "▲"} ${f(Math.abs(a - b))})`);
  return html`<div class="comfort">
    ${pick}
    <label class="cm-slider" for="cm-share">How much to keep in the safer part: <b>${pct(share, 0)}</b></label>
    <input id="cm-share" type="range" min="0" max="100" step="1" value=${Math.round(share * 100)}
      aria-valuetext=${`${pct(share, 0)} in ${SAFE[safe].toLowerCase()}; bad day ${money(cur.bad)}, average year ${signed(cur.annual, 1)}`}
      onInput=${(e) => setShare(Number(e.target.value) / 100)} />
    <div class="cm-grid" aria-live="polite">
      <div><span class="caption">${cfg.es ? "Very bad day" : "Bad day"}</span><b class="neg">${money(cur.bad)}</b><small>${diff(cur.bad, base.bad, money)}</small></div>
      <div><span class="caption">A 1-in-20 month</span><b class="neg">${money(cur.month)}</b><small>${diff(cur.month, base.month, money)}</small></div>
      <div><span class="caption">Average year, then</span><b class=${cur.annual >= 0 ? "pos" : "neg"}>${signed(cur.annual, 1)}</b><small>${money(cur.annual * value)} a year</small></div>
      <div><span class="caption">Deepest fall, then</span><b class="neg">−${pct(cur.fall, 0)}</b><small>${diff(cur.fall, base.fall, (v) => pct(v, 0))}</small></div>
    </div>
    <svg class="cm-chart" viewBox=${`0 0 ${W} ${2 * H + 18}`} role="img" aria-label=${`As more goes into the safer part, the bad day falls from ${money(base.bad)} to ${money(P[100].bad)} and the average year changes from ${signed(base.annual, 1)} to ${signed(P[100].annual, 1)}.`}>
      <text x=${W - pad} y="11" class="cm-lab" text-anchor="end">Bad day: ${money(base.bad)} → ${money(P[100].bad)}</text>
      <g transform="translate(0,12)"><path d=${line("bad", 0, badHi)} class="cm-bad" /></g>
      <text x=${W - pad} y=${H + 27} class="cm-lab" text-anchor="end">Average year: ${signed(base.annual, 1)} → ${signed(P[100].annual, 1)}</text>
      <g transform=${`translate(0,${H + 18})`}><path d=${line("annual", annLo, annHi)} class="cm-ann" />
        ${annLo < 0 ? html`<line x1=${pad} x2=${W - pad} y1=${H - pad - (H - 2 * pad) * (0 - annLo) / (annHi - annLo)} y2=${H - pad - (H - 2 * pad) * (0 - annLo) / (annHi - annLo)} class="cm-zero" />` : null}</g>
      <line x1=${x} x2=${x} y1="12" y2=${2 * H + 18} class="cm-now" />
      <text x=${pad} y=${2 * H + 16} class="cm-lab">0% safer</text><text x=${W - pad} y=${2 * H + 16} class="cm-lab" text-anchor="end">100%</text>
    </svg>
    <p class="caption">Less swing usually means less growth: this shows the trade, it doesn't pick a side. "Then" means over the same ${r.input.years} years, which won't repeat exactly.</p>
    ${detail === "all" ? html`<p class="tech">101 mixes, ${curve.rows.toLocaleString()} days each, in ${fmtMs(curve.ms)} on this device (${curve.kind === "webassembly" ? "C++ kernel as WebAssembly" : "JavaScript fallback"}): historical ${level(cfg.c)}% ${cfg.es ? "ES" : "VaR"}; 1-in-20 month = 1.645 σ_EWMA √21 (Experiment 42); average year = CAGR of the daily-rebalanced mix; deepest fall = maximum drawdown.</p>` : null}
  </div>`;
}

// Holding on: share of past holds that ended up and down, for each length
function HoldBars({ holds, value }) {
  return html`<div class="holds">${holds.map((h) => html`<div class="hold" key=${h.days}>
    <span class="hold-k">${h.label}</span>
    <div class="hold-bar" role="img" aria-label=${`${h.label}: ${pct(1 - h.down_share, 0)} of past holds ended up, ${pct(h.down_share, 0)} ended down`}>
      <i class="down" style=${{ width: (100 * h.down_share) + "%" }}></i><i class="up" style=${{ width: (100 * (1 - h.down_share)) + "%" }}></i></div>
    <span class="hold-v"><b class="neg">${pct(h.down_share, 0)}</b> down</span>
    <span class="hold-m caption">typical ${signed(h.median, 0)}</span>
  </div>`)}
  <p class="caption hold-legend"><span class="wi-key bad"></span> ended below where it started · <span class="wi-key up"></span> ended above</p></div>`;
}
const months = (days) => { const m = Math.round(days / 21); return m < 1 ? `${days} trading days` : m === 1 ? "about a month" : m < 24 ? `about ${m} months` : `about ${Math.round(m / 12 * 10) / 10} years`; };

// Watching a portfolio: kept on this device. On a later visit the welcome screen works out the bad day again from
// the newest prices (filtered historical simulation) and says if it moved by more than the chosen amount.
const WATCH_KEY = "qre-watch";
const loadWatches = () => { try { const w = JSON.parse(store.get(WATCH_KEY) || "[]"); return Array.isArray(w) ? w.filter((x) => x && x.pick && x.base) : []; } catch (e) { return []; } };
const saveWatches = (ws) => store.set(WATCH_KEY, JSON.stringify(ws.slice(0, 5)));
const watchId = (pick) => pick.holdings.map((h) => `${h.ticker}:${h.weight}`).join(",");
async function badDayNow(tickers, weights, years, source, caution) {
  const d = await pastReturns(tickers, years, source);
  const w = new Float64Array(d.cols);
  tickers.forEach((t, i) => { w[d.tickers.indexOf(t)] += weights[i]; });
  const cfg = CAUTION[caution];
  return { bad: filteredBadDay(portfolioReturns(d.R, d.rows, d.cols, w), cfg.c, cfg.es), date: d.dates[d.dates.length - 1] };
}

function WatchButton({ pick, plan, r }) {
  const id = watchId(pick);
  const [list, setList] = useState(loadWatches);
  const mine = list.find((w) => w.id === id);
  const [move, setMove] = useState(mine ? mine.move : 0.2);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const start = async () => {
    setBusy(true); setErr(null);
    try {
      const b = await badDayNow(r.input.tickers, r.input.weights, r.input.years, r.input.source, plan.caution);
      const w = { id, pick: { name: pick.name, source: pick.source, holdings: pick.holdings }, plan: { value: Number(plan.value), caution: plan.caution, years: plan.years },
        tickers: r.input.tickers, weights: r.input.weights, years: r.input.years, source: r.input.source, move, base: b, since: b.date };
      const next = [w, ...list.filter((x) => x.id !== id)].slice(0, 5);
      saveWatches(next); setList(next);
    } catch (e) { setErr(e.message || String(e)); } finally { setBusy(false); }
  };
  const stop = () => { const next = list.filter((x) => x.id !== id); saveWatches(next); setList(next); };
  return html`<div class="watch" role="group" aria-label="Keep an eye on this portfolio">
    ${mine ? html`<p><b>Watching.</b> Next time you open qre, we'll check the newest prices and tell you if the bad day has moved by more than ${pct(mine.move, 0)} since ${mine.since}.
        <button type="button" class="link" onClick=${stop}>Stop watching</button></p>`
      : html`<p><b>Keep an eye on it?</b> We'll check the newest prices each time you open qre, and tell you if the bad day moves by more than:</p>
        <${Segmented} label="Tell me when it moves by" id="watch-move" value=${String(move)} onChange=${(v) => setMove(Number(v))}
          options=${[["0.1", "10%"], ["0.2", "20%"], ["0.3", "30%"]]} />
        <button type="button" class="secondary" disabled=${busy} onClick=${start}>${busy ? "Saving…" : "Watch this portfolio"}</button>
        <p class="caption">Kept in this browser only, not sent anywhere.</p>`}
    ${err ? html`<p class="caption" role="alert">Couldn't start watching: ${err}</p>` : null}
  </div>`;
}

function Watches({ onOpen }) {
  const [list, setList] = useState(loadWatches);
  const [now, setNow] = useState({});
  useEffect(() => {
    let gone = false;
    list.forEach((w) => {
      badDayNow(w.tickers, w.weights, w.years, w.source, w.plan.caution)
        .then((x) => { if (!gone) setNow((n) => ({ ...n, [w.id]: x })); })
        .catch((e) => { if (!gone) setNow((n) => ({ ...n, [w.id]: { error: e.message || String(e) } })); });
    });
    return () => { gone = true; };
  }, [list.length]);
  if (!list.length) return null;
  const stop = (id) => { const next = list.filter((x) => x.id !== id); saveWatches(next); setList(next); };
  return html`<section class="watches" aria-label="Portfolios you are watching">
    <p class="eyebrow">Portfolios you're watching</p>
    ${list.map((w) => {
      const x = now[w.id], v = w.plan.value;
      const ch = x && !x.error ? x.bad / w.base.bad - 1 : null;
      const alert = ch != null && Math.abs(ch) >= w.move;
      return html`<div key=${w.id} class=${"watchrow" + (alert ? (ch > 0 ? " up" : " down") : "")} role=${alert ? "alert" : null}>
        <div><b>${w.pick.name}</b><span class="caption">${money(v)} · ${CAUTION[w.plan.caution].label}</span></div>
        <div class="watchnum">${!x ? html`<span class="spinner"></span>` : x.error ? html`<span class="caption">couldn't check: ${x.error}</span>`
          : html`${alert ? html`<b>${ch > 0 ? "Riskier" : "Calmer"}:</b> ` : html`<b>Steady:</b> `}bad day ${money(x.bad * v)}
            <span class=${ch > 0 ? "neg" : "pos"}>${ch >= 0 ? "▲" : "▼"} ${pct(Math.abs(ch), 0)}</span>
            <span class="caption">since ${w.since} (${money(w.base.bad * v)}), prices to ${x.date}</span>`}</div>
        <div class="watchbtns"><button type="button" class="secondary small" onClick=${() => onOpen(w)}>See the story</button>
          <button type="button" class="link small" onClick=${() => stop(w.id)}>Stop watching</button></div>
      </div>`;
    })}
  </section>`;
}

// ---- step 3: the story
function buildCards({ r, stress, opt, caution, detail = "more", onTry }) {
  const value = r.input.value;
  const cfg = CAUTION[caution];
  const c = cfg.c;
  const pick = (conf) => r.risk.next_day.find((x) => x.model === "combined" && Math.abs(x.confidence - conf) < 1e-9);
  const main = pick(c) || pick(Math.max(...r.input.confidence));
  const head = cfg.es ? main.es : main.var;
  const returns = r.analytics.series.returns;
  const worstDays = r.analytics.returns.worst_days.slice(0, 3);
  const v = r.analytics.volatility;
  const bt = r.risk.backtest.find((b) => b.model === "combined" && Math.abs(b.confidence - c) < 1e-9);
  const fc = r.risk.forecasts[level(c)] || r.risk.forecasts[Object.keys(r.risk.forecasts)[0]];
  const scen = stress && stress.scenarios ? stress.scenarios.filter((s) => s.available && s.total_return != null) : [];
  const worst = scen.length ? scen.reduce((a, b) => (b.total_return < a.total_return ? b : a)) : null;
  const assets = r.analytics.assets;
  const top = assets.length > 1 ? assets.reduce((a, b) => (b.risk_contribution > a.risk_contribution ? b : a)) : null;
  const ratio = v.ewma_now / v.realized_full;
  const nModels = r.risk.models.length;
  const nDays = r.data.rows - 1;
  const cards = [];

  cards.push({ key: "bad", title: cfg.es ? "Your very bad days" : "Your bad day",
    number: head * value, numberClass: "neg", numberNote: `${pct(head, 1)} of ${money(value)}`,
    text: cfg.es
      ? html`About 1 trading day in 100 is a very bad one. On those days this portfolio would lose <b>${money(head * value)}</b> on average. Every bar below is how many past days ended with that gain or loss; the red ones are the days past the bad-day line.`
      : html`On ${oneIn(c) - 1} trading days out of ${oneIn(c)}, this portfolio should lose less than <b>${money(head * value)}</b>. Every bar below is how many past days ended with that gain or loss; the red ones crossed the line.`,
    picture: html`<${DayHistogram} returns=${returns} value=${value} cut=${main.var * value} />`, terms: ["var", "confidence"],
    play: html`<${HistogramPlay} returns=${returns} value=${value} c0=${c} es=${!!cfg.es} />`,
    share: { kind: "hist", returns, cut: main.var },
    how: `We looked at the last ${nDays.toLocaleString()} trading days of these holdings together. ${nModels} different methods each estimate the next day's loss from them, in their own way, and we combine their answers so no single method's blind spot decides.`,
    tech: `Combined ${level(c)}% ${cfg.es ? "Expected Shortfall" : "VaR"}, equal-weight average of ${r.risk.models.map((m) => MODEL_LABEL[m] || m).join(", ")}; ${nDays} daily returns, ${r.data.start} to ${r.data.end}.` });

  cards.push({ key: "worse", title: "When it's worse than that",
    number: cfg.es ? -worstDays[0].return * value : main.es * value, numberClass: "neg",
    numberNote: cfg.es ? `the worst day, ${worstDays[0].date}` : "the average of the days past the line",
    text: cfg.es
      ? html`The line is not a floor. The single worst day in this history lost <b>${money(-worstDays[0].return * value)}</b>, ${num(-worstDays[0].return / main.es, 1)} times the average very bad day.`
      : html`The line is not a floor. When a day does cross it, the loss averages <b>${money(main.es * value)}</b>, and the worst day in this history lost ${money(-worstDays[0].return * value)}.`,
    picture: html`<div><${DayHistogram} returns=${returns} value=${value} cut=${main.var * value} zoomTail=${true} />
      <ul class="days">${worstDays.map((d) => html`<li key=${d.date}><span>${d.date}</span><b class="neg">−${money(-d.return * value)}</b></li>`)}</ul></div>`,
    terms: ["es", "tails"],
    play: html`<${FanPlay} returns=${returns} value=${value} c=${c} />`,
    share: { kind: "hist", returns, cut: main.var },
    how: "We take every past day that lost more than the line and average those losses, in each method, then combine them. It answers: if it's a bad day, how bad?",
    tech: `ES ${level(c)}% = mean loss beyond VaR ${level(c)}%; combined ES ${pct(main.es, 2)} against VaR ${pct(main.var, 2)} (ratio ${num(main.es / main.var, 2)}).` });

  cards.push({ key: "now", title: ratio > 1.15 ? "Markets are rougher than usual" : ratio < 0.85 ? "Markets are calmer than usual" : "Markets are about as calm as usual",
    number: null,
    text: html`This portfolio's prices are swinging about <b>${pct(v.ewma_now, 0)} a year</b> right now, against ${pct(v.realized_full, 0)} on average since ${r.data.start.slice(0, 4)}.${" "}
      ${ratio > 1.15 ? "The bad-day figure is higher because of that; it falls back as markets settle." : ratio < 0.85 ? "Calm spells end, often suddenly, so the bad-day figure can rise quickly." : "So the bad-day figure is close to its usual level."}`,
    picture: html`<${Gauge} now=${v.ewma_now} usual=${v.realized_full} />`, terms: ["volatility", "ewma"],
    how: "\"Now\" weighs recent days most: each day counts 6% less than the day after it, so the last few weeks dominate. \"Usual\" is the plain average of all the days.",
    tech: `EWMA (λ = 0.94) annualized volatility ${pct(v.ewma_now, 1)} against realized ${pct(v.realized_full, 1)} over the window; ratio ${num(ratio, 2)}.` });

  //Phase 32: the portfolio's weather, from the regime model
  const reg = r.risk.regime;
  if (reg && reg.k >= 2) {
    const tomorrow = reg.states.map((st) => st.ahead[0]);
    const k = tomorrow.indexOf(Math.max(...tomorrow));
    const st = reg.states[k], calm = reg.states[0], storm = reg.states[reg.k - 1];
    const mixVar = mixtureVar(reg.states, tomorrow, c);
    const stormDays = Math.round(storm.expected_days || 0);
    cards.push({ key: "weather", title: `Portfolio weather: ${st.name.toLowerCase()}`, number: st.ahead[0], numberClass: k === reg.k - 1 ? "neg" : "",
      numberFormat: (x) => pct(x, 0), numberNote: `chance tomorrow is ${st.name.toLowerCase()}`,
      text: html`Markets move between moods. For this portfolio, a <b>stormy</b> spell swings about ${pct(storm.vol_annual, 0)} a year and usually lasts ${stormDays > 0 ? `about ${stormDays} trading days` : "a while"}; a <b>calm</b> one swings about ${pct(calm.vol_annual, 0)}, so a stormy day's moves are about ${num(storm.vol / calm.vol, 1)} times as big. When the forecast turns stormy, expect the bad-day figure to rise.`,
      picture: html`<div class="wx-card"><div class="wx-now"><${WeatherIcon} kind=${wxOf(st)} size=${84} /></div>
        <${WeatherForecast} reg=${reg} /><${RegimeStrip} reg=${reg} /></div>`, terms: ["regime", "volatility"],
      how: `We looked at the last ${reg.path.dates.length.toLocaleString()} daily moves. The computer found ${reg.k} kinds of days in them: some calm, some wild. It also learned how often one kind turns into another. The last few days give the odds for tomorrow. Further ahead, the odds drift back to normal.`,
      tech: `Gaussian hidden Markov model, ${reg.k} regimes (lower BIC of 2 and 3), Baum-Welch EM in ${reg.iterations} iterations, log-likelihood ${num(reg.loglik, 1)}; filtered P(regime | data to ${reg.path.dates[reg.path.dates.length - 1]}); ${level(c)}% VaR of the next-day mixture ${pct(mixVar, 2)}.` });
  }

  if (bt && fc) {
    const days = Math.round(bt.expected / (1 - c));
    const n = fc.dates.length, from = Math.max(0, n - days);
    const verdict = bt.traffic_light === "green" ? "The estimate has held up" : bt.traffic_light === "yellow" ? "The estimate has been a little optimistic" : "The estimate has been too optimistic";
    cards.push({ key: "held", title: verdict, number: null,
      text: html`We checked: each day for the last ${days} trading days, we made the same estimate from the days before, then looked at what happened. Losses crossed the line on <b>${bt.breaches} days</b>; about ${num(bt.expected, 1)} would be expected.`,
      picture: html`<${LineChart} dates=${fc.dates.slice(from)} height=${200}
        bars=${{ name: "real loss", color: css("--line"), values: fc.loss.slice(from).map((l) => Math.max(0, l) * value) }}
        series=${[{ name: "the estimate made the day before", color: css("--s1"), values: fc.combined_var.slice(from).map((x) => (x == null ? null : x * value)) }]}
        markers=${fc.loss.slice(from).map((l, i) => (fc.combined_var[from + i] != null && l > fc.combined_var[from + i] ? { i, v: l * value, color: css("--bad") } : null)).filter(Boolean)}
        yFormat=${(x) => money(x)} />`, terms: ["backtest", "breach"],
      how: "Each day we pretended not to know the future: we made the estimate from the days before only, then checked the real loss the next day. A few crossings are expected; far more means the estimate runs low.",
      tech: `${bt.n_obs} forecasts at ${level(c)}%: ${bt.breaches} breaches, ${num(bt.expected, 1)} expected; Kupiec p = ${num(bt.kupiec_p, 3)}, Christoffersen p = ${num(bt.christoffersen_p, 3)}; Basel traffic light ${bt.traffic_light}.` });
  }

  if (worst) {
    const rows = [...scen].sort((a, b) => a.total_return - b.total_return).slice(0, 6).map((s) => ({ k: s.name, v: s.total_return }));
    cards.push({ key: "crisis", title: "If a past crisis happened again", number: -worst.total_return * value, numberClass: "neg",
      numberNote: `${worst.name}, ${worst.from.slice(0, 7)} to ${worst.to.slice(0, 7)}`,
      text: html`Bad days pass; crises last months. Replaying the ${worst.name} on today's holdings loses <b>${money(-worst.total_return * value)}</b>, ${num(-worst.total_return / main.var, 0)} bad days' worth, held through without selling.`,
      picture: html`<${Bars} rows=${rows} value=${value} />`, terms: ["stress", "drawdown"],
      share: { kind: "rows", rows: rows.map((x) => ({ k: x.k, v: x.v, bad: x.v < 0 })) },
      play: worst.value && worst.value.length > 2 ? html`<${CrisisPlay} scen=${worst} value=${value} />` : null,
      how: "We took how each holding actually moved from the start of the crisis to its low point, and applied those moves to today's amounts. A holding too young for that crisis is stood in for by a similar fund.",
      tech: `${scen.length} historical scenarios; worst: ${worst.name} ${worst.from} to ${worst.to}, total return ${pct(worst.total_return, 1)} with today's weights.` });
  }

  //Phase 37: could you ride out a bad month, and what holding on has looked like
  const ro = r.analytics.ride_out;
  if (ro && ro.month && ro.holds && ro.holds.length) {
    const yr = ro.holds.find((h) => h.days === 252) || ro.holds[ro.holds.length - 1];
    const f = ro.fall;
    cards.push({ key: "ride", title: "Could you ride out a bad month?", number: ro.month.loss_q * value, numberClass: "neg",
      numberNote: "a 1-in-20 month, with markets as they are now",
      text: html`About one month in 20, this portfolio could lose <b>${money(ro.month.loss_q * value)}</b> or more.${" "}
        ${ratio > 1.15 ? html`That is more than usual because markets are rough right now: over these ${r.input.years} years, 1 month in 20 lost more than ${money(ro.month.hist_q * value)}, and the worst lost ${money(ro.month.worst * value)}. `
          : ratio < 0.85 ? html`That is less than usual because markets are calm right now, and calm can end suddenly: over these ${r.input.years} years, 1 month in 20 lost more than ${money(ro.month.hist_q * value)}, and the worst lost ${money(ro.month.worst * value)}. `
          : html`The worst month in these ${r.input.years} years lost ${money(ro.month.worst * value)}. `}Holding on has usually helped: since ${ro.long_start.slice(0, 4)}, <b>${pct(yr.down_share, 0)}</b> of ${yr.label} holds ended below where they started.${" "}
        ${f ? (f.recovered ? html`The deepest fall, ${pct(f.depth, 0)} from ${f.peak.slice(0, 7)}, took ${months(f.fall_days)} to hit bottom and ${months(f.recover_days)} to climb back.`
          : html`The deepest fall, ${pct(f.depth, 0)} from ${f.peak.slice(0, 7)}, has not fully recovered: it is still ${pct(f.now_below_peak, 0)} below that high.`) : null}`,
      picture: html`<${HoldBars} holds=${ro.holds} value=${value} />`, terms: ["holding_period", "drawdown"],
      share: { kind: "holds", holds: ro.holds },
      how: `The bad month starts from how much this portfolio swings right now, with the most recent days counting most, and scales it up to a month. We tested that on 18 years of real prices: it was crossed in 5.0% of later months, as a 1-in-20 figure should be. The bars use every start day since ${ro.long_start.slice(0, 4)} (${num(ro.long_years, 0)} years of prices). For each one we checked whether the portfolio was up or down after a month, half a year, a year and three years. Overlapping holds share most of their days, so treat the bars as a rough guide.`,
      tech: `1-in-20 month = 1.645 × EWMA(0.94) daily vol ${pct(ro.month.ewma_daily, 2)} × √21 = ${pct(ro.month.loss_q, 1)} (overlapping 21-day 5% quantile of the window: ${pct(ro.month.hist_q, 1)}; Experiment 42: breach rate 5.0% vs 6.6%, 2008/2020/2022 8.1% vs 15.7%). Holds from ${ro.long_start} to ${ro.long_end}: ${ro.holds.map((h) => `${h.label} ${h.windows} windows (~${h.separate} separate)`).join(", ")}. Deepest fall ${f ? `${pct(f.depth, 1)} ${f.peak} → ${f.trough}` : "none"}.` });
  }

  //Phase 42: what selling in a hurry would cost
  const lq = r.liquidity;
  if (lq && lq.var > 0) {
    const share = lq.immediate_cost / lq.var;
    const big = [...lq.holdings].sort((x, y) => y.stake_of_day - x.stake_of_day)[0];
    const fmtAdv = (x) => (x >= 1e9 ? `$${num(x / 1e9, 1)} billion` : `$${num(x / 1e6, 0)} million`);
    const stake = (f) => (f < 0.0001 ? "under 0.01%" : pct(f, f < 0.01 ? 2 : 1));
    //an order of magnitude is what the model knows (Experiment 47): two significant figures
    const rough = (x) => { const p = Math.pow(10, Math.floor(Math.log10(x)) - 1), y = Math.round(x / p) * p;
      return y >= 1e9 ? `$${num(y / 1e9, y >= 1e10 ? 0 : 1)} billion` : y >= 1e6 ? `$${num(y / 1e6, 0)} million` : money(y); };
    cards.push({ key: "sell", title: share < 0.05 ? "Selling in a hurry would cost almost nothing" : share < 0.25 ? "Selling in a hurry would cost a little" : "Selling in a hurry would make a bad day worse",
      number: lq.immediate_cost, numberClass: share < 0.05 ? "" : "neg", numberNote: `to sell everything, ${pct(share, share < 0.1 ? 1 : 0)} of a bad day`,
      text: html`Prices give way when you sell, more so the bigger your sale is next to what normally trades. Selling all of this as fast as the market allows would cost about <b>${money(lq.immediate_cost)}</b> in price moves and bid-ask spreads. Your biggest stake, in ${big.ticker}, is ${stake(big.stake_of_day)} of what trades in a day.${" "}
        ${lq.value_where_10pct ? html`It starts adding a tenth to the bad day at about <b>${rough(lq.value_where_10pct)}</b> invested in this mix${lq.value_where_10pct < r.input.value ? ", which you are above" : ""}.` : null}${" "}
        ${lq.best_days > 1 ? html`Spreading the sale over about ${lq.best_days} trading days would keep the total smaller.` : null}`,
      picture: html`<div class="scroll" tabIndex="0"><table class="lqtab">
        <thead><tr><th style=${{ textAlign: "left" }}>Holding</th><th>Trades a day</th><th>Your stake, of a day</th><th>Cost to sell</th></tr></thead>
        <tbody>${lq.holdings.map((h) => html`<tr key=${h.ticker}><td style=${{ textAlign: "left" }}>${h.ticker}</td><td>${fmtAdv(h.adv)}</td>
          <td>${stake(h.stake_of_day)}</td><td>${money(h.cost)}</td></tr>`)}</tbody></table></div>`,
      terms: ["liquidity", "var"],
      how: `For each holding we looked at how many dollars of it change hands on a normal day (the middle of the last ${20} trading days, as of ${lq.asof}). Selling moves the price against you by about the holding's daily swing times the square root of your sale's share of a day's trading; that rule has held across markets and decades of trades. We add half the gap between buying and selling prices, and compare the total with a bad day.`,
      tech: `Square-root impact Y σ_daily √(Q/ADV) Q with Y = 1, at most one ADV a day, plus a 2 bp half-spread; ADV = median daily dollar volume over 20 days to ${lq.asof}; compared with the ${level(lq.confidence)}% normal VaR ${money(lq.var)}; liquidity-adjusted ES ${money(lq.les)} as fast as possible, ${money(lq.les_best)} at the best participation (${pct(lq.best_participation, 0)} of volume, ${lq.best_days} days). Cost ∝ size^1.5, VaR ∝ size: a tenth of the VaR at ${lq.value_where_10pct ? money(lq.value_where_10pct) : "–"} (Experiment 47).` });
  }

  //Phase 37: comfort against reward
  cards.push({ key: "comfort", title: "How much swing is right for you?", number: null,
    text: html`Moving part of the money into government bonds makes the bad days smaller, and usually the good years smaller too. Slide to see both sides of that trade for this portfolio, in your own amounts.`,
    picture: html`<${ComfortMix} r=${r} caution=${caution} detail=${detail} />`, terms: ["safer_part", "var"],
    how: `For each of 101 mixes, from none in the safer part to all of it, we replay the same ${nDays.toLocaleString()} past days. That gives the bad day, a bad month, the average year and the deepest fall. It runs on your own device. The bad day uses only the past days themselves (one of the story's methods), so it can differ from the story's first number.`,
    tech: "Bad day: historical simulation in the scenario kernel (WebAssembly); bonds via SHY or IEF daily returns from /api/scenarios, daily rebalanced." });

  if (top && assets.length > 1) {
    const rows = [...assets].sort((a, b) => b.risk_contribution - a.risk_contribution).slice(0, 8);
    const gap = top.risk_contribution - top.weight;
    cards.push({ key: "where", title: gap > 0.05 ? `${top.ticker} carries more than its share` : "The risk is spread evenly",
      number: null,
      text: gap > 0.05
        ? html`<b>${top.ticker}</b> is ${pct(top.weight, 0)} of the money but ${pct(top.risk_contribution, 0)} of the day-to-day swings. Holdings that move a lot, or together, take a bigger share of the risk than of the money.`
        : html`Each holding's share of the swings is close to its share of the money: no single position dominates.`,
      picture: html`<${ContributionBars} assets=${rows} />`, terms: ["risk_share", "diversification"],
      share: { kind: "rows", rows: rows.slice(0, 6).map((a) => ({ k: a.ticker, v: a.risk_contribution, bad: a.risk_contribution - a.weight > 0.05, label: `${pct(a.weight, 0)} of money → ${pct(a.risk_contribution, 0)} of risk` })) },
      how: "A holding's share of the risk depends on how much it swings and how much it swings together with the others. Two holdings that fall on the same days add up to more risk than either alone.",
      tech: `Euler risk contributions to portfolio volatility (w_i · (Σw)_i / w'Σw); top: ${top.ticker} ${pct(top.risk_contribution, 1)} of risk on ${pct(top.weight, 1)} of value.` });
  }

  //Phase 34: the forces behind the swings
  const fr = r.risk.factors;
  if (fr && fr.factors && fr.factors.length) {
    const mkt = fr.factors.find((f) => f.factor === "market");
    const tilts = fr.factors.filter((f) => f.factor !== "market" && Math.abs(f.share) >= 0.03).sort((a, b) => b.share - a.share);
    const top = [...fr.factors].sort((a, b) => b.share - a.share)[0];
    const carrier = (fk) => {
      const xs = fr.assets.map((a, i) => ({ t: a.asset, x: a.beta[fk] * (r.input.weights[i] || 0) })).sort((a, b) => Math.abs(b.x) - Math.abs(a.x));
      return xs.length ? xs[0].t : null;
    };
    const tilt = tilts[0];
    cards.push({ key: "drivers", title: top.share > fr.specific_share ? `Mostly ${top.label}` : "Mostly your own picks",
      number: Math.max(top.share, fr.specific_share), numberFormat: (x) => pct(x, 0),
      numberNote: top.share > fr.specific_share ? `of the swings come from ${top.label}` : "of the swings are specific to these holdings",
      text: html`${mkt ? html`When the stock market moves 10%, this portfolio tends to move about <b>${pct(Math.abs(mkt.beta) * 0.1, 0)}</b> ${mkt.beta >= 0 ? "the same way" : "the other way"}. ` : null}${tilt ? (tilt.share > 0
        ? html`It also leans on <b>${tilt.label}</b> (${pct(tilt.share, 0)} of the swings${carrier(tilt.factor) ? html`, mostly through ${carrier(tilt.factor)}` : null}). `
        : html`Its tilt towards <b>${tilt.label}</b>${carrier(tilt.factor) ? html` (mostly ${carrier(tilt.factor)})` : null} offsets about ${pct(-tilt.share, 0)} of the swings, because those tend to hold up when the rest falls. `) : null}${pct(fr.specific_share, 0)} is down to the holdings themselves: news about one company, not the market.`,
      picture: html`<${FactorBars} fr=${fr} />`, terms: ["factor", "beta"],
      how: `We took the last ${fr.days.toLocaleString()} days. Each day, we set the portfolio's move next to the moves of ten yardsticks. Some are broad, like the stock market, gold or interest rates. Others are kinds of stocks, like tech or banks. We see how closely the portfolio follows each one. That, and how much each one swings, gives its share of the risk.`,
      tech: `OLS on ${fr.factors.length} ETF factors (market SPY, small IWM−SPY, rates IEF, credit HYG−IEF, abroad EFA−SPY, gold GLD, sector spreads vs SPY), ${fr.days} days, R² ${num(fr.r2, 2)}; sequential split (each factor orthogonalized on the ones before it, market first; shares β_k² var(g_k) + residual variance, exact; market β = one-factor β).` });
  }

  //Phase 35: do the holdings fall together?
  const dep = r.risk.dependence;
  if (dep && dep.avg && assets.length > 1) {
    const lam = dep.avg.lambda_05, up = dep.avg.corr_stress - dep.avg.corr_calm;
    cards.push({ key: "together", title: up > 0.05 ? "When markets get rough, your holdings move together more" : "Your holdings stay about as linked when markets get rough",
      number: lam, numberFormat: (x) => pct(x, 0), numberNote: "of their worst days land on the same day (chance alone: 5%)",
      text: html`Spreading money around helps because holdings rarely all fall at once. On calm days their average link is <b>${num(dep.avg.corr_calm, 2)}</b>; on rough days it is <b>${num(dep.avg.corr_stress, 2)}</b>${up > 0.05 ? html`, so the protection from spreading out is weakest exactly when you need it` : null}. When one holding has one of its worst 1-in-20 days, another has one too ${pct(lam, 0)} of the time.`,
      picture: html`<${LinkNetwork} dep=${dep} assets=${assets} />`, terms: ["tail_dependence", "correlation"],
      how: "We split the days by how rough the three weeks before them were. On the calmest half and on the roughest fifth, we measured how closely each pair of holdings moved together. Separately, we ranked each holding's days from worst to best and counted how often two holdings had a worst-5% day on the same day.",
      tech: `Pearson correlation on calm days (past-21-day portfolio volatility ≤ median, ${dep.calm_days} days) and turbulent days (≥ 80th percentile, ${dep.stress_days} days); empirical lower-tail dependence C_n(q,q)/q at q = 5% (${num(lam, 2)}) and 10% (${num(dep.avg.lambda_10, 2)}); Kendall τ ${num(dep.avg.tau, 2)}; |w_i w_j|-weighted.` });
  }

  //Phase 31: drag the mix and watch the bad day move, computed on this device
  if (assets.length > 1 && r.input.weights.every((w) => w >= 0)) {
    cards.push({ key: "try", title: "Try a different mix", number: null,
      text: html`Drag a slider to put more or less money into a holding; the others make room. The bad day is worked out again from the same ${nDays.toLocaleString()} past days as you drag, so you can see which holdings drive it.`,
      picture: html`<${WhatIf} r=${r} caution=${caution} detail=${detail} onTry=${onTry} />`, terms: ["var", "risk_share"],
      how: `Every time you move a slider we replay all ${nDays.toLocaleString()} past days with the new mix, sort the losses, and read off the line. It runs on your own device, so it keeps up with your finger. It uses only the past days themselves (one of the ${nModels} methods), so its number can differ a little from the combined estimate.`,
      tech: "Historical-simulation VaR/ES and Euler ES contributions from the scenario kernel (cpp/include/qre/kernel/scenario.hpp), compiled to WebAssembly; returns from /api/scenarios." });
  }

  if (opt && opt.suggested && opt.current && opt.suggested.vol < opt.current.vol * 0.97) {
    const cut = 1 - opt.suggested.vol / opt.current.vol;
    cards.push({ key: "calmer", title: "A calmer mix of the same holdings", number: cut, numberClass: "pos", numberFormat: (x) => "−" + pct(x, 0) + " swings",
      numberNote: `${pct(opt.current.vol, 0)} → ${pct(opt.suggested.vol, 0)} a year`,
      text: html`Keeping the same holdings but changing how much goes into each would have made the portfolio ${pct(cut, 0)} less jumpy over the last ${Math.round(opt.window_days / 252)} years. This is the lowest-swing mix, not advice: it says nothing about returns.`,
      picture: html`<${Bars} unit="pct" rows=${opt.tickers.map((t, i) => ({ k: `${t}: ${pct(opt.current.weights[i], 0)} →`, v: opt.suggested.weights[i] }))} />`,
      terms: ["min_variance", "volatility"], apply: { tickers: opt.tickers, weights: opt.suggested.weights },
      how: "We tried every way to split the money between the same holdings. No borrowing, and no betting on a fall. Then we kept the split whose daily ups and downs would have been smallest.",
      tech: `Long-only minimum variance on ${opt.window_days} days (Ledoit-Wolf covariance); volatility ${pct(opt.current.vol, 1)} → ${pct(opt.suggested.vol, 1)}.` });
  }
  //"Just the gist": the four cards that matter most
  return detail === "gist" ? cards.filter((k) => ["bad", "weather", "crisis", "ride", "comfort", "calmer"].includes(k.key)) : cards;
}


// ------------------------------------------------------------------ Phase 38: share a card
// A card becomes a 1200 x 630 picture (the size link previews use), drawn on a canvas from the card's own numbers,
// so it needs no screenshot library and works under the page's Content-Security-Policy. Amounts are hidden by
// default: the picture shows the share of the portfolio instead of dollars unless the visitor turns them on.
const SHARE_W = 1200, SHARE_H = 630;
const SHARE_INK = { bg: "#ffffff", ink: "#14181f", muted: "#5b6472", bad: "#c0322b", good: "#1d7a3e", soft: "#eef1f5", accent: "#2457d6", line: "#d9dee6" };
function wrapText(ctx, text, maxW) {
  const words = String(text).split(/\s+/), lines = [];
  let line = "";
  for (const w of words) {
    const t = line ? line + " " + w : w;
    if (ctx.measureText(t).width > maxW && line) { lines.push(line); line = w; } else line = t;
  }
  if (line) lines.push(line);
  return lines;
}
// plain text of a card's htm sentence, for the picture
function plainText(node) {
  if (node == null || node === false) return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(plainText).join("");
  if (node.props) return plainText(node.props.children);
  return "";
}
function shareNumber(card, value, showMoney) {
  if (card.number == null) return null;
  if (card.numberFormat) return { text: card.numberFormat(card.number), note: card.numberNote };
  const note = String(card.numberNote || "");
  return showMoney ? { text: money(card.number), note }
    : { text: pct(card.number / value, 1), note: note.includes("$") ? "of the portfolio" : `of the portfolio · ${note}` };
}
function drawShare(canvas, { card, pick, value, showMoney, dates }) {
  const C = SHARE_INK, ctx = canvas.getContext("2d");
  canvas.width = SHARE_W; canvas.height = SHARE_H;
  const font = (w, px) => `${w} ${px}px Inter, "Segoe UI", system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, SHARE_W, SHARE_H);
  ctx.fillStyle = C.accent; ctx.fillRect(0, 0, SHARE_W, 10);
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = C.accent; ctx.font = font(700, 26); ctx.fillText("qre · Portfolio risk", 64, 66);
  ctx.fillStyle = C.muted; ctx.font = font(500, 24);
  const who = `${pick.name}${showMoney ? " · " + money(value) : ""}`;
  ctx.fillText(who, SHARE_W - 64 - ctx.measureText(who).width, 66);
  ctx.fillStyle = C.ink; ctx.font = font(700, 52);
  let y = 140;
  for (const l of wrapText(ctx, card.title, SHARE_W - 128).slice(0, 2)) { ctx.fillText(l, 64, y); y += 62; }
  const n = shareNumber(card, value, showMoney);
  const chart = card.share;
  const textW = chart ? 560 : SHARE_W - 128;
  if (n) {
    ctx.fillStyle = card.numberClass === "neg" ? C.bad : card.numberClass === "pos" ? C.good : C.ink;
    ctx.font = font(800, 96); ctx.fillText(n.text, 64, y + 70); y += 100;
    ctx.fillStyle = C.muted; ctx.font = font(500, 26);
    for (const l of wrapText(ctx, n.note || "", textW).slice(0, 2)) { ctx.fillText(l, 64, y + 10); y += 34; }
    y += 10;
  }
  let words = plainText(card.text).replace(/\s+/g, " ").trim();
  //without amounts, every dollar figure in the sentence becomes its share of the portfolio
  if (!showMoney) words = words.replace(/\$([\d,]+(\.\d+)?)/g, (_, d) => `${pct(Number(d.replace(/,/g, "")) / value, 1)} of the portfolio`);
  ctx.fillStyle = C.ink; ctx.font = font(400, 25);
  const room = Math.max(1, Math.floor((SHARE_H - 90 - y) / 34));
  const lines = wrapText(ctx, words, textW);
  lines.slice(0, room).forEach((l, i) => ctx.fillText(i === room - 1 && lines.length > room ? l.replace(/\s*\S*$/, " …") : l, 64, y + 20 + i * 34));
  if (chart) drawShareChart(ctx, chart, { x: 680, y: n ? 200 : 170, w: 456, h: 300 });
  ctx.fillStyle = C.line; ctx.fillRect(64, SHARE_H - 70, SHARE_W - 128, 2);
  ctx.fillStyle = C.muted; ctx.font = font(500, 21);
  ctx.fillText(`Estimates from daily prices${dates ? ` ${dates[0]} to ${dates[1]}` : ""}. Not investment advice.`, 64, SHARE_H - 32);
  const site = location.host || "qre";
  ctx.fillText(site, SHARE_W - 64 - ctx.measureText(site).width, SHARE_H - 32);
}
function drawShareChart(ctx, ch, box) {
  const C = SHARE_INK;
  ctx.fillStyle = C.soft; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(box.x - 20, box.y - 20, box.w + 40, box.h + 40, 18) : ctx.rect(box.x - 20, box.y - 20, box.w + 40, box.h + 40); ctx.fill();
  if (ch.kind === "hist") {
    const r = ch.returns, lo = Math.min(...r), hi = Math.max(...r), nb = 48, counts = new Array(nb).fill(0);
    for (const x of r) counts[Math.min(nb - 1, Math.floor((x - lo) / (hi - lo) * nb))]++;
    const top = Math.max(...counts), bw = box.w / nb;
    //losses on the right, as on the card
    counts.forEach((c, i) => {
      const ret = lo + (i + 0.5) * (hi - lo) / nb;
      ctx.fillStyle = -ret >= ch.cut ? C.bad : C.muted;
      const h = (box.h - 20) * c / top;
      ctx.fillRect(box.x + (box.w - (i + 1) * bw), box.y + box.h - h, bw - 2, h);
    });
    const cx = box.x + box.w - ((-ch.cut - lo) / (hi - lo)) * box.w;
    ctx.strokeStyle = C.bad; ctx.lineWidth = 3; ctx.setLineDash([8, 6]); ctx.beginPath(); ctx.moveTo(cx, box.y); ctx.lineTo(cx, box.y + box.h); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = C.muted; ctx.font = `500 18px system-ui, sans-serif`; ctx.fillText("gains", box.x, box.y + box.h + 6 + 12); const t = "losses"; ctx.fillText(t, box.x + box.w - ctx.measureText(t).width, box.y + box.h + 18);
  } else if (ch.kind === "rows") {
    const rows = ch.rows.slice(0, 6), max = Math.max(...rows.map((r) => Math.abs(r.v)), 1e-9), rh = box.h / rows.length;
    rows.forEach((r, i) => {
      const y = box.y + i * rh;
      ctx.fillStyle = C.ink; ctx.font = `600 20px system-ui, sans-serif`;
      ctx.fillText(r.k.length > 24 ? r.k.slice(0, 23) + "…" : r.k, box.x, y + 22);
      ctx.fillStyle = C.muted; ctx.font = `600 18px system-ui, sans-serif`;
      const lab = r.label || pct(r.v, 0); ctx.fillText(lab, box.x + box.w - ctx.measureText(lab).width, y + 22);
      ctx.fillStyle = r.bad ? C.bad : C.accent;
      ctx.fillRect(box.x, y + 30, box.w * Math.abs(r.v) / max, 12);
    });
  } else if (ch.kind === "holds") {
    const rows = ch.holds, rh = box.h / rows.length;
    rows.forEach((h, i) => {
      const y = box.y + i * rh;
      ctx.fillStyle = C.ink; ctx.font = `600 20px system-ui, sans-serif`; ctx.fillText(h.label, box.x, y + 22);
      const lab = `${pct(h.down_share, 0)} down`; ctx.fillStyle = C.bad; ctx.fillText(lab, box.x + box.w - ctx.measureText(lab).width, y + 22);
      ctx.fillStyle = C.bad; ctx.fillRect(box.x, y + 34, box.w * h.down_share, 16);
      ctx.fillStyle = C.good; ctx.fillRect(box.x + box.w * h.down_share, y + 34, box.w * (1 - h.down_share), 16);
    });
  }
}
// The link that reopens the same story: the holdings, the caution and the card; the amount only if shown
const b64url = (s) => btoa(unescape(encodeURIComponent(s))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const unb64url = (s) => decodeURIComponent(escape(atob(s.replace(/-/g, "+").replace(/_/g, "/"))));
function storyLink({ pick, plan, card, showMoney }) {
  const body = { n: pick.name, h: pick.holdings.map((h) => [h.ticker, h.weight]), c: plan.caution, k: card ? card.key : undefined };
  if (showMoney) body.v = Number(plan.value);
  return `${location.origin}${location.pathname}?story=${b64url(JSON.stringify(body))}`;
}
function readStoryLink(search) {
  try {
    const raw = new URLSearchParams(search).get("story");
    if (!raw) return null;
    const b = JSON.parse(unb64url(raw));
    if (!b || !Array.isArray(b.h) || !b.h.length || b.h.length > 25) return null;
    const holdings = b.h.filter((x) => Array.isArray(x) && typeof x[0] === "string" && /^[A-Za-z0-9.\-^=]{1,15}$/.test(x[0]) && isFinite(Number(x[1])))
      .map(([t, w]) => ({ ticker: t.toUpperCase(), weight: Number(w) }));
    if (!holdings.length) return null;
    return { name: String(b.n || "Shared portfolio").slice(0, 60), holdings, caution: CAUTION[b.c] ? b.c : null,
      value: Number(b.v) > 0 ? Number(b.v) : null, card: typeof b.k === "string" ? b.k.slice(0, 20) : null };
  } catch (e) { return null; }
}

function ShareSheet({ card, pick, plan, r, onClose }) {
  const [showMoney, setShowMoney] = useState(false);
  const [img, setImg] = useState(null);
  const [note, setNote] = useState("");
  const canvas = useRef(null);
  useEffect(() => {
    const c = canvas.current || (canvas.current = document.createElement("canvas"));
    drawShare(c, { card, pick, value: r.input.value, showMoney, dates: [r.data.start, r.data.end] });
    setImg(c.toDataURL("image/png"));
  }, [showMoney, card.key]);
  const link = storyLink({ pick, plan, card, showMoney });
  const file = `qre-${card.key}.png`;
  const blob = () => new Promise((res) => canvas.current.toBlob(res, "image/png"));
  const canShareFiles = typeof navigator !== "undefined" && navigator.canShare && typeof File === "function"
    && navigator.canShare({ files: [new File([""], file, { type: "image/png" })] });
  const share = async () => {
    try {
      const f = new File([await blob()], file, { type: "image/png" });
      await navigator.share({ files: [f], title: card.title, text: `${card.title}: ${pick.name}`, url: link });
      setNote("Shared.");
    } catch (e) { if (e && e.name !== "AbortError") setNote("Sharing didn't work here; download the picture instead."); }
  };
  const copy = async () => {
    try { await navigator.clipboard.writeText(link); setNote("Link copied."); }
    catch (e) { setNote("Copying is blocked here; select the link below and copy it."); }
  };
  return html`<${Modal} label="Share this card" onClose=${onClose}>
    <div class="share">
      ${img ? html`<img class="shareimg" src=${img} alt=${`Picture of the card "${card.title}"${showMoney ? "" : ", amounts hidden"}`} />` : null}
      <label class="check"><input type="checkbox" checked=${showMoney} onChange=${(e) => setShowMoney(e.target.checked)} /> Show my dollar amounts</label>
      <p class="caption">${showMoney ? "The picture and the link include how much you invested." : "Amounts are hidden: the picture shows shares of the portfolio, and the link leaves the amount out."}</p>
      <div class="sharebtns">
        ${canShareFiles ? html`<button type="button" class="run" onClick=${share}>Share…</button>` : null}
        <a class=${canShareFiles ? "secondary btnlink" : "run btnlink"} href=${img || "#"} download=${file}>Download the picture</a>
        <button type="button" class="secondary" onClick=${copy}>Copy a link to this story</button>
      </div>
      <input class="sharelink" readOnly value=${link} aria-label="Link to this story" onFocus=${(e) => e.target.select()} />
      <p class="caption">The link opens the same story for these holdings${showMoney ? " and this amount" : ""}, worked out again from the newest prices. It includes the holdings and their weights.</p>
      <p class="caption" role="status">${note}</p>
    </div>
  <//>`;
}

function StoryCard({ card, detail, onShare, on = true, lazy = false }) {
  const n = useCountUp(card.number);
  const fmt = card.numberFormat || ((x) => money(x));
  return html`<article class=${"card tw-transition-[border-color] tw-duration-300 tw-ease-calm hover:tw-border-amber/40" + (on ? " on" : "")}>
    <h2>${card.title}</h2>
    ${card.number != null ? html`<div class="big"><span class=${card.numberClass || ""}>${fmt(n)}</span><small>${card.numberNote}</small></div>` : null}
    <p class="story-text">${card.text}</p>
    <div class="picture">${lazy ? html`<div class="tw-h-40" aria-hidden="true"></div>` : card.picture}</div>
    ${detail !== "gist" && card.how ? html`<${HowPanel} card=${card} detail=${detail} />` : null}
    ${detail === "all" && card.tech ? html`<p class="tech">${card.tech}</p>` : null}
    <div class="cardfoot"><${Explain} terms=${card.terms} />
      ${onShare ? html`<button type="button" class="link sharebtn" onClick=${() => onShare(card)}>Share this card</button>` : null}</div>
  </article>`;
}

//Phase 38: a swipe that follows the finger. Touches that start on a slider, button, link or form field are theirs,
//not the story's (before, dragging a slider on a phone could also turn the card).
const SWIPE_SKIP = "input, select, textarea, button, a, label, [role=slider], .play, .cm-chart, svg.net";
function useSwipe(next, back, canNext, canBack) {
  const st = useRef(null);
  const [dx, setDx] = useState(0);
  const onPointerDown = (e) => {
    if (e.pointerType !== "touch" || (e.target.closest && e.target.closest(SWIPE_SKIP))) return;
    st.current = { x: e.clientX, y: e.clientY, id: e.pointerId, axis: null };
  };
  const onPointerMove = (e) => {
    const s = st.current;
    if (!s || e.pointerId !== s.id) return;
    const ddx = e.clientX - s.x, ddy = e.clientY - s.y;
    if (!s.axis && Math.hypot(ddx, ddy) > 10) s.axis = Math.abs(ddx) > Math.abs(ddy) * 1.2 ? "x" : "y";
    if (s.axis !== "x") return;
    //resist at the ends
    const edge = (ddx < 0 && !canNext) || (ddx > 0 && !canBack);
    setDx(edge ? ddx / 4 : ddx);
  };
  const end = (e) => {
    const s = st.current;
    st.current = null;
    if (!s || (e && e.pointerId !== s.id)) return;
    const d = e ? e.clientX - s.x : 0;
    setDx(0);
    if (s.axis === "x" && Math.abs(d) > 60) (d < 0 ? (canNext && next()) : (canBack && back()));
  };
  return { dx, handlers: { onPointerDown, onPointerMove, onPointerUp: end, onPointerCancel: () => { st.current = null; setDx(0); } } };
}

const chapter = (k) => String(k + 1).padStart(2, "0");

function Story({ pick, plan, r, extras, detail, onDone, onRestart, onApply, onChangePlan, startAt }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(plan);
  const onTry = (a) => onApply({ ...a, label: "your mix" });
  const cards = useMemo(() => (r ? buildCards({ r, stress: extras.stress, opt: extras.opt, caution: plan.caution, detail, onTry }) : []), [r, extras, detail]);
  const [i, setI] = useState(() => Math.max(0, startAt ? cards.findIndex((c) => c.key === startAt) : 0));
  useEffect(() => { setI((k) => Math.min(k, cards.length)); }, [cards.length]);
  const [sharing, setSharing] = useState(null);
  const total = cards.length + 1;                   // the last card is the ending
  //Desktop: the story is one scroll of numbered chapters, the card in the middle of the screen in focus. Phones keep
  //one card at a time with the swipe (Phase 38).
  const wide = useMedia("(min-width: 961px)");
  const items = useRef([]);
  const [near, setNear] = useState(() => new Set([0, 1, 2]));
  const held = useRef(0);                         //while a step scrolls the page, the step decides the focus, not the scroll
  const goTo = (k) => {
    const t = Math.max(0, Math.min(total - 1, k));
    held.current = Date.now() + (reduceMotion() ? 250 : 900);
    setI(t);
    setNear((s) => (s.has(t) ? s : new Set([...s, t])));
    if (wide && items.current[t]) items.current[t].scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "center" });
  };
  const next = () => (wide ? goTo(i + 1) : setI((k) => Math.min(total - 1, k + 1)));
  const back = () => (wide ? goTo(i - 1) : setI((k) => Math.max(0, k - 1)));
  useEffect(() => {
    const key = (e) => { if (e.target.closest && e.target.closest("input, select, textarea")) return;
      if (e.key === "ArrowRight" || (wide && e.key === "ArrowDown" && e.altKey)) { e.preventDefault(); next(); }
      else if (e.key === "ArrowLeft" || (wide && e.key === "ArrowUp" && e.altKey)) { e.preventDefault(); back(); } };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [total, i, wide]);
  //the chapter crossing the middle of the screen is the active one; pictures are drawn as they come near
  useEffect(() => {
    if (!wide || typeof IntersectionObserver !== "function") return undefined;
    const at = (el) => Number(el.dataset.k);
    const focus = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting && Date.now() > held.current) setI(at(e.target)); }), { rootMargin: "-45% 0px -50% 0px" });
    const soon = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) setNear((s) => (s.has(at(e.target)) ? s : new Set([...s, at(e.target)]))); }), { rootMargin: "900px 0px" });
    items.current.forEach((el) => { if (el) { focus.observe(el); soon.observe(el); } });
    return () => { focus.disconnect(); soon.disconnect(); };
  }, [wide, total]);
  useEffect(() => { if (wide && startAt && i > 0) setTimeout(() => goTo(i), 50); }, [wide]);
  const swipe = useSwipe(next, back, i < total - 1, i > 0);
  const heading = useRef(null);
  useEffect(() => { if (!wide && heading.current) heading.current.focus(); }, [i, wide]);
  const card = cards[i];
  const ending = (on) => html`<article class=${"card end tw-transition-[border-color] tw-duration-300 tw-ease-calm hover:tw-border-amber/40" + (on ? " on" : "")}>
    <h2>That's the story</h2>
    <p class="story-text">Everything here, and more, is in the full view: every model's figures, ten crises and your own what-ifs, options, other ways to weight the holdings, and a live market simulation.</p>
    <div class="endbtns">
      <button type="button" class="run" onClick=${onDone}>Explore everything →</button>
      ${cards.find((c) => c.apply) ? html`<button type="button" class="secondary" onClick=${() => onApply(cards.find((c) => c.apply).apply)}>Retell it with the calmer mix</button>` : null}
      <button type="button" class="secondary" onClick=${onRestart}>Try another portfolio</button>
      <button type="button" class="secondary" onClick=${() => goTo(0)}>Start the story again</button>
    </div>
    <${WatchButton} pick=${pick} plan=${plan} r=${r} />
    <button type="button" class="link sharebtn" onClick=${() => setSharing({ key: "bad", ...cards[0] })}>Share this story</button>
    <p class="caption">From daily prices ${r.data.start} to ${r.data.end}. Past patterns can break: these are estimates, not predictions or investment advice.</p>
  </article>`;
  return html`<section class=${"flow story" + (wide ? " story-scroll" : "")} aria-roledescription="story" aria-label=${`Risk story for ${pick.name}`} ...${wide ? {} : swipe.handlers}>
    <div class="storybar">
      <button type="button" class="link storyplan" aria-expanded=${editing} onClick=${() => { setDraft(plan); setEditing(!editing); }}>
        ${pick.name} · ${money(r.input.value)} · ${CAUTION[plan.caution].label} <span aria-hidden="true">✎</span><span class="sr">change</span></button>
      <div class="dots" role="tablist" aria-label="Story progress">${Array.from({ length: total }, (_, k) => html`<button key=${k} type="button" role="tab"
        aria-selected=${k === i} aria-label=${k < cards.length ? cards[k].title : "What next"} class=${"dot" + (k === i ? " on" : k < i ? " seen" : "")} onClick=${() => goTo(k)}></button>`)}</div>
      ${wide ? html`<span class="tw-font-mono tw-text-xs tw-tracking-widest tw-text-muted" aria-hidden="true">${chapter(i)} / ${chapter(total - 1)}</span>` : null}
      <button type="button" class="link" onClick=${onDone}>Skip to all the details</button>
    </div>
    ${editing ? html`<div class="planedit" role="region" aria-label="Change the amount or caution">
      <${TwoQuestions} plan=${draft} setPlan=${setDraft} compact=${true} idp="e" />
      <div class="flownav"><button type="button" class="secondary" onClick=${() => setEditing(false)}>Cancel</button>
        <button type="button" class="run" disabled=${!(Number(draft.value) > 0)} onClick=${() => { setEditing(false); onChangePlan(draft); }}>Update the story</button></div>
    </div>` : null}
    ${wide ? html`<ol class="chapters tw-relative tw-m-0 tw-list-none tw-p-0 tw-pl-20">
        <div aria-hidden="true" class="tw-absolute tw-left-[27px] tw-top-6 tw-bottom-6 tw-w-px tw-bg-ink/10">
          <div class="tw--ml-[0.5px] tw-w-[2px] tw-bg-amber tw-transition-[height] tw-duration-700 tw-ease-calm" style=${{ height: `${(100 * i) / Math.max(1, total - 1)}%` }}></div>
        </div>
        ${Array.from({ length: total }, (_, k) => { const on = k === i; return html`<li key=${k} data-k=${k} ref=${(el) => { items.current[k] = el; }}
            class="tw-relative tw-pb-12" aria-current=${on ? "step" : null}>
          <span aria-hidden="true" class=${"tw-absolute tw--left-20 tw-top-7 tw-flex tw-h-14 tw-w-14 tw-items-center tw-justify-center tw-rounded-full tw-border tw-border-solid tw-font-mono tw-text-xs tw-tracking-widest tw-transition-colors tw-duration-500 tw-ease-calm "
            + (on ? "tw-border-amber tw-bg-slate tw-text-amber" : k < i ? "tw-border-ink/20 tw-bg-obsidian tw-text-ink/70" : "tw-border-ink/10 tw-bg-obsidian tw-text-muted")}>${chapter(k)}</span>
          <div class=${"tw-transition-opacity tw-duration-500 tw-ease-calm " + (on ? "tw-opacity-100" : "tw-opacity-80 hover:tw-opacity-100")}>
            ${k < cards.length ? html`<${StoryCard} card=${cards[k]} detail=${detail} onShare=${setSharing} on=${on} lazy=${!near.has(k)} />` : ending(on)}
          </div>
        </li>`; })}
      </ol>`
    : html`<div class=${"cardwrap" + (swipe.dx ? " dragging" : "")} key=${i} ref=${heading} tabIndex="-1" aria-live="polite"
        style=${swipe.dx ? { transform: `translateX(${swipe.dx}px) rotate(${swipe.dx / 60}deg)`, opacity: Math.max(0.4, 1 - Math.abs(swipe.dx) / 600) } : null}>
        ${card ? html`<${StoryCard} card=${card} detail=${detail} onShare=${setSharing} />` : ending(true)}
      </div>
      <div class="flownav">
        <button type="button" class="secondary" disabled=${i === 0} onClick=${back}>← Back</button>
        <span class="caption" style=${{ margin: 0 }}>${i + 1} of ${total}</span>
        ${i < total - 1 ? html`<button type="button" class="run" onClick=${next}>Next →</button>` : html`<span></span>`}
      </div>`}
    ${sharing ? html`<${ShareSheet} card=${sharing} pick=${pick} plan=${plan} r=${r} onClose=${() => setSharing(null)} />` : null}
  </section>`;
}

// While the numbers are computed: what is happening, step by step
function Working({ pick, phase, error, onBack }) {
  const steps = ["Loading prices and running the risk models", "Replaying past crises", "Looking for a calmer mix"];
  return html`<section class="flow working" aria-live="polite">
    <p class="eyebrow">${pick.name}</p>
    <h2>${error ? "Something went wrong" : "Working it out…"}</h2>
    ${error ? html`<div class="error" role="alert">${error}</div><div class="flownav"><button type="button" class="secondary" onClick=${onBack}>← Change the portfolio</button><span></span></div>`
      : html`<ol class="steps">${steps.map((s, k) => html`<li key=${k} class=${k < phase ? "done" : k === phase ? "now" : ""}>${k < phase ? "✓" : k === phase ? html`<span class="spinner"></span>` : "·"} ${s}</li>`)}</ol>`}
  </section>`;
}

function App() {
  const [status, setStatus] = useState(null);
  const [examples, setExamples] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [settings, setSettingsState] = useState(loadSettings);
  const setSettings = (s) => { setSettingsState(s); store.set("qre-settings", JSON.stringify(s)); };
  useEffect(() => applyLook(settings), [settings.theme, settings.motion]);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [scoreOpen, setScoreOpen] = useState(false);
  //the full view keeps Phase 24's two modes; "Everything" is its Expert mode
  const mode = settings.detail === "all" ? "expert" : "simple";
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
  // Phase 28: the guided flow. A link to a dashboard tab (#risk, ...) skips it.
  const [stage, setStage] = useState(() => (location.hash.length > 1 && TABS.some(([k]) => "#" + k === location.hash) ? "dashboard" : "welcome"));
  const [pick, setPick] = useState(null);
  const [plan, setPlanState] = useState(() => ({ value: settings.value, caution: settings.caution, years: 3, models: null }));
  //what is chosen in the flow becomes the usual amount and caution next time
  const setPlan = (p) => { setPlanState(p); if (Number(p.value) > 0 && (p.value !== settings.value || p.caution !== settings.caution)) setSettings({ ...settings, value: Number(p.value), caution: p.caution }); };
  const [last, setLast] = useState(loadLast);
  const planNow = useRef(plan);
  planNow.current = plan;
  const [sample, setSample] = useState(null);
  const [flow, setFlow] = useState({ phase: 0, error: null, extras: {} });
  const [initial, setInitial] = useState(null);         // the dashboard form starts from what the story showed
  const go = (s) => { setStage(s); window.scrollTo(0, 0); };
  const tell = async (p, planOverride, keepStart) => {
    if (!keepStart) setStartAt(null);
    const plan = planOverride ? { ...planOverride, models: null } : planNow.current;
    go("working");
    setFlow({ phase: 0, error: null, extras: {} });
    const req = { holdings: p.holdings, source: p.source, years: Number(plan.years) || 3, value: Number(plan.value),
      confidence: FLOW_CONFIDENCE, models: plan.models || (status ? status.default_models : "fast"), combination: "equal" };
    try {
      const res = await post(req);
      lastReq.current = req;
      const remembered = { pick: { name: p.name, source: p.source, holdings: p.holdings }, plan: { value: Number(plan.value), caution: plan.caution, years: plan.years } };
      store.set("qre-last", JSON.stringify(remembered));
      setLast(remembered);
      setResult(res); setError(null);
      setInitial({ ...req, at: Date.now() });
      setFlow((f) => ({ ...f, phase: 1 }));
      // crises and a calmer mix are extras: a card is left out if its request fails
      const std = { ...res.input, value: 100000 };       // the demo stores these for its standard amount
      const stressP = fetch("/api/stress", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(stressBody(std, DEFAULT_SHOCKS, 10, 20)) })
        .then((x) => readJson(x, "")).catch(() => null);
      const longOnly = res.input.weights.length > 1 && res.input.weights.every((w) => w > 0);
      const stressRes = await stressP;
      setFlow((f) => ({ ...f, phase: 2 }));
      const optRes = !longOnly ? null : await fetch("/api/optimize", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ holdings: res.input.tickers.map((t, i) => ({ ticker: t, weight: res.input.weights[i] })), source: res.input.source,
          years: res.input.years, method: "min_variance", min_weight: 0, max_weight: 1, gamma: 5 }) }).then((x) => readJson(x, "")).catch(() => null);
      setFlow({ phase: 3, error: null, extras: { stress: stressRes, opt: optRes } });
      go("story");
    } catch (e) { setFlow((f) => ({ ...f, error: e.message })); }
  };
  //Phase 38: a shared link (?story=...) opens that story straight away, at the shared card
  const [startAt, setStartAt] = useState(null);
  //the story's own look (obsidian, amber, editorial type), on whatever theme the rest of the app uses
  useEffect(() => { const root = document.documentElement; if (stage === "story") root.dataset.look = "story"; else delete root.dataset.look;
    return () => { delete root.dataset.look; }; }, [stage]);
  const shared = useRef(readStoryLink(location.search));
  useEffect(() => {
    const sh = shared.current;
    if (!sh || !status) return;
    shared.current = null;
    history.replaceState(null, "", location.pathname);
    const p = { name: sh.name, source: status.demo ? "stored" : "yahoo", holdings: sh.holdings };
    const np = { ...plan, caution: sh.caution || plan.caution, value: sh.value || plan.value };
    setPlanState(np); setPick(p); setStartAt(sh.card); tell(p, np, true);
  }, [status]);
  const [saved, setSaved] = useState(null);
  //the landing's preview: the first preset, which the demo has already computed
  useEffect(() => {
    if (!demo || !examples.length || sample) return;
    const ex = examples[0];
    post({ holdings: ex.holdings, source: ex.source, years: 3, value: 100000, confidence: FLOW_CONFIDENCE, models: "all", combination: "equal" })
      .then((res) => fetch("/api/stress", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(stressBody(res.input, DEFAULT_SHOCKS, 10, 20)) })
        .then((x) => readJson(x, "")).catch(() => null).then((st) => setSample(samplePreview(ex.name, res, st))))
      .catch(() => {});
  }, [demo, examples.length]);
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
  useEffect(() => { if (me) api("GET", "/api/portfolios").then((x) => setSaved(x.portfolios)).catch(() => {}); else setSaved(null); }, [me]);
  const acct = useMemo(() => ({ me, enabled: acctOn, status: status && status.accounts, demo: !!demo }), [me, acctOn, status, demo]);
  return html`<${Gloss.Provider} value=${gloss}><${Account.Provider} value=${acct}><div>
    <header>
      <h1><a href="#" class="brand" onClick=${(e) => { e.preventDefault(); go("welcome"); }}>qre · Portfolio risk</a></h1><span class="sub">How much a portfolio could lose, and why</span>
      <div class="hright">
        ${stage === "dashboard" ? html`<button type="button" class="secondary small" onClick=${() => go("welcome")}>New portfolio story</button>` : null}
        ${stage === "dashboard" ? null : html`<button type="button" class="link small" onClick=${() => go("dashboard")}>Go to the full view</button>`}
        ${stage !== "dashboard" ? null : html`<div class="modes" role="group" aria-label="Level of detail">
          ${[["more", "Simple"], ["all", "Expert"]].map(([k, n]) => html`<button key=${k} type="button" aria-pressed=${(settings.detail === "all") === (k === "all")} class=${(settings.detail === "all") === (k === "all") ? "on" : ""}
            onClick=${() => setSettings({ ...settings, detail: k === "all" ? "all" : settings.detail === "all" ? "more" : settings.detail })}>${n}</button>`)}
        </div>`}
        <button type="button" class="link small" aria-haspopup="dialog" onClick=${() => setScoreOpen(true)}>Track record</button>
        <button type="button" class="secondary small" aria-haspopup="dialog" onClick=${() => setSettingsOpen(true)}>Settings</button>
        ${stage === "dashboard" ? html`<button type="button" class="secondary small" onClick=${() => setDrawer(true)}>Glossary</button>` : null}
        ${!acctOn ? null : me ? html`<button type="button" class="secondary small" aria-haspopup="dialog" onClick=${() => setAcctDrawer(true)}>${me.username} ▾</button>`
          : html`<button type="button" class="secondary small" onClick=${() => setAuth(true)}>Sign in</button>`}
        ${simple ? null : html`<span class="pill">${status ? status.engine : "connecting…"}</span>`}
      </div>
    </header>
    ${demo ? html`<div class="demobar"><b>Public demo.</b> ${simple ? html`Prices are daily closes, updated each evening (latest ${demo.data_to}). Not investment advice. <a href="https://github.com/shivamsingh-12/risk-engine" target="_blank" rel="noopener">Source on GitHub</a>.`
      : html`Daily closes, updated each trading evening; latest close ${demo.data_to}. Prices do not move during the day. For any ticker, all eight models and live quotes, run it yourself: <a href="https://github.com/shivamsingh-12/risk-engine" target="_blank" rel="noopener">source on GitHub</a>. Not investment advice.`}</div>` : null}
    ${stage === "welcome" ? html`<main class="flowwrap"><${Welcome} examples=${examples} status=${status} savedPortfolios=${saved} sample=${sample} last=${last}
        plan=${plan} setPlan=${setPlan}
        onExample=${() => { const ex = examples[0]; setPick(ex); tell(ex); }}
        onTell=${(p) => { setPick(p); tell(p); }}
        onResume=${() => { setPick(last.pick); setPlanState({ ...plan, ...last.plan }); tell(last.pick, last.plan); }}
        onWatch=${(w) => { setPick(w.pick); setPlanState({ ...plan, ...w.plan }); tell(w.pick, w.plan); }}
        onPick=${(p) => { setPick(p); if (p.value) setPlan({ ...plan, value: p.value }); go("settings"); }} /></main>` : null}
    ${stage === "settings" && pick ? html`<main class="flowwrap"><${Settings} pick=${pick} plan=${plan} setPlan=${setPlan} status=${status}
        onBack=${() => go("welcome")} onGo=${() => tell(pick)} /></main>` : null}
    ${stage === "working" && pick ? html`<main class="flowwrap"><${Working} pick=${pick} phase=${flow.phase} error=${flow.error} onBack=${() => go("welcome")} /></main>` : null}
    ${stage === "story" && pick && result ? html`<main class="flowwrap"><${Story} pick=${pick} plan=${plan} r=${result} extras=${flow.extras} detail=${settings.detail} startAt=${startAt}
        onDone=${() => { go("dashboard"); setTab("overview"); }} onRestart=${() => go("welcome")}
        onChangePlan=${(d) => { const np = { ...plan, value: Number(d.value), caution: d.caution }; setPlan(np); tell(pick, np); }}
        onApply=${(a) => { const p = { ...pick, name: pick.name.replace(/( \((calmer|your) mix\))?$/, ` (${a.label || "calmer mix"})`),
          holdings: a.tickers.map((t, i) => ({ ticker: t, weight: Math.round(10000 * a.weights[i]) / 100 })) }; setPick(p); tell(p); }} /></main>` : null}
    ${stage !== "dashboard" ? null : html`<div class="layout">
      <${PortfolioForm} status=${status} examples=${examples} onRun=${run} busy=${busy} live=${live} setLive=${setLive} apply=${apply}
        simple=${simple} narrow=${narrow} hasResult=${!!result} loadPort=${loadPort} onSignIn=${() => setAuth(true)} initial=${initial} />
      <div class="main" aria-busy=${busy}>
        ${error ? html`<div class="error" role="alert"><b>Couldn't analyze this portfolio:</b> ${error}</div>` : null}
        ${busy && result ? html`<div class="updating" role="status"><span class="spinner"></span>Updating…</div>` : null}
        ${result ? html`<div class=${busy ? "stale" : ""}><${Results} key=${JSON.stringify({ ...result.input, live: undefined })} r=${result} liveRunning=${liveRunning} onApply=${onApply}
            status=${status} simple=${simple} tab=${tab} setTab=${setTab} shownJob=${shownJob} onResult=${setResult} onSignIn=${() => setAuth(true)} /></div>`
          : html`<div class="panel empty">${busy || (demo && !error) ? html`<span class="spinner"></span>${demo ? "Loading the first example…" : "Analyzing…"}`
            : html`Enter holdings and weights, then <b>Analyze risk</b>. The bundled six stocks work offline; any other ticker downloads from Yahoo Finance.`}</div>`}
      </div>
    </div>`}
    ${pop ? html`<${TermPopover} k=${pop.k} anchor=${pop.anchor} onClose=${() => setPop(null)} onAll=${() => { setPop(null); setDrawer(true); }} />` : null}
    ${drawer ? html`<${GlossaryDrawer} onClose=${() => setDrawer(false)} />` : null}
    ${scoreOpen ? html`<${Scoreboard} caution=${plan.caution} onClose=${() => setScoreOpen(false)} />` : null}
    ${settingsOpen ? html`<${SettingsDrawer} settings=${settings} setSettings=${(s) => { setSettings(s); setPlanState((p) => ({ ...p, value: s.value, caution: s.caution })); }}
      onClose=${() => setSettingsOpen(false)}
      onForget=${() => { store.set("qre-settings", "{}"); store.set("qre-last", "null"); store.set("qre-mode", ""); setSettingsState({ ...DEFAULT_SETTINGS }); setLast(null);
        setPlanState((p) => ({ ...p, value: DEFAULT_SETTINGS.value, caution: DEFAULT_SETTINGS.caution })); }} />` : null}
    ${auth ? html`<${AuthModal} onClose=${() => setAuth(false)} onDone=${(u) => { setMe(u); setAuth(false); }} />` : null}
    ${acctDrawer && me ? html`<${AccountDrawer} me=${me} onClose=${() => setAcctDrawer(false)} onLoad=${(p) => setLoadPort({ ...p, at: Date.now() })}
      onShowJob=${(j) => (j.kind === "analysis" && j.status === "done" ? api("GET", "/api/jobs/" + j.id).then((x) => setResult(x.result)).catch((e) => setError(e.message)) : showJob(j))}
      onSignedOut=${() => { setMe(null); setAcctDrawer(false); setShownJob(null); }} />` : null}
  </div><//><//>`;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);
