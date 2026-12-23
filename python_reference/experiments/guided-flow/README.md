**Experiment 33 (Phase 28): Does Telling the Results as a Story Show Less at Once, Without Leaving Anything Out?**

**Objective**  
Phase 24 made the results page readable: a plain-English summary first, tabs, an explanation behind every term, a glossary. It still opened on everything at once, and a newcomer met a page of figures with a glossary beside it. Phase 28 puts a guided flow in front of it: the visitor picks a portfolio (a preset or their own), answers two questions (how much is invested; how cautious to be), and is then told the results one idea per card, each with one figure, one picture and a short paragraph, before the full page. This experiment asks what that changes:
1. How much does a visitor see at once: words, numbers and technical terms per screen?
2. Is the text plainer?
3. Does the story leave out anything the full page's summary says?
4. Does every screen fit a laptop and a phone, and pass an accessibility scanner?
5. How long does the first card take on the free host (0.1 of a CPU core)?

**Methodology**  
The public demo, on one machine with the stored prices to 21 December 2026. A headless Chromium (Playwright) goes through the flow for each of the five presets on a laptop screen (1,440 × 900) and a phone screen (390 × 844), with the default settings (cautious, $100,000), and reads every card; then it opens the full view (the Phase 24 page, Simple mode) for the same result. Animations are switched off (reduced motion) so nothing is measured mid-fade.
- **Per screen:** the words, numbers and technical terms in the visible part of the window. The 35 terms are Experiment 29's (VaR, Expected Shortfall, volatility, breach, Kupiec, GARCH, beta, …). For the full view, the first screen.
- **Plainness:** the Flesch-Kincaid grade of each card's paragraph and of the full view's summary, with syllables counted by vowel groups (an estimate, applied the same way to both).
- **Coverage:** every dollar figure in the full view's plain-English summary (the bad day, its average, the worst crisis, the crisis's loss) searched for in the story's text.
- **Fit and accessibility:** whether the card ends inside the window; axe-core 4.14 with the WCAG 2 A and AA rules, serious and critical problems.
- **Time to the first card:** the demo image under Docker's `--cpus 0.1 --memory 512m` (the free host's limits), from pressing "Show me" to the first card, for each preset at $100,000 and $10,000, and for a portfolio of the visitor's own (MSFT and KO) twice.

`deploy/ui_check.mjs` runs the same flow on desktop and phone in CI on every commit.

**Results**

What one screen shows (means over all screens; story: 39 cards, full view: 5 first screens):

| Device | View | Words | Numbers | Technical terms | Fits one screen | Reading grade | Accessibility problems |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| laptop | story card | 61 (max 74) | 16 (max 24) | 0.3 (max 1) | 39 of 39 | 4.4 | 0 |
| laptop | full view, first screen | 268 (max 287) | 71 (max 76) | 2.2 (max 3) | 0 of 5 | 5.5 | 0 |
| phone | story card | 61 (max 74) | 16 (max 24) | 0.3 (max 1) | 39 of 39 | 4.4 | 0 |
| phone | full view, first screen | 60 (max 62) | 20 (max 22) | 0 | 0 of 5 | 5.5 | 0 |

The two terms that appear on cards are in chart legends ("share of risk (volatility)", "breach"); the paragraphs use none. Card grades ranged from 1.9 to 8.0.

Coverage: all 4 dollar figures of the summary were in the story, for every preset on both devices (40 of 40). The stories had 7 or 8 cards (the "calmer mix" card is left out for the portfolio with a short position).

What the stories said (laptop and phone alike): markets were rougher than usual for four presets and about as calm as usual for the one with a short position (December 2026); the estimate had held up for two presets and been a little optimistic for three.

Time to the first card at 0.1 CPU:

| Case | Seconds |
| :---- | :---- |
| each of the five presets, $100,000 | 0.07 to 0.10 |
| each of the five presets, $10,000 | 0.07 to 0.09 |
| own portfolio (MSFT, KO), first time | 2.85 |
| the same portfolio again | 0.08 |

**Discussion**  
**On a laptop the story shows a quarter as much at once.** A card had about 61 words and 16 numbers; the first screen of the full view had 268 words and 71 numbers, with a couple of technical terms among them. The card's terms were confined to chart legends, and each card can explain its own two terms on request ("What does this mean?") instead of pointing to a glossary. Every card fitted the window, so the visitor reads one idea without scrolling, and moves on with Next, the arrow keys or a swipe.

**On a phone the difference is order, not amount.** Phase 24 had already folded the phone layout, so its first screen was about as light as a card (60 words, 20 numbers). What the story changes there is sequence: one idea at a time, in an order that builds (a bad day, then worse days, then whether markets are calm, whether the estimate has held up, crises, where the risk comes from, a calmer mix), instead of a long page to scroll.

**Nothing in the summary was dropped.** Every dollar figure the full view's summary gives appeared in the story. The story is an introduction to the full view, not a replacement: it ends there, with the same numbers.

**The text is somewhat plainer, by a crude measure.** The cards' paragraphs scored grade 4.4 on average against 5.5 for the summary. Both are low because the summary was already written plainly in Phase 24, and a vowel-count syllable estimate on short paragraphs full of dollar figures is rough. The difference is small; the per-screen counts are the stronger result.

**The cost is two clicks, and they must not cost time.** The full view answered without a click; the flow asks for a preset and "Show me". To keep those clicks free on a tenth of a CPU, the presets' results are computed when the image is built. Building the flow exposed a bug there: the demo stored results for $100,000 only, and the key it looked them up by included the amount, written as `100000.0` when baking but `100000` when asked, so a preset at any amount would have been computed again (3.2 seconds with the fast models at 0.1 CPU, Experiment 28). Results are now computed for the standard amount and only the two money fields are scaled to the visitor's, the story's 95% level and its "calmer mix" are baked too, and the first card of every preset arrives in under a tenth of a second at any amount.

**Limitations**
- **No people:** these are counts and timings from a browser script, not a study with visitors. Fewer words per screen is a proxy for "less overwhelming", not proof that a visitor understood more.
- **Reading grade:** the syllable count is an estimate, and grade formulas were made for longer prose than a card's paragraph.
- **One snapshot:** the stories' verdicts (rough markets, the estimate's record) depend on the prices to 21 December 2026; the structure and counts do not.
- **Own portfolios:** 2.85 seconds at 0.1 CPU is the analysis with the four fast models plus a crisis replay and an optimization; more holdings or more history take longer, and the "Working it out" screen says what is being done meanwhile.

**Conclusion**
- **Less at once:** a card shows a quarter of the words and numbers of the full view's first screen on a laptop, and every card fits one screen on a laptop and a phone.
- **Nothing lost:** every figure of the summary is in the story, which ends in the full view.
- **Plainer:** almost no technical terms in the cards' text, explanations on the card that needs them; reading grade 4.4 against 5.5 (a rough measure).
- **Instant presets:** under 0.1 s to the first card at 0.1 CPU, after fixing a cache key that made any amount other than $100,000 recompute.

**File Paths**  
/python_reference/experiments/guided-flow/guided_flow_experiment.mjs and csv with results (screens, coverage, summary, time_to_first_card) in /python_reference/experiments/guided-flow/results/. The flow: /python_reference/qre/web/static/app.js (Welcome, Settings, Story, buildCards) and style.css; the stored results: /python_reference/qre/web/demo.py (scale_value, bake); browser checks: /deploy/ui_check.mjs.
