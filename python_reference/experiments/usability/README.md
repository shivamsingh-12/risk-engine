**Experiment 29 (Phase 24): Does the Redesign Get a Visitor to the Answer, and Explain It?**

**Objective**  
The app was built by someone who knows the terms, for someone who knows the terms. Before Phase 24 a visitor met one page about 5,300 pixels long on a laptop and 8,500 on a phone, with a grid of eight model names first and words like "Kupiec p" and "FHS-GARCH" with no explanation. Phase 24 adds a Simple / Expert switch, a plain-English summary first, five tabs, an explanation behind each technical term, and a phone layout that folds the form away. The experiment asks, on the same data and the same first portfolio:
1. How far into the page, and after how much text, does a visitor reach the answer (how much could this portfolio lose on a bad day)?
2. How much is on the first screen, and how long is the page?
3. How many of the technical terms a visitor meets are explained where they appear?
4. How far is each section from the first screen?
5. How many accessibility problems does an automated scanner find?

**Methodology**  
Both versions run as the public demo on the same machine with the same stored prices; the old one is the commit before Phase 24 (303df14). A headless Chromium (Playwright) opens each version on a laptop screen (1,440 × 900) and a phone screen (390 × 844); the new version is measured in Simple and in Expert mode. Each measurement starts from the first visit: the demo's first example, analyzed on its own.
- **Answer:** the first place the one-day 99% VaR appears in dollars ($2,019 here). Reported: the words of visible text before it in reading order, and its distance from the top of the page.
- **First screen:** visible words and numbers within the first screenful; the length of the page as first shown.
- **Terms:** 35 technical terms (VaR, Expected Shortfall, volatility, Kupiec, GARCH, beta, …) searched in all visible text, on every tab. A term counts as explained if at least one place it appears is an explanation button.
- **Reach:** for five sections (stress tests, suggested weights, live stream, backtest, correlations), the clicks and the scrolling needed from the top. For the tabbed page, scrolling is measured from the tab bar.
- **Accessibility:** axe-core 4.14 with the WCAG 2 A and AA rules; counts are affected elements.

The same browser checks (summary on its own, explanations, tabs, the mode surviving a reload, ticker search, glossary, phone layout, no console errors, no serious accessibility problems) run in CI on every commit, against the demo image (`deploy/ui_check.mjs`).

**Results**

Reaching the answer, and the first screen:

| Version | Device | Words before the answer | Answer, px from top | Words on first screen | Numbers on first screen | Page height px |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| before | laptop | 179 | 252 | 351 | 124 | 5,277 |
| Simple | laptop | 150 | 280 | 362 | 58 | 1,130 |
| Expert | laptop | 203 | 321 | 411 | 78 | 1,475 |
| before | phone | 179 | 1,343 | 100 | 10 | 8,467 |
| Simple | phone | 65 | 413 | 155 | 30 | 1,829 |
| Expert | phone | 111 | 566 | 187 | 27 | 2,602 |

Explanations and accessibility (the laptop and phone results are the same, except where shown):

| Version | Terms shown | Terms explained | Uses explained | Accessibility problems (serious) |
| :---- | :---- | :---- | :---- | :---- |
| before | 32 | 0 | 0 of 115 | 19 laptop, 15 phone (all serious) |
| Simple | 10 (9 on phone) | 9 (7 on phone) | 18 of 29 | 0 |
| Expert | 31 (29 on phone) | 30 (27 on phone) | 56 of 125 | 0 |

The terms still unexplained are "breach" in the backtest chart's legend, and on phones "weights" in the Improve tab's title.

Reaching each section:

| Section | before, laptop | before, phone | after, laptop and phone |
| :---- | :---- | :---- | :---- |
| Stress tests | scroll 3,304 px | scroll 5,841 px | 1 click |
| Suggested weights | scroll 2,696 px | scroll 5,228 px | 1 click |
| Live stream | scroll 3,120 px | scroll 5,530 px | 1 click |
| Backtest | scroll 1,166 px | scroll 2,915 px | 1 click (Expert: then 510 to 545 px) |
| Correlations | scroll 1,986 px | scroll 4,414 px | 1 click, then 486 to 1,568 px |

**Discussion**  
**On phones the answer moved from the third screen to the first.** Before, a phone showed the whole form first, so the answer appeared 1,343 px down, after 179 words of labels and settings. With the form folded into one line, it appears at 413 px after 65 words, on the first screen, and the page is a fifth as long.

**On a laptop, the answer was already near the top; what changed is what surrounds it.** It moved slightly down (252 to 280 px) because the summary now comes before the numbers, and the words before it fell only from 179 to 150: a screen reader reads the side form before the results, in both versions. What did change is how much there is to take in: the first screen in Simple mode has 58 numbers instead of 124, the main ones in sentences that say what they mean, and the page is a fifth as long because the rest moved into tabs.

**The explanations reach almost every term, but only where it first appears.** Before, none of the 32 terms a visitor met was explained on the page. Now 30 of 31 are in Expert mode. Only 45% of all uses are explanation buttons, deliberately: underlining every "VaR" in a table would make the tables harder to read, and one explained use per panel is enough to find it.

**Tabs trade scrolling for one click.** The stress tests were 3,300 px down on a laptop and 5,800 on a phone; now they are one click from anywhere. Within a tab some scrolling remains: the correlations sit below the volatility chart in Risk detail, up to 1,570 px down on a phone in Expert mode.

**Accessibility problems went from 19 to 0, mostly by accident of the rewrite.** The old page had form controls without labels (the ticker and weight inputs, the example list), text below the contrast minimum and tables that a keyboard could not scroll. The rewrite labels every control and makes wide tables focusable. The scanner checks only what can be checked automatically; it does not show that the page works well with a screen reader.

**Limitations**
- **No people:** everything here is measured by a script. It shows where things are and what is explained, not whether visitors understand the summary or trust it; that needs a test with real users.
- **One portfolio:** the first example, at the demo's default settings. Portfolios with shorts, one holding or fewer models produce different text.
- **Counting terms:** a term is matched by its words, so "ES" in "ES share" counts and "breaches" does not count as "breach". The list of 35 terms is mine.
- **Automated accessibility:** axe-core finds perhaps a third of real accessibility problems; zero means none of those, not none at all.

**Conclusion**
- **Phones:** the answer is now on the first screen (413 px instead of 1,343), and the page is a fifth as long.
- **Everyone:** the first screen holds half as many numbers, and every section is one click away instead of up to 5,800 px of scrolling.
- **Explanations:** 30 of 31 technical terms are explained where they appear, against none before, and the automated accessibility problems went from 19 to 0.

**File Paths**  
/python_reference/experiments/usability/usability_experiment.mjs and csv with results (first_visit, reach) in /python_reference/experiments/usability/results/. The app: /python_reference/qre/web/static/app.js, style.css; ticker names in /python_reference/qre/web/tickers.py; the browser checks in /deploy/ui_check.mjs
