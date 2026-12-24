**Experiment 34 (Phase 29): Does the Pitch Hold? "See How Much Your Investments Could Lose on a Bad Day, and Why, in Under a Minute."**

**Objective**  
Phase 29 rebuilds the opening of the app around one sentence a person with no financial background can act on: *See how much your investments could lose on a bad day, and why, in under a minute.* It adds a landing screen with a live example, a three-level detail setting (Just the gist, Show me more, Everything), a settings panel (usual amount, caution, light or dark, motion) and a "pick up where you left off" for returning visitors, all kept in the browser. This experiment tests whether the sentence is true and whether the new pieces work:
1. How long does a first-time visitor need to reach their first number, by each route?
2. What do the three detail levels change?
3. Is every new screen accessible, in light and dark, on a laptop and a phone?
4. Are settings and the last portfolio remembered, and forgotten on request?

**Methodology**  
The public demo on one machine, with Playwright driving Chromium.
- *Routes to the first number.* A script plays a first-time visitor and counts every click, keystroke and word on the screens passed through, plus the server's waits. The routes: an example, choosing a sample and answering the two questions, the visitor's own 3 and 5 holdings typed by company name, and a return visit. A person's time is estimated with the Keystroke-Level Model (Card, Moran and Newell): 1.35 s to decide on each action, 1.10 s to point, 0.10 s to click, 0.28 s per keystroke. Reading runs at 238 words a minute (Brysbaert 2019, silent reading of English non-fiction), and the visitor is assumed to read the pitch, its line and the three steps before acting. The route ends when the first card's heading and number have been read.
- *Detail levels.* All five samples' stories at each level: cards, and words per card (the closing card excluded).
- *Accessibility.* axe-core 4.14 (WCAG 2 A and AA, serious and critical problems) on the landing, the settings panel, the two questions, all 8 cards of one story and the full view. That covers 4 combinations: laptop (1,280 × 860) and phone (390 × 844), light and dark.
- *Remembering.* Set every setting, tell a story, reload, read back each value; then "Forget" and reload.

The first run measured the route times against the first version of the landing, and they failed the claim. The app was changed (see the Discussion) and the routes measured again; both sets are reported. The other parts were measured on the final version.

**Results**

Routes to the first number, as first built (results/paths_before.csv):

| Route | Clicks | Keystrokes | Words read | Reading | Acting | Server | Estimated total |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| a sample, then the two questions | 3 | 0 | 255 | 64.3 s | 7.7 s | 0.04 s | 72.0 s |
| own 3 holdings (AAPL, KO, XOM), $25,000 | 8 | 22 | 155 | 39.1 s | 32.0 s | 0.03 s | 71.1 s |
| own 5 holdings (MSFT, JNJ, WMT, JPM, PG), $40,000 | 12 | 48 | 155 | 39.1 s | 52.1 s | 0.78 s | 92.0 s |
| return visit | 1 | 0 | 19 | 4.8 s | 2.6 s | 0.03 s | 7.4 s |

After the changes (results/paths.csv):

| Route | Clicks | Keystrokes | Words read | Reading | Acting | Server | Estimated total |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **an example (one button)** | 1 | 0 | 93 | 23.4 s | 2.6 s | 0.04 s | **26.0 s** |
| choosing a sample, then the two questions | 3 | 0 | 208 | 52.4 s | 7.7 s | 0.04 s | 60.1 s |
| own 3 holdings | 3 | 22 | 112 | 28.2 s | 19.2 s | 0.03 s | 47.5 s |
| own 5 holdings | 3 | 48 | 112 | 28.2 s | 29.2 s | 0.03 s | 57.5 s |
| return visit | 1 | 0 | 19 | 4.8 s | 2.6 s | 0.03 s | 7.4 s |

Detail levels, means over the five samples (one sample has a short position, so it has no "calmer mix" card):

| Level | Cards | Words per card | Words in the story |
| :---- | :---- | :---- | :---- |
| Just the gist | 3 to 4 | 51 | 193 |
| Show me more | 6 to 7 | 88 | 597 |
| Everything | 6 to 7 | 100 | 682 |

Accessibility: no serious or critical problems on any screen, in all 4 combinations (5 screens and 8 cards each).

Remembering: all 6 settings and the last portfolio came back after a reload (detail, caution, theme, motion, usual amount, and "Big tech, $70,000"), and "Forget" cleared them all.

**Discussion**  
**The sentence was false as first built.** Every first-time route took 71 to 92 seconds by the estimate. The server was never the problem: the stored results answered in under a second. The time went to reading and small actions. A visitor scanned all the sample descriptions and then read a settings page (about 175 words). Each holding cost a click into its box and an "Add" click.

**What changed, and what it bought:**
- **"Show me an example".** One button on the landing opens a sample's story at once with the usual settings (cautious, $100,000 unless changed before). The amount and caution can be changed from inside the story, which retells it instantly for a sample. The route dropped from 3 clicks and 72 s to 1 click and 26 s.
- **Own holdings on one screen.** The two questions moved onto the same screen as the holdings. The first box is ready to type into. Enter takes the suggestion and moves to the next box, and a new row appears by itself. The route dropped from 8 clicks to 3 for 3 holdings (71 s to 47.5 s) and from 12 to 3 for 5 holdings (92 s to 57.5 s). Building this exposed a bug: pressing Enter before the suggestions appeared submitted the whole form and jumped to the next step. Enter in a ticker box no longer submits.
- **Shorter copy.** Sample descriptions went from about 18 words to about 6, and the caution choices to a phrase each. That took the choosing-a-sample route from 73 s to 60.1 s.

**So the claim holds for the main route and for typing in a few holdings, and is about a minute when a visitor browses the samples first.** The landing's main button meets it with room to spare (26 s). Typing up to five holdings by name fits (47.5 and 57.5 s). Browsing the samples and answering both questions comes to 60.1 s, about a minute: the extra 34 s against the example route is reading time, which is the visitor's choice. Many more holdings would not fit by typing; importing from a broker (the next phase) is the answer there.

**Detail is a real choice.** "Just the gist" tells the story in 3 or 4 cards and about 190 words. "Show me more" adds the other cards and a "How we worked it out" paragraph on each (about 600 words). "Everything" adds one technical line per card: the models, the test statistics, the Basel traffic light. It also opens the full view in Expert mode.

**The new screens pass the accessibility checks in both themes.** The dark theme reuses the colours the device setting already used, and choosing one in Settings overrides the device.

**Limitations**
- **Estimates, not people:** the Keystroke-Level Model predicts an experienced user's time for a known task; a first-time visitor may hesitate more, and reading speed varies widely. The reading assumption (pitch, its line and the three steps) is a judgment, applied the same way to every route. A study with people would be the real test.
- **Fast typing paths:** each holding assumes the visitor knows the company name and the first suggestion is right; names the demo lacks (it has about 90 tickers) cannot be entered there.
- **One machine:** server waits were measured locally; at the free host's 0.1 CPU, Experiment 33 measured under 0.1 s for samples and 2.9 s for a new portfolio, which would add about 3 s to the own-holdings routes.
- **Remembering is per browser:** settings and the last portfolio live in this browser's storage; another device starts fresh unless the visitor signs in and saves the portfolio.

**Conclusion**
- **The pitch holds for the main route:** 26 s from the landing to the first number with one button, down from 72 s and 3 clicks.
- **Own holdings fit for a few names:** 47.5 s for 3 and 57.5 s for 5, down from 71 s and 92 s; browsing the samples first takes about a minute (60.1 s).
- **Three real detail levels:** 193, 597 and 682 words per story.
- **Accessible and remembered:** no problems on any screen in light or dark, laptop or phone; every setting kept, and forgotten on request.

**File Paths**  
/python_reference/experiments/pitch-check/pitch_check_experiment.mjs and csv with results (paths_before, paths, detail_levels, accessibility, remembering) in /python_reference/experiments/pitch-check/results/. The app: /python_reference/qre/web/static/app.js (Welcome, TwoQuestions, Story, SettingsDrawer, Preview, loadSettings) and style.css; the rate-limit refund for stored answers: /python_reference/qre/web/demo.py; browser checks: /deploy/ui_check.mjs.
