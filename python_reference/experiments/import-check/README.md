**Experiment 35 (Phase 30): Can People Bring Their Holdings In Instead of Typing Them?**

**Objective**  
Phase 30 lets a visitor connect a portfolio without typing it in. There are three ways: a broker's export file (Fidelity, Schwab, Vanguard, E*TRADE, Robinhood's account activity report, or any CSV with a symbol column), a table copied from a broker's website, or a screenshot of the holdings screen. All three are read in the visitor's browser. Only ticker symbols go to the server, to look up the latest prices (`/api/quotes`), and those prices turn share counts into values. This experiment asks:
1. Are files and pasted tables read exactly, including the awkward parts real exports have?
2. How well are screenshots read, and when they are not, does the app mislead or just leave a gap?
3. How much time does importing save compared with typing?

**Methodology**  
- *Files.* 30 generated files for each of 7 layouts (210 files, 2,740 holdings, 3 to 25 holdings each; seeded, so repeatable). The layouts follow each broker's documented columns. Each file carries the quirks real ones have: columns in another order (half the files), an extra column, a byte-order mark, Windows line ends, a title line, disclaimers, cash and money-market rows, an option, totals, pending activity, the same stock split across two accounts, a second table after the holdings (Vanguard), European decimals (semicolon file), and buys, sells and dividends in any order (Robinhood). A file counts as right only if every holding comes back with its symbol, its shares (to 10⁻⁶) and its value (to the cent), and nothing else comes back. For Robinhood only shares are compared, because the file has no values and the app prices them.
- *Screenshots.* Five looks (phone light, phone dark, desktop table, desktop table in 11 px type, and a phone screenshot at 1× saved as a quality-50 JPEG) × 4 portfolios of 5, 8, 12 and 15 holdings: 20 screenshots, 200 holdings. About 30% of the holdings are fractions of a share, and the pool includes the single-letter tickers T, V and F. The screens show a total, a cash line and (for tables) price, a daily change in % and a total row. Each screenshot is read in the page by the same code a visitor uses (Tesseract.js 7 in the browser), then compared per holding.
- *Time.* The Keystroke-Level Model (Card, Moran and Newell): 1.35 s to decide, 1.10 s to point, 0.10 s to click, 0.28 s a keystroke. Reading runs at 238 words a minute.
  - *Typing a holding:* one look-up, its symbol (3.6 letters on average), Enter, its value (6 keys), Enter. The amount box and "Show me" are added once.
  - *A file:* three clicks on the broker's site (positions, download, save), choosing the file, reading the review table (about 4 words a row), "Use" and "Show me".
  - *A screenshot:* two button presses on the phone, then the same steps from choosing the file on.

**Results**

Files and pasted tables (results/files.csv):

| Layout | Files fully right | Holdings | Symbols, shares and values right | False finds | Lines set aside correctly | Time per file |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Fidelity | 30/30 | 419 | 419 | 0 | 90/90 | 0.9 ms |
| Schwab | 30/30 | 446 | 446 | 0 | 60/60 | 0.5 ms |
| Vanguard | 30/30 | 435 | 435 | 0 | 30/30 | 0.3 ms |
| E*TRADE | 30/30 | 421 | 421 | 0 | 60/60 | 0.2 ms |
| Robinhood activity report | 30/30 | 216 | 216 (shares) | 0 | – | 0.3 ms |
| Semicolon file, European numbers | 30/30 | 364 | 364 | 0 | – | 0.1 ms |
| Table pasted from a web page | 30/30 | 439 | 439 | 0 | – | 0.1 ms |

Screenshots, as first built (results/screenshots_before.csv) and after the changes (results/screenshots.csv):

| Look | Symbols found | Shares right | Values right | False finds | Screenshots fully right | Time each |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| phone light | 11 → **40**/40 | 11 → 40 | 9 → 40 | 5 → 0 | 0 → 4/4 | 1.5 s |
| phone dark | 25 → **40**/40 | 25 → 40 | 25 → 40 | 2 → 0 | 0 → 4/4 | 1.0 s |
| desktop table | 33 → **38**/40 | 0 → 37 | 28 → 38 | 1 → 1 | 0 → 2/4 | 1.1 s |
| desktop table, small type | 30 → **36**/40 | 0 → 34 | 26 → 36 | 5 → 0 | 0 → 1/4 | 1.1 s |
| phone, low-resolution JPEG | 10 → **38**/40 | 8 → 38 | 8 → 38 | 3 → 0 | 0 → 2/4 | 1.0 s |
| **all** | **109 → 192/200** | 44 → 189 | 96 → 192 | 16 → 1 | 0 → 13/20 | |

After the changes, every value read belongs to the right holding. The 8 misses are all holdings that were left out, never ones given wrong numbers (results/screenshot_misses.csv). Five of them are the one-letter tickers V, T and F. Two are rows where the reader skipped a short number ("7", "3", "54") but still got the value. One is JNJ read as "JINJ", which the app then flags as "no price found".

Time to the first number, typing against importing (results/time.csv):

| Holdings | Typing | A file | A screenshot | Saved by a file | Keystrokes saved |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 3 | 23 s | 22 s | 18 s | 1 s | 40 |
| 5 | 35 s | 24 s | 20 s | 11 s | 62 |
| 10 | 64 s | 29 s | 25 s | 35 s | 119 |
| 20 | 123 s | 40 s | 35 s | 83 s | 231 |

**Discussion**  
*Files are a solved problem, given the header.* The reader finds the header row by its column names, not by position, so shuffled and extra columns make no difference. A blank line or a second header ends the table, which keeps Vanguard's transactions out. Cash, money-market funds, options, totals and pending rows are set aside with a reason the visitor can see. The same stock in two accounts is added up. One fix came from this run: adding two accounts' 71.465 and 0.5 gave 71.96500000000001 shares, so sums are now rounded.

*Screenshots failed badly at first, and not because of the character recognition.* The recognized text was mostly correct: symbol, "167 shares" and "$66,826.72" were all there. Two other things broke:
- *Tesseract's own reading order.* On tall phone screens it merged neighbouring lines and dropped most symbols (11 of 40 found).
- *The text rules.* A "Cash $512.20" line was added to the last stock. A lost symbol let the next holding's value be added to the one above. A table row has no "shares" word, so shares were never found (0 of 80).

The changes:
- **The image is prepared before reading.** It is enlarged up to 3× to about 1,600 px wide, turned grey, and inverted when it is mostly dark. It is then read in "sparse text" mode, which finds every word wherever it is.
- **Rows are rebuilt from the words' positions.** Words are grouped by their vertical centres, and a wide gap becomes a tab.
- **On a table row, shares × price = value (to a cent a share) tells the three numbers apart.**
- **Cash, total and similar lines end the holding above them.**
- **A second share count with no symbol is set aside** as "a holding whose symbol could not be read: add it by hand", instead of being added to the holding above.
- **Everyday words that are also tickers (COST, NET, ALL, …) count as symbols when they stand alone on a line.**

Together these took screenshots from 55% to 96% of holdings found, and false finds from 16 to 1.

*The time saved grows with the number of holdings.* For 3 holdings, typing and a file take the same time: the clicks on the broker's site cost what typing three symbols does. From 5 holdings on, importing wins, and at 20 a file saves about 80 seconds and 231 keystrokes. Typing grows by about 6 s a holding; importing grows only by the time to read one more row of the review table.

**Limitations**  
- The files are generated from the brokers' documented layouts and the fixtures I wrote, not real customer exports. They test variation in content and column order, not a broker changing its format. A real file whose header names none of the known column words is reported as "no holdings table", not misread.
- The screenshots are synthetic screens in system fonts, not real app captures. Real apps add logos, charts, icons and custom fonts, so expect lower accuracy than here. Single-letter tickers remain the weak point.
- Robinhood has no holdings export. Rebuilding holdings from the activity report is right only if the report starts when the account was opened, and transfers in from another broker show up as REC rows only if Robinhood records them so. The app says this next to the result.
- Spreadsheets (.xlsx) and PDF statements are not read. The visitor is asked to save the file as CSV.
- Direct account linking (SnapTrade, Plaid) is not part of this phase. It needs a provider account and keys.
- The times are Keystroke-Level Model estimates, not timed people. The broker-side steps are an optimistic three clicks, with no sign-in.

**Conclusion**  
Yes. Broker files and pasted tables come in exactly: 210 of 210 files, 2,740 holdings, in under a millisecond each, without leaving the browser. Screenshots, after the changes this experiment led to, give 96% of holdings in about a second each. A missed holding is shown as missing, never as a wrong number. From 5 holdings on, importing is faster than typing, and at 20 holdings it saves well over a minute.

**File Paths**  
- `python_reference/qre/web/static/imports.js`: the reader for files, pasted tables and screenshot text (runs in the browser and in Node)
- `python_reference/qre/web/static/app.js`: `ImportBox`, `priceUp`, `readScreenshot`, `prepareShot`, `wordsToRows`
- `python_reference/qre/web/server.py`: `/api/quotes` (`App.latest_prices`), the screenshot-reader flag and the Content-Security-Policy for WebAssembly
- `tools/fetch_ocr.py`: downloads the pinned, hash-checked screenshot reader (run by the Docker build)
- `python_reference/tests/js/imports.test.cjs`, `python_reference/tests/js/fixtures/`: the reader's tests and sample exports
- `deploy/ui_check.mjs`: browser checks for a file, a pasted table and a screenshot
- `python_reference/experiments/import-check/import_check_experiment.mjs`: this experiment
- `python_reference/experiments/import-check/results/`: files.csv, screenshots_before.csv, screenshots.csv, screenshot_misses.csv, time.csv
