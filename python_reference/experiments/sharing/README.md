**Experiment 43 (Phase 38): Do Shared Cards Keep Amounts Private, Reopen the Same Story, and Draw Fast Enough?**

**Objective**  
Phase 38 makes the story shareable.
- Every card has "Share this card". It draws a 1200 × 630 picture (the size link previews use) on a canvas from the card's own numbers, with no screenshot library, so it works under the page's Content-Security-Policy.
- The sheet offers the phone's own share menu where the browser supports sharing files, a download, and a link that reopens the same story at the same card.
- Amounts are hidden by default:
  - the big number becomes its share of the portfolio;
  - every dollar figure in the sentence becomes "x% of the portfolio";
  - the link leaves the amount out.
- The swipe between cards now follows the finger and ignores touches that start on a slider, button or chart. Before, dragging a slider on a phone could also turn the card.

The questions:
1. Does any dollar amount reach the picture when amounts are hidden?
2. Does every link reopen the right card?
3. Is drawing quick enough to feel instant?

**Methodology**  
The demo server with the five sample portfolios, in Chromium (playwright 1.63). For every card of every story (63 cards):
- the share sheet was opened with amounts hidden, then again with them shown;
- every string drawn on the canvas was recorded by wrapping `CanvasRenderingContext2D.fillText`, so the check is on what is actually drawn;
- each card's link was opened in a fresh page;
- the time was measured from the click to the finished picture.

**Results** (results/cards.csv, results/summary.csv)

| Check | Result |
| :---- | :---- |
| Dollar amounts drawn with amounts hidden | **0** in 63 pictures |
| Pictures with amounts when shown | 63 of 63 (header and the card's figures) |
| Links that reopened the same card | **63 of 63** |
| Click to finished picture | median 66 ms, 95th percentile 84 ms |

The first version replaced hidden amounts in the sentence with blocks (▮▮▮) and left a broken note under the number ("of the portfolio · 2.4% of"). Looking at the pictures showed both. Now each amount becomes its share of the portfolio ("should lose less than 2.4% of the portfolio"), and the note is dropped when it held an amount.

`deploy/ui_check.mjs` covers the following:
- the picture size;
- that the amount appears in the link only when shown;
- that the link reopens the card;
- that a touch swipe turns the card left and right but not when it starts on the comfort slider;
- axe-core on the sheet.

**Limits**
- A shared link reruns the analysis on the newest prices, so a friend opening it a week later sees that week's numbers, not the picture's. The sheet says so.
- Link previews in chat apps show the site's standard card. A per-story preview image would need the server to draw it, which it does not.
- The swipe check dispatches pointer events in a phone-sized page. It is not a person's thumb.

Run: `node experiments/sharing/share_experiment.mjs http://localhost:8000` (about 2 minutes).
