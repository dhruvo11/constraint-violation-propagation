# Demo guide for the jury

**One-line pitch.** Generative inpainting removes the pixel traces that forensic detectors look
for, but it does not know the document's arithmetic. CVP uses the rules a forged value breaks to
shrink the list of suspect fields, then uses even weak visual evidence to pick the edited field.

Every expected answer below was checked on the web app on 2 December 2026.

## Before your slot

- **Start it 5 minutes early.** Double-click **Start CVP.command** in the project folder. The page
  opens in a few seconds. The models are loaded after about 40 s (the status pill at the top right
  turns green, "Ready"), and all 28 examples are computed about a minute later; from then on every
  example opens instantly. Keep the Terminal window open; to restart, close it and double-click
  again.
- **On a projector, switch to the light theme** with the half-circle button at the top right. The
  choice is remembered.
- **No internet is needed.** Only the "How it works" page loads its fonts from Google; offline it
  uses the system fonts.
- **Files to upload live:** `samples/` (our six templates, see `samples/README.md`) and
  `data/demo-uploads/` (receipt photos, see its `README.txt`, which lists what each one shows).
- **Split it between you.** The rubric marks team coordination: for example, one of you runs the
  guided tour and the other the live forge, the upload and the results.

## Reading a result (what to point at)

- **Verdict card:** the decision, the edited field and one sentence of reasons. For a document we
  forged, or one from AIForge-Doc, the **answer key** says whether CVP was right.
- **The document**, with layers you can switch on and off: the **heatmap** (red: edit traces),
  **suspects** (orange: the fields the broken rules fit), **blamed** (red box), **answer key**
  (green dashes: what was really edited) and **all fields**. Hover a box to see what was read
  there; click the image to enlarge it.
- **How CVP decided:** five steps: read, check the rules, shortlist the suspects, look at the
  pixels, decide.
- **The document's rules:** every rule with its numbers, e.g. "69 + 59 + 77 + 32 + 91 = 328; the
  total says 311".
- **What CVP read:** every field, its edit traces and its role. For a receipt photo you can type a
  corrected value and re-check the rules.
- **Technical details:** the probability of tampering, the signature class and the visual model.

## The 5-minute demo (it covers every feature)

### 1. Guided tour, about 2.5 minutes

Click **Guided tour**, then **Next** after each step. One sentence per step:

1. **A genuine mark sheet.** All 10 rules hold and the heatmap is dark: looks genuine.
2. **A clumsy edit** (subject mark 2 pasted over). The sum breaks *and* the heatmap lights up the
   pasted number: both kinds of evidence agree.
3. **A smooth, AI-style edit** (subject mark 3: 60 → 77). The sum still breaks, but it fits all
   five marks equally; no rule can say which one changed (Proposition 1). The faint heat picks
   mark 3.
4. **When the rules can't decide** (shop receipt, the change). "Change = cash − total" breaks, and
   it fits the cash and the change equally; the image and the learned prior pick the change.
5. **A real receipt photo** (CORD #2, change 72,000 → 92,000). 100,000 − 28,000 should be 72,000,
   so the cash or the change was edited; the heatmap is much warmer on the change.
6. **A real AI forgery** (GPT-Image-2 rewrote the subtotal: 194,000 → 109,293). The heatmap is
   empty: the image model is at chance on these. But two rules break, and only the subtotal fits
   both. This is the project in one slide.
7. **The limit** (a date changed and every rule kept). The heat on the date is 0.98, but the
   overall visual score (0.94) stays just below the alarm (0.95): missed. Say it plainly: an edit
   that breaks no rule is only as visible as its pixels.

### 2. Forge one live, about 1 minute

Click **Analyse → Forge one** and let the examiner choose. A good default:
**GST tax invoice, number 3, Smooth AI-style edit, Quantity, line 2** → *Tampered, Quantity,
line 2*. Quantity × rate = amount breaks; it fits the quantity and the rate equally, and the
heatmap picks the quantity. Any document, number, kind and field works; the answer key then says
whether CVP was right.

### 3. Upload, about 1 minute

- **A receipt photo:** Upload → drop `data/demo-uploads/gst_receipt_total_edited.png` → "A receipt
  or bill" → Analyse → *Tampered, Total* (₹473.56 → ₹663.56). Scroll to **Every printed row, as
  read**: each printed row was classified as an item or a bill line (subtotal, CGST, SGST, total,
  cash, change). That is the text-understanding step.
- **Correct a misreading:** in **What CVP read**, type `473.56` as the Total and press
  **Re-check** → *No sign of tampering*. The decision follows the arithmetic.
- **A template:** `samples/1_marksheet_forged_mark3.png` with "One of our templates → Academic
  transcript" → *Tampered, Subject mark 3*.

### 4. Results, about 30 seconds

Click **Results**: synthetic documents, attribution 87.6–92.4% (the visual model alone:
81.0–89.7%); real CORD photos, AUC 0.546 → 0.746; GPT-Image-2 forgeries, the rules reach AUC 0.846
where the image model is at 0.499 (a coin flip); the experimental reader, 6% false alarms on
genuine photos. The figures are below the tiles.

**3 minutes only?** Tour steps 3, 6 and 7, then one upload. **8 minutes?** Add two scenarios from
the table below and the examples list on the left.

## More scenarios (Analyse → Forge one)

| Document | No. | Kind | Field | The app says | What it shows |
|---|---|---|---|---|---|
| Academic transcript | 5 | Smooth AI-style edit | Total | Tampered, Total | the total enters two rules, a pattern no other field has: the rules alone name it |
| Academic transcript | 4 | Obvious edit, totals fixed too | – | Tampered, Date of issue | every rule holds; the visual branch catches the pasted date |
| Academic transcript | 8 | Smooth edit, totals fixed too | – | Looks genuine (missed) | the limit of step 7 |
| GST tax invoice | 4 | Smooth AI-style edit | Total | Tampered, Total | the total no longer equals taxable value + taxes, or the amount in words |
| GST tax invoice | 5 | Obvious edit, totals fixed too | – | Tampered, Amount, line 2 | six fields edited and all 19 rules kept; the crude patches give it away |
| Shop receipt | 5 | Obvious edit (pasted text) | Total | Tampered, Total | the total breaks two rules at once |
| Certificate of completion | 6 | Smooth AI-style edit | Grade | Tampered, Grade | the grade/score band rule fits the grade and the score; the heat picks the grade |
| Certificate of completion | 8 | Smooth edit, totals fixed too | – | Tampered, Holder's name | no rule reads a name; the visual branch alone catches it |
| Passport | 6 | Smooth AI-style edit | Date of birth | Tampered, Date of birth | the printed date against its copy in the machine-readable zone |
| Passport | 7 | Obvious edit (pasted text) | MRZ line 2 | Tampered, MRZ line 2 | the sex letter inside the machine-readable zone |
| Student ID card | 7 | Smooth AI-style edit | Valid upto | Tampered, Valid upto | validity must be 31 July of the final year: the batch or the validity; the heat picks the validity |
| Student ID card | 9 | Genuine | – | Looks genuine | |
| Real receipt photo (CORD) | 1 | Obvious edit (pasted text) | Price, item 2 | Tampered, Price, item 2 | the items must add up to the total: four suspects on a real receipt; the heat finds the patch |
| Real receipt photo (CORD) | 1 | Smooth AI-style edit | Price, item 2 | Tampered, but blames the Total | flagged, but no heat, so CVP guesses among four suspects: why the image is needed |
| Real receipt photo (CORD) | 5 | Smooth AI-style edit | Any field | Tampered, Total | no heat; the total no longer matches the items or the cash |
| Real receipt photo (CORD) | 1 | Obvious edit, totals fixed too | – | Tampered, Price, item 1 | every rule holds; the crude patches give it away |
| Real receipt photo (CORD) | 1 | Smooth edit, totals fixed too | – | Looks genuine (missed) | the open problem |
| Real receipt photo (CORD) | 2 | Genuine | – | Looks genuine | |

## Limits to state plainly if asked

- **Ties the rules cannot break.** When one rule fits two fields (cash or change, quantity or
  rate), only the image can choose, and it can choose wrong:
  `data/demo-uploads/limit_cord14_change_edited_blames_cash.jpg` is caught but blamed on the cash.
- **Genuine receipts that break a rule.** 6.7% of genuine CORD receipts break a rule on their true
  values. Receipt #14 (Forge one → Real receipt photo, 14, Genuine) raises a false alarm because
  its labels do not count a 100,000 coupon as payment; the experimental reader counts it and passes
  the same photo (`data/demo-uploads/cord14_genuine.jpg`).
- **Fields no rule reads.** Names and item codes rest on the image alone: the example "GPT-Image-2
  rewrote an item code" is missed.
- **The experimental reader** (any receipt photo, no labels) is measured on 100 CORD photos: 6%
  false alarms, 12% warnings, 15% where no rule can be checked, and it flags 54% of smooth
  single-field edits.
