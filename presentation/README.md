# Viva presentation

`major_project_slides.pptx` — 15 slides, 16:9, with speaker notes on every slide.
It presents the final system (CLIP ViT-B/32 + MLP head, detector v2-LR). Every
number comes from `../results/ALL_RESULTS.md` and the CSVs beside it.

## Rebuilding

```bash
python make_app_screenshots.py        # from the repo root: retakes the app screenshots
cd presentation
npm install --legacy-peer-deps        # pptxgenjs, version pinned in package.json
npm run build                         # writes major_project_slides.pptx
```

`build_slides.js` reads the figures from `../results/figures/` and the app
screenshots from `assets/` (written there by `make_app_screenshots.py`, already
fitted to the slide frame), so the deck cannot drift from the experiments. It finds
the repository root from its own location, so nothing depends on where the repository
is checked out.

`apply_theme.js` is a small vendored helper. pptxgenjs sets the deck's two fonts but
hard-codes Office's colour palette, so the deck's own colours have to be written into
its theme after the file is saved. Without it the slides come out Office blue.

## Slide plan

| # | Slide |
| --- | --- |
| 1 | Title |
| 2 | The problem: two problems stacked |
| 3 | The minor project and its two flaws |
| 4 | Three research questions |
| 5 | Datasets |
| 6 | The final classifier, compared with the CNN |
| 7 | Six attacks, from one step to black-box |
| 8 | Result 1: higher accuracy bought no robustness |
| 9 | Main result: the attack is recognisable from one image |
| 10 | Scope: native 32x32 images only, and the threshold trade-off |
| 11 | Attacks aimed at the detector itself |
| 12 | The JPEG defence, until the attacker adapts |
| 13 | The prototype |
| 14 | Conclusion, limitations, future work |
| 15 | Thank you / questions (likely questions in the notes) |

Timing: at roughly 1.5 minutes a slide this runs about 20 minutes, leaving room
for questions.
