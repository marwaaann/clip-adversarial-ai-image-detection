# College project report (LaTeX)

The B.Tech major project report, rewritten around the final system: CLIP ViT-B/32
(QuickGELU, frozen) + MLP head, and attack detector v2-LR. Stage 1 (the linear probe)
is kept in Chapter 7, clearly labelled as superseded. The page count has not been
measured since the rewrite (no LaTeX on the build machine); the previous version was
about 60 pages, and this one is longer.

## Files

| File | What it is |
| --- | --- |
| `main.tex` | Preamble, title page, certificate, declaration, acknowledgement, abstract, TOC/LOF/LOT, abbreviations, and the `\include` list |
| `chapters/ch1_introduction.tex` | Motivation, problem statement, objectives, RQ1–RQ3, contributions |
| `chapters/ch2_literature.tex` | Literature survey and the research gaps |
| `chapters/ch3_background.tex` | CNNs, ViT/CLIP, the linear probe and MLP head, the six attacks, BPDA, orthogonal PGD, metrics incl. Wilson intervals |
| `chapters/ch4_minor.tex` | Minor project recap and its two limitations |
| `chapters/ch5_methodology.tex` | Datasets, classifiers (Stages 1-2), attacks, detectors v1 and v2-LR, the two thresholds, adaptive attacks, defence, protocol |
| `chapters/ch6_implementation.tex` | Environment, every script by stage, the prototype |
| `chapters/ch7_results.tex` | Stage 1 (superseded), then the final classifier, the detector, its scope, adaptive attacks and the JPEG defence |
| `chapters/ch8_discussion.tex` | What the measurements plausibly mean |
| `chapters/ch9_conclusion.tex` | Limitations, conclusion, future work |
| `chapters/appendix.tex` | Appendix A (reproduction commands, provenance table), Appendix B (classifier and detector variants: MLP search, v3, v4, the threshold trade-off), Appendix C (key code) |
| `references.bib` | 64 entries, every one checked against its arXiv page (Bryniarski et al.'s ICLR 2022 venue was supplied by the project team); 63 are cited and appear in the printed bibliography |
| `figures/` | The nine result figures plus three prototype screenshots |

## Building it

### Overleaf (recommended — nothing to install)

1. Upload `report-for-overleaf.zip` from the repository root: **New Project → Upload Project**.
2. Set the compiler to **pdfLaTeX** and the main document to `main.tex`
   (Menu → Settings). Both are usually detected automatically.
3. Press **Recompile**. Overleaf runs BibTeX for you, but cross-references and the
   bibliography need two passes, so recompile a second time if any `??` remain.

### Locally

```
pdflatex main
bibtex  main
pdflatex main
pdflatex main
```

Four passes: the second resolves the bibliography, the third and fourth the
cross-references, the table of contents and the lists of figures and tables.

## Before printing

Three things are deliberately left blank, because only you can fill them:

- **Roll numbers** on the title page.
- **Signatures and the date** on the certificate and the declaration.
- **Department/institute wording**, if your college prescribes an exact form.

Search `main.tex` for `TODO` to find all three.

## The rule every number follows

No figure in this report was typed from memory. Every number comes from
`results/ALL_RESULTS.md` or from a CSV in `results/`, and Appendix A contains a
provenance table mapping each table and figure in the report to the script that
produced it. Explanations are phrased as *a likely explanation is*, because they are
interpretations consistent with the measurements rather than things the experiments
proved.
