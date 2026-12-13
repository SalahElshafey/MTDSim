# MTDShield technical research report

A living LaTeX report: *Validating the MTDShield Controller for State Representation Analysis:
Baseline Reproduction, Defect Analysis and Corrections*. It records the evidence behind the controller corrections and the
proposed pilot. It is a technical record, separate from the dissertation.

## Build

Needs a TeX Live installation with `latexmk`, `pdflatex` and `bibtex` (standard packages only).

```bash
cd reproduction/reports/technical_report
latexmk main.tex
```

The PDF is written to `build/main.pdf`; copy it to `MTDShield_technical_report.pdf` when a new
version is committed. `latexmk -C` removes the build files. On Windows, MiKTeX or TeX Live with
the IEEEtran package works the same way.

## Layout

| Path | Content |
|---|---|
| `MTDShield_technical_report.pdf` | The compiled report (current version) |
| `main.tex`, `preamble.tex` | Document (title block and date in `main.tex`) and shared styles |
| `sections/` | Use of AI tools (`00_front_matter.tex`) and sections 1-8 |
| `appendices/` | Evidence register summary and reproduction commands |
| `figures/` | TikZ figures; `figures/data/` holds the data behind every empirical plot |
| `tables/` | Generated tables (do not edit by hand) |
| `scripts/` | Data extraction, diagnostics and table generation |
| `evidence/` | Diagnostic outputs, test logs, environment and `register.json` |

## Updating

1. Add or change a finding in `evidence/register.json`, then run `python scripts/build_register.py`.
2. When artefacts change, rerun `python scripts/extract_figure_data.py` from the repository root.
3. Add an entry to `CHANGELOG.md`. The version is tracked there only; the PDF itself shows the
   month on its title block, set in `main.tex`.
4. Plot only data that exists. Results still to come are listed in Section 8 of the report.

## Rules kept in this report

- Every claim carries an evidence level (observed, source, confirmed, plausible, hypothesis).
- Nothing about learning or defensive performance of the corrected controller is claimed until the
  approved pilot has run.
- Work by Tay, Zhang, Ho and Labouchardiere is attributed per finding.
