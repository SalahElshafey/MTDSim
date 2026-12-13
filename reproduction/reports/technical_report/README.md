# MTDShield technical research report

A living LaTeX report: *MTDShield: Baseline Reproduction, Controller Validation and State
Representation Analysis*. It records the evidence behind the controller corrections and the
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
| `main.tex`, `preamble.tex` | Document and shared styles; version and date are set at the end of `preamble.tex` |
| `sections/` | Front matter (`00_*`) and sections 1-15 |
| `appendices/` | Evidence register, commands, planned figures, file inventory, changelog |
| `figures/` | TikZ figures; `figures/data/` holds the data behind every empirical plot |
| `tables/` | Generated tables (do not edit by hand) |
| `scripts/` | Data extraction, diagnostics and table generation |
| `evidence/` | Diagnostic outputs, test logs, environment and `register.json` |

## Updating

1. Add or change a finding in `evidence/register.json`, then run `python scripts/build_register.py`.
2. When artefacts change, rerun `python scripts/extract_figure_data.py` from the repository root.
3. Raise `\reportversion` and `\reportdate` in `preamble.tex`, and add an entry to `CHANGELOG.md`
   and `appendices/E_report_changelog.tex`.
4. Plot only data that exists. Figures awaiting data go in `appendices/C_planned_figures.tex`.

## Rules kept in this report

- Every claim carries an evidence level (observed, source, confirmed, plausible, hypothesis).
- Nothing about learning or defensive performance of the corrected controller is claimed until the
  approved pilot has run.
- Work by Tay, Zhang, Ho and Labouchardiere is attributed per finding.
