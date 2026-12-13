# Changelog

## 0.2.1 (13 December 2026)

- Commits re-recorded under the author's name. The corrections commit previously cited as
  `816db80` is now `8e6ab73`; its files are identical, so all evidence recorded against it applies
  unchanged. Commit identifiers updated throughout.

## 0.2.0 (13 December 2026)

- Restructured to match the research proposal and literature review: title page, abstract,
  statement on AI tools, lists of figures and tables, abbreviations and notation.
- Research background rewritten with the adaptive-MTD and state-representation literature; IEEE
  reference style (IEEEtran); bibliography aligned with the literature review.
- New figures: reproduction workflow, reward/observation separation, defect dependencies.
- Documented the terminal-transition edge case near the horizon.
- Compiled PDF kept as `MTDShield_technical_report.pdf` (stable name; version on the title page).
- No change to the code described (`8e6ab73`).

## 0.1.0 (13 December 2026)

- First version of the report, at repository commit `8e6ab73`.
- Sections 1-15 and appendices A-E.
- Evidence register F-01 to F-30 plus verification entries, kept in `evidence/register.json`.
- New diagnostics: BatchNorm mechanism check (synthetic data), IP variability, attack type withheld,
  historical equivalence across `5c0d8e5`, `36d2fb0` and `8e6ab73`.
- New finding F-26: `baseline_reproduction.md` disagrees with its committed comparison artefacts for
  interval 200 (201 vs 284 trials; 45 vs 44 consistent).
- No training or pilot results: the pilot awaits supervisor approval.
