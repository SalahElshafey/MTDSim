# Changelog

## 0.4.1 (22 December 2026)

- Section 3.1: the reproduction trials that took the random branch are counted from the committed
  comparison summaries (404 trials: 284, 60 and 60), matching Table 2; the earlier figure of 321 came
  from the narrative reproduction note.
- Sections 3.2, 6 and 8 and register entry F-31: Tay's checkpoint outperforms random selection
  against its training attacker only; against Labouchardiere's APT attacker model random selection
  did better (NCR reduction 28% against 80%). The conclusion now says that nothing found points to a
  flaw in the controller's design, rather than that the design is not in question.
- No change to the code described.

## 0.4.0 (21 December 2026)

- Re-examined the saved checkpoints against Labouchardiere's greedy evaluation of Tay's checkpoint.
  A census of all 120 checkpoints (`scripts/census_batchnorm.py`, `evidence/batchnorm_census.csv`)
  finds zero-variance Batch Normalization units in 117, including Tay's (90% of units), which still
  yields a policy that outperforms random selection when evaluated greedily. The statement that the
  saved checkpoints are numerically degenerate is withdrawn: the collapse explains the extreme
  Q-values but not, on its own, the all-features checkpoint's constant "no action" policy.
- New register entry F-31 and decision D-10 (Tay's checkpoint as a reference policy in the pilot);
  F-02 and F-03 revised.
- Section 3.1 now states that the defect is confined to the evaluation of saved models, that
  training passes epsilon explicitly, and that Labouchardiere's greedy results are unaffected.
- Introduction corrected: Tay's checkpoints use eight static and three time-series inputs; the
  five-plus-six layout with IP variability is Ho's.
- No change to the code described (`64dffb0`).

## 0.3.1 (13 December 2026)

- Commit messages cleaned and the commits re-recorded under the author's name only. Commit
  identifiers updated: `e897d6d` is now `98cd25c`, `36d2fb0` is now `69c6625` and `8e6ab73` is now
  `64dffb0`. File contents are identical, so all evidence applies unchanged.

## 0.3.0 (13 December 2026)

- Condensed from 47 to 18 pages so that later results can be added without the report growing
  unwieldy. Sections merged into eight: introduction, platform and baseline, defects, corrections
  and verification, validity and pilot design, findings and decisions, state representation and
  ablation plan, next steps and conclusion.
- Layout aligned with the proposal and literature review: a title block in place of the cover page,
  no version or status table, no contents, abbreviation or changelog pages; abbreviations are
  defined at first use. The statement on AI tools was removed.
- Prose rewritten in a formal register; lists and run-in labels reduced.
- The evidence register appendix now shows the summary table; full entries stay in
  `evidence/register.json`. Planned figures and the file inventory were removed from the PDF.
- No change to the code described (`64dffb0`) or to any reported value.

## 0.2.1 (13 December 2026)

- Commits re-recorded under the author's name. The corrections commit previously cited as
  `816db80` is now `64dffb0`; its files are identical, so all evidence recorded against it applies
  unchanged. Commit identifiers updated throughout.

## 0.2.0 (13 December 2026)

- Restructured to match the research proposal and literature review: title page, abstract,
  statement on AI tools, lists of figures and tables, abbreviations and notation.
- Research background rewritten with the adaptive-MTD and state-representation literature; IEEE
  reference style (IEEEtran); bibliography aligned with the literature review.
- New figures: reproduction workflow, reward/observation separation, defect dependencies.
- Documented the terminal-transition edge case near the horizon.
- Compiled PDF kept as `MTDShield_technical_report.pdf` (stable name; version on the title page).
- No change to the code described (`64dffb0`).

## 0.1.0 (13 December 2026)

- First version of the report, at repository commit `64dffb0`.
- Sections 1-15 and appendices A-E.
- Evidence register F-01 to F-30 plus verification entries, kept in `evidence/register.json`.
- New diagnostics: BatchNorm mechanism check (synthetic data), IP variability, attack type withheld,
  historical equivalence across `5c0d8e5`, `69c6625` and `64dffb0`.
- New finding F-26: `baseline_reproduction.md` disagrees with its committed comparison artefacts for
  interval 200 (201 vs 284 trials; 45 vs 44 consistent).
- No training or pilot results: the pilot awaits supervisor approval.
