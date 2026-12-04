# Research workflow

1. Define research questions, hypotheses and contributions; verify novelty against literature.
2. Record data provenance, license, consent, eligibility, units and outcome definitions. Never commit confidential data.
3. Prespecify inclusion criteria, missing-data strategy, assumptions and power justification.
4. Audit identifiers, duplicates, missingness and ranges. Do not remove valid extremes without justification.
5. Define holdout and design-aware folds; exclude outcome-derived and future information.
6. Analyze development data, establish dummy/statistical baselines and choose metrics.
7. Fit preprocessing and tune models inside training folds.
8. Freeze the model and evaluate the independent holdout; report uncertainty, subgroup sizes and external validation when available.
9. Record configurations, dataset hashes, software versions, seeds, hardware and limitations.
10. Report negative findings, deviations and limitations transparently.

## Learning levels

- Foundation: notebooks 01–04.
- Intermediate: notebooks 05–08.
- Advanced: notebooks 09–11.
- Research workflow: notebook 12, protocol templates and evaluation modules.

Specialist methods require checking estimands, assumptions and sampling design before use.
