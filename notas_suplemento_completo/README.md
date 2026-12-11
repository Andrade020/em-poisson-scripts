# Complete supplementary notes (author's archive)

Author: Lucas Rafael de Andrade.

This folder keeps the complete version of the supplementary notes written for the staffing
manuscript. The material in Sections S3 to S6 is not part of the journal submission. The submitted
supplement keeps only the asymptotic result and its proof, plus further staffing results. This
archive is a dated, public record of the full material:

- S1–S2 and the proof appendix: models, and the asymptotic theory of the penalized estimator of
  Guigues et al. (2026), Scientific Reports 16:19120, under different scalings of the penalty
  weights.
- S3: EM algorithms for the penalized estimator and for the population-allocation estimator.
- S4: solver comparisons, on synthetic data and on real data.
- S5: checks on other datasets (New York, Chicago, Seattle, DATATRAN).

Files:

- `suplemento_completo.pdf`: the compiled notes, 18 pp.
- `fontes/`: the LaTeX sources. Run `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` on
  `supplement.tex`.

The scripts behind S4–S5 are in the folder `dados/` of this repository.

Note on the population-allocation model (S1 and S3): equations (20)–(21) of Guigues et al. (2026),
as printed, include the exposure term exp(−λD) inside u and add N·D again in ℓ̂4 and its gradient.
The notes work with the objective given in equation (7) of these notes, in which exposure enters once.
