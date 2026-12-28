# Correction to the repeated-build implementation, 5 October 2026

Recorded before running any corrected build. The original predictions, datasets,
seeds, effort settings and 0.01 tolerances in `PQO_BUILDS_PREREG.md` remain fixed.

## Defect and evidence

The first runner trained the scan's product quantiser with k-means seed `1000+s`
and HNSW's with `2000+s`. A synthetic reproduction with 10,000 vectors confirmed
that both the codebooks and encoded vectors differed. Consequently the saved
three SIFT builds at commit `ec95ad3` combine codebook variation with organisation
variation. They are not a test of H1's same-stored-codes condition.

## Correction and reporting

- Keep `results/pqo/builds_sift.json` unchanged as the legacy result. Report its
  three builds separately in the supplement; exclude them from B1--B4 decisions.
- Train one product quantiser per build (`1000+s`) and copy its codebook into
  HNSW. Prepare FAISS's symmetric-distance table, then add vectors in the same
  seeded permutation as before. Verify **every stored code** against the scan's
  code after undoing the insertion permutation. Fail the run on any mismatch.
- Re-run all three datasets and all three seeds. Use the separate filenames
  `builds_matched_<dataset>.json` and protocol identifier `shared-pq-v2`, so an old
  result can never be resumed as a corrected result. No successful or failed
  corrected build is selected based on its recall.
- Keep IVF-PQ's residual coding and its training seeds unchanged. It is
  intentionally a different quantiser from the shared scan/HNSW codebook.
- Save per-query hit counts, codebook/code hashes, dimensions, library versions,
  build thread count and runner hash with each completed build.
- Apply the original B1--B3 rules to the nine corrected cells. Report B4 means,
  minima and maxima for all three quantities. Three-build ranges describe build
  variation; they are not confidence intervals or a population noise bound.
- Add descriptive paired 95% percentile bootstrap intervals over the same 2,000
  queries within each build (5,000 resamples, seed 0). These cover query sampling
  conditional on that build, **not** uncertainty over builds. They do not change
  the pre-specified verdict rules and are labelled as a reporting addition.

The correction follows the stated H1 estimand; it was made after seeing the
legacy SIFT results, not before all data existed. The supplement must disclose
that chronology. The study remains three builds per dataset, FAISS on one machine.

FAISS implementation checked: `IndexHNSWPQ::train` in version 1.13.2 trains its
storage and calls `compute_sdc_table`:
<https://github.com/facebookresearch/faiss/blob/v1.13.2/faiss/IndexHNSW.cpp#L699>.
