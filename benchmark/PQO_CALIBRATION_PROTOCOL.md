# Shared threshold-calibration control — 5 October 2026

This protocol is written before running the control. The reviewer audit identified
that centred random projections used the complete database mean, whereas ITQ used
the mean of its fixed 100,000-vector training subsample. The earlier values remain
archived. No significance or direction of change is predicted.

## Target and controls

Re-evaluate random projections using exactly the ITQ calibration sample and mean,
on the complete SIFT1M and Quora/MiniLM databases and the same 10,000 held-out
queries. Use all five original random-direction seeds (0–4), D sign bits, an
exhaustive scan, and the original full-precision exact top-ten ground truth.
The calibration sample is `pqo_rqs.sample(xb,100000,seed=0)`, unchanged across
ITQ seeds; only the ITQ rotation initialisation varies with its seed.

The common input-space mean is applied before both random and learned directions.
Thus the shared *calibration sample, input-space mean and threshold-placement
policy* are fixed. Projected numerical thresholds depend on the directions;
this is a conditional comparison under a common calibration policy, not a claim
that the realised quantiser is mathematically unchanged.

For each random seed evaluate symmetric Hamming scoring and asymmetric real-query
scoring of the same signs, both native top-ten and full-precision re-ranking of
the top-100. Use the existing scoring and re-ranking implementations. Native
top-ten and top-100 are separate searches, preserving their Hamming tie behaviour.
Asymmetric signs are represented by float32 values, as in the original table;
nominal D/8 bytes is not their measured storage. This control does not benchmark
latency or resident memory. Run datasets sequentially with one search thread.

## Provenance and reuse

Record database, query, exact-ground-truth, calibration-selection, common-mean,
full-mean, random-projection and code hashes; library versions; protocol, runner,
dependency and archive hashes. Verify the common mean exactly equals the cached
seed-zero ITQ mean. Reuse the original ITQ/ITQ-zero and random-zero CSV values only
after metadata checks. Recompute cached ITQ seed-zero symmetric per-query hits
and random full-mean seed-zero symmetric hits, requiring exact equality with
the archived bootstrap arrays and agreement with the archived CSV aggregate.
Also reproduce ITQ-zero seed zero. These checks establish compatibility with the
stored evidence, not a claim that legacy archives originally contained hashes.
Original PCA is retained as a separately flagged full-database-calibration row.

## Estimands and reporting

Report each of the five fresh random-seed recalls, mean and sample standard
deviation. Compare the common-calibration random means against the original
full-database-calibration random means and report the maximum absolute change
across seeds for every scoring/re-ranking setting.

For seed-zero symmetric scoring, report the paired per-query difference between
the validated archived ITQ and newly evaluated random common-mean codes, and the
paired difference between random common-mean and validated random full-mean
codes. Use 5,000 query-bootstrap samples, seed zero, with 95% percentile intervals.
Intervals condition on that direction seed, the fixed database and calibration;
they do not quantify uncertainty across independently sampled corpora or models.

Recompute the threshold-first share as
`(random_common_mean - random_zero)/(ITQ_mean - random_zero)`, separately for
symmetric native recall and re-ranking. The denominator uses the original ITQ
under this very same calibration. This is an order-dependent descriptive share,
not a unique additive causal allocation. Report the full zero/mean table so the
reverse order and interaction remain visible. Preserve all null/reversed results.
