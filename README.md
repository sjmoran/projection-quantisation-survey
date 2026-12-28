# Projection, Quantisation, and Organisation: benchmark code

Scripts and result artifacts behind the measurements in

> S. Moran, "Projection, Quantisation, and Organisation: A Survey of Compact-Code Similarity Search,"
> *IEEE Transactions on Knowledge and Data Engineering*, 2026 (accepted).

Everything is under [`benchmark/`](benchmark/); start with [`benchmark/README.md`](benchmark/README.md).
`supp/` holds the LaTeX macros the scripts generate, which the paper quotes.

The reusable benchmark package is [BitBudget](https://github.com/sjmoran/bitbudget)
(`pip install bitbudget`), with a community leaderboard at <https://sjmoran.github.io/bitbudget/>.

Notes:

- Datasets are not included (about 4.4 GB). `benchmark/run_all.sh` downloads and regenerates them.
- `benchmark/verify_tables.py` checks the paper's tables against the committed artifacts. It reads the
  paper's LaTeX source, which is not part of this repository, so it does not run here as is.
