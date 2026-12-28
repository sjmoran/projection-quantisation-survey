#!/usr/bin/env python3
"""
Audit tab:emb_generality against the released BitBudget board cards.

Reconstructs the four reported columns (float nDCG@10, 1-bit zero-threshold % of float,
1-bit mean-threshold % of float, 1-bit + re-rank % of float) from each embedder's card
aggregate, and diffs them against the values printed in sn-article.tex. No hand-typed
numbers: the PAPER dict below is read straight from the table so the diff is honest.
"""
import json
import os

CARDS = os.environ.get("BITBUDGET_CARDS",
                       os.path.join(os.path.dirname(__file__), "generality_cards"))

# (card file, paper label, paper dim, float, zero-theta, mean-theta, rerank)
PAPER = [
    ("card_openai-3-large.json", "text-embedding-3-large", 3072, 0.543, 99, 97, 100),
    ("card_openai-3-small.json", "text-embedding-3-small", 1536, 0.508, 96, 96, 100),
    ("card_mxbai.json",          "mxbai-embed-large",      1024, 0.528, 93, 94, 100),
    ("card_bge-base.json",       "bge-base-en-v1.5",        768, 0.523, 89, 90, 100),
    ("card_gte-base.json",       "gte-base",                768, 0.517, 87, 93, 100),
    ("card_minilm.json",         "all-MiniLM-L6-v2",        384, 0.444, 89, 87, 100),
    ("card_e5-base.json",        "e5-base-v2",              768, 0.461, 53, 86, 90),
]

METHOD = {"float": "float32", "zero": "binary", "mean": "binary-mean", "rerank": "binary+rerank"}


def agg(card, method):
    for r in card["aggregate"]:
        if r["method"] == method:
            return r
    raise KeyError(method)


def main():
    print(f"cards: {CARDS}\n")
    hdr = f"{'embedder':24s} {'dim':>5} {'float':>14} {'zeroθ%':>14} {'meanθ%':>14} {'rerank%':>12}"
    print(hdr); print("-" * len(hdr))
    ok = True
    for fn, label, dim, p_float, p_zero, p_mean, p_rerank in PAPER:
        card = json.load(open(os.path.join(CARDS, fn)))
        c_float = agg(card, "float32")["ndcg"]
        c_zero = agg(card, "binary")["pct_float"]
        c_mean = agg(card, "binary-mean")["pct_float"]
        c_rerank = agg(card, "binary+rerank")["pct_float"]
        c_dim = card["dim"]

        def cell(paper, computed, rnd):
            nonlocal ok
            cr = round(computed) if rnd == 0 else round(computed, rnd)
            match = abs(cr - paper) <= (0.001 if rnd else 0)
            if not match:
                ok = False
            return f"{paper}->{cr}{'' if match else ' ✗MISMATCH'}"

        print(f"{label:24s} {dim:>5} "
              f"{cell(p_float, c_float, 3):>14} "
              f"{cell(p_zero, c_zero, 0):>14} "
              f"{cell(p_mean, c_mean, 0):>14} "
              f"{cell(p_rerank, c_rerank, 0):>12}"
              + (" | dim✗" if c_dim != dim else ""))
    print("\n" + ("ALL ROWS MATCH — table is backed by the BitBudget cards."
                  if ok else "MISMATCHES FOUND — see ✗ above."))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
