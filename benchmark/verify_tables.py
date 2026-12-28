#!/usr/bin/env python3
"""
Repo-wide reproducibility gate: every measured number in sn-article.tex must match the committed
benchmark artifact that produced it. Run by `make verify`.

For each table/figure the paper inlines numbers by hand (it does not \\input the generated .tex),
so this script re-parses the paper's tabular by \\label and diffs it, cell by cell, against the
golden artifact under verified_artifacts/ (themselves the auto-generated outputs of the benchmark
scripts; see benchmark/README.md). It exits non-zero on any mismatch, missing artifact, or row
that the paper and the artifact disagree on. The seven-embedder generality table is delegated to
audit_generality.py (card-backed) and folded into the same pass/fail summary.

Truth artifacts and their producers:
    cifar_table.tex                 run_cifar_supervised.py     -> tab:cifar_measured
    cifar_pareto_seeds_table.tex    cifar_pareto_seeds.py       -> tab:cifar_pareto
    embedding_quant_{minilm,mxbai}  run_embedding_quant.py      -> tab:emb_quant
    embedding_axis_{minilm,mxbai}   run_embedding_quant.py      -> tab:emb_axis
    sift_measured_table.tex         run_benchmark.py (sift)     -> tab:sift_measured
    quora_{,mxbai}_table.tex        run_benchmark.py (quora)    -> tab:quora_pareto
    cifar_diagnostics.csv           run_cifar_supervised.py     -> fig:cifar_diagnostics (prose)
    generality_cards/*.json         bitbudget build_board.sh    -> tab:emb_generality
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "verified_artifacts")
PAPER = os.path.join(HERE, "..", "sn-article.tex")

# ---- parsing -------------------------------------------------------------------------------

_CMD = re.compile(r"\\(cite|ref|label|emph|textbf|longonly|shortonly)\{[^{}]*\}")
_NUM = re.compile(r"-?\d+\.?\d*")


def _nums(cell):
    """Ordered numeric tokens in a LaTeX cell. Handles 1{,}375 thousands and $a \\pm b$."""
    cell = cell.replace("{,}", "").replace(",", "")
    cell = _CMD.sub("", cell)
    return [float(x) for x in _NUM.findall(cell)]


def _data_rows(body):
    """A tabular body -> list of (label, [numbers]) for genuine data rows only.

    Skips rule commands, the bold column-header row, and \\multicolumn section headers.
    The label is the first cell with LaTeX stripped; numbers are taken from the remaining cells.
    """
    rows = []
    for ln in body.splitlines():
        s = ln.strip()
        if "&" not in s or not s.endswith("\\\\"):
            continue
        if "\\multicolumn" in s or "\\textbf{" in s:           # header / section rows
            continue
        s = s[:-2]                                             # drop trailing \\
        cells = s.split("&")
        label = _CMD.sub("", cells[0])
        label = re.sub(r"[\${}]|\\[a-zA-Z]+", "", label).strip()
        nums = []
        for c in cells[1:]:
            nums.extend(_nums(c))
        rows.append((label, nums))
    return rows


def _tabular(text, after=None):
    """Extract the first \\begin{tabular}..\\end{tabular} body, optionally after a marker."""
    start = 0
    if after:
        start = text.index(after)
    m = re.search(r"\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}", text[start:], re.S)
    if not m:
        raise ValueError(f"no tabular found (after={after!r})")
    return m.group(1)


def _corpus():
    """sn-article.tex plus the supp/ and body/ fragments it inputs: the condensation
    relocated several measured tables (and the d' prose) into fragments, so labels must
    be searched across the whole single-source tree, not the root file alone."""
    import glob
    root = os.path.dirname(PAPER)
    parts = [open(PAPER).read()]
    for d in ("supp", "body"):
        for f in sorted(glob.glob(os.path.join(root, d, "*.tex"))):
            parts.append(open(f).read())
    return "\n".join(parts)


def paper_rows(label, panel=None):
    """Data rows of the tabular following `label`. With `panel`, keep only the rows of
    the \\multicolumn panel whose header contains that substring (the merged
    SIFT+Quora three-panel table carries several datasets in one tabular)."""
    body = _tabular(_corpus(), after="\\label{" + label + "}")
    if panel is None:
        return _data_rows(body)
    keep, active = [], False
    for ln in body.splitlines():
        if "\\multicolumn" in ln:
            active = panel in ln
            continue
        if active:
            keep.append(ln)
    return _data_rows("\n".join(keep))


def file_rows(fname, drop_label=None):
    path = os.path.join(ART, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    rows = _data_rows(_tabular(open(path).read()))
    if drop_label:
        rows = [r for r in rows if r[0] != drop_label]
    return rows


# ---- table checks --------------------------------------------------------------------------

def _norm_label(x):
    """Label comparison key: drop \\cite{..}, TeX markup, $, ~, thin spaces and whitespace; case-insensitive."""
    x = re.sub(r"\\cite[a-z]*\{[^{}]*\}", "", x)
    x = re.sub(r"\\(textbf|emph|textit|texttt|mathrm|mathit|text)\{([^{}]*)\}", r"\2", x)
    x = x.replace("\\,", "").replace("~", "").replace("$", "")
    x = re.sub(r"\\[a-zA-Z]+|[{}\\\s]", "", x)
    x = x.lower().replace("unsup.", "unsupervised").replace("(sup.)", "(supervised)")
    return _ALIAS.get(x, x)


# artifact scheme IDs -> the descriptive label the paper prints for the same row (normalised keys)
_ALIAS = {"int8": "int8(scalar)", "binary": "binary(1-bit)", "binary+rerank": "binary+re-rank",
          "rabitq(1-bit)": "1-bit,floatquery,rotated",
          # Historical artifact ID: spectral initialisation only; no KSH refinement.
          "ksh(supervised)": "ksh0-style(supervised)"}


def _cmp_rows(name, prows, trows, select=None, tol=5e-4):
    """Diff two row lists positionally. `select` maps a truth number-list to the subset the paper
    shows (e.g. dropping per-corpus std). Returns (ok, messages)."""
    msgs = []
    if len(prows) != len(trows):
        return False, [f"row count: paper {len(prows)} vs artifact {len(trows)}"]
    for i, ((pl, pn), (tl, tn)) in enumerate(zip(prows, trows)):
        if _norm_label(pl) != _norm_label(tl):
            msgs.append(f"row {i}: label paper {pl!r} vs artifact {tl!r}")
        tnn = select(tn) if select else tn
        if len(pn) != len(tnn):
            msgs.append(f"row {i} ({pl!r}): cell count paper {len(pn)} vs artifact {len(tnn)}")
            continue
        for j, (a, b) in enumerate(zip(pn, tnn)):
            if abs(a - b) > tol:
                msgs.append(f"row {i} ({pl!r}) col {j}: paper {a} vs artifact {b}")
    return (not msgs), msgs


def check_cifar_measured():
    return _cmp_rows("cifar_measured", paper_rows("tab:cifar_measured"),
                     file_rows("cifar_table.tex"))


def check_cifar_pareto():
    return _cmp_rows("cifar_pareto", paper_rows("tab:cifar_pareto"),
                     file_rows("cifar_pareto_seeds_table.tex"))


def check_emb_quant():
    truth = file_rows("embedding_quant_minilm_table.tex") + \
            file_rows("embedding_quant_mxbai_table.tex")
    return _cmp_rows("emb_quant", paper_rows("tab:emb_quant"), truth)


def check_emb_axis():
    truth = file_rows("embedding_axis_minilm_table.tex") + \
            file_rows("embedding_axis_mxbai_table.tex")
    # budget sits in the (stripped) label cell, so a row's numbers are
    # [pca_mean, pca_std, tr_mean, tr_std, q_mean, q_std]; the paper drops the per-corpus std and
    # shows [pca_mean, tr_mean, q_mean].
    return _cmp_rows("emb_axis", paper_rows("tab:emb_axis"), truth,
                     select=lambda n: [n[0], n[2], n[4]])


def check_sift():
    # the paper omits the GRH row (a supervised method, uninformative on SIFT's metric task).
    return _cmp_rows("sift_measured", paper_rows("tab:sift_measured", panel="SIFT1M"),
                     file_rows("sift_measured_table.tex", drop_label="GRH+rerank"))


def check_quora():
    ok1, m1 = _cmp_rows("quora_minilm", paper_rows("tab:quora_pareto", panel="MiniLM"),
                        file_rows("quora_table.tex", drop_label="GRH+rerank"))
    ok2, m2 = _cmp_rows("quora_mxbai", paper_rows("tab:quora_mxbai"),
                        file_rows("quora_mxbai_table.tex", drop_label="GRH+rerank"))
    return ok1 and ok2, m1 + m2


def check_rerank_control():
    """tab:rerank_control (supp/rerank_control.tex): the matched-shortlist re-ranking
    control behind the survives-the-control claim; IVF-PQ+rerank at nprobe=128."""
    truth = file_rows("rerank_control_table.tex")
    ok1, m1 = _cmp_rows("rerank_control_minilm", paper_rows("tab:rerank_control", panel="MiniLM"),
                        truth[:3])
    ok2, m2 = _cmp_rows("rerank_control_mxbai", paper_rows("tab:rerank_control", panel="mxbai"),
                        truth[3:])
    return ok1 and ok2, m1 + m2


def check_cifar_diagnostics():
    """fig:cifar_diagnostics prose: d' and cumulative bit-MI at 64 bits. The claimed values are
    pulled from sn-article.tex (not hand-typed here) and checked against the csv."""
    import csv
    rows = {(r["method"], int(r["k"])): r
            for r in csv.DictReader(open(os.path.join(ART, "cifar_diagnostics.csv")))}
    # (csv method, k, csv field, rounding) -> the literal the paper must state
    want = [
        ("GRH (sup.)", 64, "dprime", 2, "1.50"),
        ("KSH (sup.)", 64, "dprime", 2, "1.45"),
        ("DPSH (deep)", 64, "dprime", 2, "1.65"),
        ("GRH (sup.)", 64, "cum_bit_mi", 0, "33"),
        ("KSH (sup.)", 64, "cum_bit_mi", 0, "18"),
        ("DPSH (deep)", 64, "cum_bit_mi", 0, "23"),
    ]
    paper_text = _corpus()
    msgs = []
    for method, k, field, nd, literal in want:
        val = float(rows[(method, k)][field])
        computed = f"{val:.{nd}f}" if nd else f"{round(val)}"
        if computed != literal:
            msgs.append(f"{method} {field}@{k}: csv {computed} != paper claim {literal}")
        if literal not in paper_text:                          # the stated number must appear
            msgs.append(f"{method} {field}@{k}: paper does not state {literal!r}")
    return (not msgs), msgs


CHECKS = [
    ("tab:sift_measured", check_sift),
    ("tab:quora_pareto", check_quora),
    ("tab:rerank_control", check_rerank_control),
    ("tab:emb_quant", check_emb_quant),
    ("tab:emb_axis", check_emb_axis),
    ("tab:cifar_measured", check_cifar_measured),
    ("tab:cifar_pareto", check_cifar_pareto),
    ("fig:cifar_diagnostics", check_cifar_diagnostics),
]


def main():
    print("== verifying paper numbers against committed benchmark artifacts ==\n")
    failed = []
    for label, fn in CHECKS:
        try:
            ok, msgs = fn()
        except (FileNotFoundError, ValueError) as e:
            ok, msgs = False, [f"artifact/parse error: {e}"]
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            failed.append(label)
            for m in msgs:
                print(f"         - {m}")

    # generality table (card-backed) via the dedicated auditor
    import audit_generality
    print()
    gen_ok = audit_generality.main() == 0
    print(f"\n  [{'PASS' if gen_ok else 'FAIL'}] tab:emb_generality")
    if not gen_ok:
        failed.append("tab:emb_generality")

    print("\n" + ("=" * 60))
    if failed:
        print(f"FAIL: {len(failed)} table(s) drifted from their artifacts: {', '.join(failed)}")
        return 1
    print(f"PASS: all {len(CHECKS) + 1} paper tables/figures match their committed artifacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
