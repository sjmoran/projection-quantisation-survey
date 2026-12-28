#!/usr/bin/env python3
"""
Embed a BEIR retrieval corpus with a sentence-transformer (TORCH-ONLY process, kept separate
from faiss to avoid the macOS OpenMP clash). Saves document and query embeddings, ids, and the
relevance judgements to data/beir_<dataset>[_<tag>].npz (+ a qrels JSON), for the numpy/faiss
evaluators (run_embedding_quant.py, run_benchmark.py --emb).

Usage:
    python embed_beir.py scifact                                    # default MiniLM, legacy filename
    python embed_beir.py scifact --model sentence-transformers/all-MiniLM-L6-v2 --tag minilm
    python embed_beir.py scifact --model mixedbread-ai/mxbai-embed-large-v1 --tag mxbai \
        --query-prompt "Represent this sentence for searching relevant passages: "

The --tag suffixes the output files so several embedders coexist; with no tag the legacy
data/beir_<dataset>.npz path is used. --query-prompt is prepended to queries only (asymmetric
retrieval models such as mxbai/nomic expect it); documents are left bare.
"""
import argparse
import json
import os
import shutil
import urllib.request
import zipfile

import numpy as np
from sentence_transformers import SentenceTransformer

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


def download_beir(name, data_dir):
    d = os.path.join(data_dir, name)
    if not os.path.isdir(d):
        os.makedirs(data_dir, exist_ok=True)
        z = os.path.join(data_dir, name + ".zip")
        if not os.path.exists(z):
            print(f"[beir] downloading {name}.zip")
            req = urllib.request.Request(BEIR_URL.format(name), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as r, open(z + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(z + ".part", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(data_dir)
    return d


def load_beir(name, data_dir, split="test"):
    d = download_beir(name, data_dir)
    corpus = {}
    with open(os.path.join(d, "corpus.jsonl")) as f:
        for line in f:
            o = json.loads(line)
            corpus[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
    queries = {}
    with open(os.path.join(d, "queries.jsonl")) as f:
        for line in f:
            o = json.loads(line)
            queries[o["_id"]] = o["text"]
    qrels = {}
    with open(os.path.join(d, "qrels", split + ".tsv")) as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.strip().split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    queries = {q: queries[q] for q in qrels if q in queries}      # only judged queries
    return corpus, queries, qrels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tag", default="", help="filename suffix so several embedders coexist")
    ap.add_argument("--query-prompt", default="", help="prepended to queries only (asymmetric models)")
    ap.add_argument("--device", default="cpu", help="cpu | mps (this is a torch-only process, "
                    "so MPS is safe here even though it clashes with faiss in the eval process)")
    ap.add_argument("--max-seq-length", type=int, default=0, help="truncate inputs to N tokens (0 = model default)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()

    data_dir = "data"
    corpus, queries, qrels = load_beir(a.dataset, data_dir, a.split)
    cids, qids = list(corpus), list(queries)
    print(f"[beir] {a.dataset}: {len(cids)} docs, {len(qids)} queries, model={a.model}, "
          f"tag={a.tag or '(none)'}, device={a.device}")

    model = SentenceTransformer(a.model, device=a.device, trust_remote_code=True)
    if a.max_seq_length:
        model.max_seq_length = a.max_seq_length
    demb = model.encode([corpus[c] for c in cids], batch_size=a.batch_size, show_progress_bar=True,
                        normalize_embeddings=True).astype(np.float32)
    qemb = model.encode([a.query_prompt + queries[q] for q in qids], batch_size=a.batch_size,
                        normalize_embeddings=True).astype(np.float32)

    suffix = f"_{a.tag}" if a.tag else ""
    cidset = set(cids)
    np.savez(f"data/beir_{a.dataset}{suffix}.npz", demb=demb, qemb=qemb,
             cids=np.array(cids), qids=np.array(qids))
    with open(f"data/beir_{a.dataset}{suffix}_qrels.json", "w") as f:
        json.dump({q: {d: s for d, s in qrels[q].items() if d in cidset} for q in qids}, f)
    print(f"[beir] saved data/beir_{a.dataset}{suffix}.npz  demb={demb.shape} qemb={qemb.shape}")


if __name__ == "__main__":
    main()
