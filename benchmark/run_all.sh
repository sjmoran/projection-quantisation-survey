#!/usr/bin/env bash
# End-to-end driver for the paper's "A Reproducible Measurement" section.
# Each torch stage (embed / extract) runs in its own process, separate from the
# numpy/faiss evaluation stages, because torch+faiss share OpenMP and crash together
# on macOS. Safe to re-run: embedding/feature steps skip if their .npz already exists
# only where the scripts implement caching; otherwise they recompute.
set -e
cd "$(dirname "$0")"
mkdir -p results data
python3 -c "import platform,sys; print('machine:',platform.platform(),'| python',sys.version.split()[0])" > results/machine.txt

ML="sentence-transformers/all-MiniLM-L6-v2"
MX="mixedbread-ai/mxbai-embed-large-v1"
PROMPT="Represent this sentence for searching relevant passages: "
DS="scifact nfcorpus arguana fiqa"

echo "[1/3] recall-latency-memory (SIFT1M) ..."
python3 run_benchmark.py --dataset sift-128-euclidean || echo "  (skipped)"

echo "[2/3] embedding compression (BEIR: $DS) ..."
for ds in $DS; do
  python3 embed_beir.py "$ds" --model "$ML" --tag minilm
  python3 embed_beir.py "$ds" --model "$MX" --tag mxbai --query-prompt "$PROMPT" --batch-size 32
done
python3 run_embedding_quant.py $DS --tag mxbai     # Matryoshka model: fair truncation baseline
python3 run_embedding_quant.py $DS --tag minilm    # 384-d robustness check
# lens-as-predictor Pareto on a modern embedding corpus, if a quora embedding exists
if [ -f data/beir_quora_minilm.npz ]; then
  python3 run_benchmark.py --emb data/beir_quora_minilm.npz || true
fi

echo "[3/3] supervised hashing (CIFAR-10) ..."
python3 extract_cnn_features.py
# Deep (DPSH) baseline: a TORCH-ONLY process (separate from the faiss evaluation below). It
# trains a hash head on the SAME frozen features and label split as GRH/KSH, so the deep row
# isolates the hashing objective. Seeds 0-2 at 64 bits feed the Pareto seed sweep; seed 0 at
# 16/32/64 feeds the mAP table. Skips automatically once the codes exist.
[ -f results/deep_codes_64_seed2.npz ] || python3 train_deep_hash.py --bits 16 32 64 --seeds 0
[ -f results/deep_codes_64_seed2.npz ] || python3 train_deep_hash.py --bits 64 --seeds 1 2
python3 run_cifar_supervised.py --features cnn --diagnostics --deep   # GRH/KSH + DPSH deep row
python3 plot_diagnostics.py
python3 cifar_pareto_seeds.py   # supervised + deep codes vs float/PQ at matched bytes (3 seeds)

echo "DONE. Generated tables/figures:"
ls -1 results/*_table.tex ../figs/cifar_diagnostics.pdf 2>/dev/null
