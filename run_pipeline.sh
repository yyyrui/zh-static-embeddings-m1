#!/usr/bin/env bash
# 完整重現：蒸餾 → 標註 → tokenlearn 訓練 → 評測 → 畫圖
# 在 MacBook Air M1 8GB 上總共約 45 分鐘（大部分時間花在標註維基百科）。
set -euo pipefail
TEACHER=BAAI/bge-small-zh-v1.5
PY=${PY:-.venv/bin/python}

# 1. 純蒸餾（不需資料，約 40 秒）+ 前 2000 組 LCQMC 快速比較
$PY 01_distill_compare.py

# 2. 用老師模型標註文本（featurize）
$PY -m tokenlearn.featurize --model-name $TEACHER \
  --dataset-path wikimedia/wikipedia --dataset-name 20231101.zh --dataset-split train \
  --max-means 60000 --batch-size 32 --output-dir data/zhwiki_feat          # 約 28 分鐘
$PY -m tokenlearn.featurize --model-name $TEACHER \
  --dataset-path wangrui6/Zhihu-KOL --dataset-name default --dataset-split train --key INSTRUCTION \
  --max-means 60000 --batch-size 64 --output-dir data/zhihu_q_feat         # 約 2 分鐘

# 混合資料夾（檔名加前綴避免衝突）
mkdir -p data/mix
for f in data/zhwiki_feat/*; do ln -sf "../zhwiki_feat/$(basename "$f")" "data/mix/wiki_$(basename "$f")"; done
for f in data/zhihu_q_feat/*; do ln -sf "../zhihu_q_feat/$(basename "$f")" "data/mix/zhihu_$(basename "$f")"; done

# 3. 訓練（CPU；model2vec 在 torch>=2.8 會停用 MPS）。--vocab-size 0：不建新詞表，見 README
for pair in "zhwiki_feat:bge-small-zh-tokenlearn" "zhihu_q_feat:bge-small-zh-tl-zhihu" "mix:bge-small-zh-tl-mix"; do
  $PY -m tokenlearn.train --model-name $TEACHER --data-path "data/${pair%%:*}" \
    --save-path "models/${pair##*:}" --device cpu --vocab-size 0 --pca-dims 256
done

# 4. 評測 + 畫圖
$PY 02_eval.py
$PY 03_generalize.py
$PY make_chart.py
