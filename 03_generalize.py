"""實驗 3：泛化能力。在多個中文句子相似度評測集上比較所有模型。

每個評測集最多取 5000 組，計算 Spearman（餘弦相似度 vs 標註分數）。
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from model2vec import StaticModel

TEACHER = "BAAI/bge-small-zh-v1.5"
STUDENTS = {
    "純蒸餾": "models/bge-small-zh-m2v",
    "TL-維基": "models/bge-small-zh-tokenlearn",
    "TL-知乎": "models/bge-small-zh-tl-zhihu",
    "TL-混合": "models/bge-small-zh-tl-mix",
}
# (資料集, 領域說明)
BENCHES = [
    ("C-MTEB/LCQMC", "百度知道問句"),
    ("C-MTEB/BQ", "銀行客服問句"),
    ("C-MTEB/ATEC", "螞蟻金服客服"),
    ("C-MTEB/PAWSX", "對抗性改寫"),
    ("C-MTEB/STSB", "通用句子(翻譯)"),
]
N_MAX = 5000


def cos(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return (a * b).sum(1)


def load_bench(path):
    for split in ("test", "validation"):
        try:
            ds = load_dataset(path, split=split)
            break
        except Exception:
            continue
    else:
        return None
    ds = ds.select(range(min(N_MAX, len(ds))))
    return list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"], dtype=float), split


def main():
    models = {"老師": SentenceTransformer(TEACHER, device="mps")}
    for name, path in STUDENTS.items():
        models[name] = StaticModel.from_pretrained(path)

    results = {}
    for path, desc in BENCHES:
        data = load_bench(path)
        if data is None:
            print(f"跳過 {path}（載入失敗）")
            continue
        s1, s2, y, split = data
        row = {}
        for name, m in models.items():
            kw = {"batch_size": 64} if name == "老師" else {}
            row[name] = spearmanr(cos(m.encode(s1, **kw), m.encode(s2, **kw)), y).correlation
        results[(path.split("/")[1], desc, split, len(s1))] = row

    names = list(models)
    print("\n=== Spearman（括號內為相對老師的保留比例）===")
    print(f"{'評測集':<22}" + "".join(f"{n:>16}" for n in names))
    keep = {n: [] for n in names[1:]}
    for (b, desc, split, n), row in results.items():
        cells = f"{row['老師']:>16.4f}"
        for name in names[1:]:
            k = row[name] / row["老師"] * 100
            keep[name].append(k)
            cells += f"{row[name]:>9.4f}({k:4.0f}%)"
        print(f"{b + ' ' + desc:<22}{cells}")
    print(f"{'平均保留':<22}{'':>16}" + "".join(f"{np.mean(v):>15.1f}%" for v in keep.values()))

    Path("results").mkdir(exist_ok=True)
    out = [
        {"benchmark": b, "domain": desc, "split": split, "n_pairs": n, "spearman": {k: float(v) for k, v in row.items()}}
        for (b, desc, split, n), row in results.items()
    ]
    Path("results/generalization.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("已存到 results/generalization.json")


if __name__ == "__main__":
    main()
