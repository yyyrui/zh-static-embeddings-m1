"""實驗 2：比較 老師 / 純蒸餾 / tokenlearn 訓練後 三個模型在中文句子相似度上的表現。

用法：python 02_eval.py
評測集：LCQMC test（和實驗 1 相同的前 2000 組）+ 完整 12500 組。
"""
import time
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
    "TL-維基+知乎": "models/bge-small-zh-tl-mix",
}


def cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def score(encode, s1, s2, labels):
    t = time.perf_counter()
    e1, e2 = encode(s1), encode(s2)
    dt = time.perf_counter() - t
    return spearmanr(cos(e1, e2), labels).correlation, 2 * len(s1) / dt


def dir_mb(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e6


def main():
    ds = load_dataset("C-MTEB/LCQMC", split="test")
    s1, s2, labels = list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"])
    print(f"LCQMC test：{len(s1)} 組句子對\n")

    teacher = SentenceTransformer(TEACHER, device="mps")
    r_t, v_t = score(lambda x: teacher.encode(x, batch_size=64), s1, s2, labels)
    print(f"{'模型':<12}{'Spearman':>10}{'保留':>8}{'句/秒':>12}{'大小MB':>9}")
    print(f"{'老師(bge)':<12}{r_t:>10.4f}{'100%':>8}{v_t:>12,.0f}{'—':>9}")

    for name, path in STUDENTS.items():
        if not Path(path).exists():
            print(f"{name:<12}（尚未產生：{path}）")
            continue
        m = StaticModel.from_pretrained(path)
        r, v = score(m.encode, s1, s2, labels)
        print(f"{name:<12}{r:>10.4f}{r / r_t * 100:>7.1f}%{v:>12,.0f}{dir_mb(path):>9.1f}")


if __name__ == "__main__":
    main()
