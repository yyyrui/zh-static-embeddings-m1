"""實驗 1：把中文向量模型蒸餾成 model2vec 靜態模型，並比較速度、大小、品質。

老師模型：BAAI/bge-small-zh-v1.5（約 24M 參數，Transformer）
學生模型：model2vec 靜態向量（查表 + 平均，不跑 Transformer）
評測：LCQMC 測試集（中文句子對是否同義），用 Spearman 相關係數衡量。
"""
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from model2vec import StaticModel
from model2vec.distill import distill

TEACHER = "BAAI/bge-small-zh-v1.5"
OUT = Path("models/bge-small-zh-m2v")
N_EVAL = 2000


def cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def evaluate(name, encode, s1, s2, labels):
    t = time.perf_counter()
    e1, e2 = encode(s1), encode(s2)
    dt = time.perf_counter() - t
    rho = spearmanr(cos(e1, e2), labels).correlation
    speed = 2 * len(s1) / dt
    print(f"{name:<12} Spearman={rho:.4f}  速度={speed:,.0f} 句/秒  耗時={dt:.2f}s")
    return rho, speed


def dir_mb(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e6


def main():
    print("載入評測資料 LCQMC ...")
    ds = load_dataset("C-MTEB/LCQMC", split="test").select(range(N_EVAL))
    s1, s2, labels = list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"])

    print(f"\n[1/3] 蒸餾 {TEACHER} → model2vec ...")
    t = time.perf_counter()
    student = distill(model_name=TEACHER, pca_dims=256)
    student.save_pretrained(str(OUT))
    print(f"蒸餾完成，用時 {time.perf_counter() - t:.1f}s，存到 {OUT}（{dir_mb(OUT):.1f} MB）")

    print("\n[2/3] 載入老師模型 ...")
    teacher = SentenceTransformer(TEACHER, device="mps")

    print("\n[3/3] 評測（前 %d 組句子對）" % N_EVAL)
    r_t, v_t = evaluate("老師(bge)", lambda x: teacher.encode(x, batch_size=64), s1, s2, labels)
    r_s, v_s = evaluate("學生(m2v)", lambda x: student.encode(x), s1, s2, labels)

    print("\n=== 結果 ===")
    print(f"品質保留：{r_s / r_t * 100:.1f}%（學生 / 老師）")
    print(f"速度提升：{v_s / v_t:.0f} 倍（學生在 CPU，老師在 M1 GPU）")


if __name__ == "__main__":
    main()
