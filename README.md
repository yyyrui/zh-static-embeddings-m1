# 中文靜態向量模型蒸餾：在 8GB MacBook Air 上做出快 300 倍的句向量模型

> **TL;DR (English)** — I distilled the Chinese sentence-embedding model `BAAI/bge-small-zh-v1.5` into a
> [Model2Vec](https://github.com/MinishLab/model2vec) static model on an 8 GB M1 MacBook Air, then improved it with
> [tokenlearn](https://github.com/MinishLab/tokenlearn). The student is **4.5× smaller and ~300× faster on CPU**, and
> keeps **92%** of the teacher's quality on LCQMC. The main finding: **matching the training corpus to the target domain
> mattered far more than the technique** — the same 60k texts gave +2.4 pts from Wikipedia but +12.2 pts from
> colloquial Zhihu questions. Every number below comes from scripts in this repo.

![quality retained per benchmark](results/retention.png)

## 這個專案在做什麼

句向量模型（embedding model）是 RAG、語意搜尋、去重複的基礎元件。但 Transformer 類的模型每句話都要跑一次神經網路，
放在手機、瀏覽器或便宜的 CPU 伺服器上會太慢。

[Model2Vec](https://github.com/MinishLab/model2vec) 的作法是把模型「攤平」成一張詞向量表：推論時只要查表再平均，
完全不用跑 Transformer。代價是品質下降，而且模型看不到詞序。

這個專案回答三個問題：

1. **中文能壓到什麼程度？** 速度、大小、品質各差多少？
2. **能不能用額外訓練（tokenlearn）把品質追回來？** 用什麼資料最有效？
3. **改進是真的嗎？** 換到其他領域的評測集還成立嗎？

所有實驗都在 **MacBook Air M1、8GB 統一記憶體**上完成，整條流程大約 45 分鐘。

## 結果

### 1. 壓縮效果（LCQMC 完整測試集，12,500 組句子對）

| 模型 | 大小 | 速度（句/秒） | Spearman | 品質保留 |
|---|---|---|---|---|
| 老師 `bge-small-zh-v1.5`（M1 GPU / MPS） | 95.8 MB | ~1,900 | 0.722 | 100% |
| 純蒸餾（不需要資料，40 秒） | 21.5 MB | ~430,000 | 0.574 | 79.5% |
| + tokenlearn，6 萬篇中文維基 | 21.5 MB | ~680,000 | 0.591 | 81.9% |
| **+ tokenlearn，6 萬個知乎問題** | **21.5 MB** | **~660,000** | **0.663** | **91.7%** |
| + tokenlearn，維基 + 知乎混合 | 21.5 MB | ~680,000 | 0.656 | 90.8% |

學生模型用 CPU、老師用 M1 GPU，速度差約 **230–360 倍**。學生模型之間的速度差異屬於量測誤差，它們的結構完全相同。

### 2. 泛化驗證（每個評測集最多 5,000 組；數字為相對老師的品質保留）

| 評測集 | 領域 | 老師 Spearman | 純蒸餾 | TL-維基 | **TL-知乎** | TL-混合 |
|---|---|---|---|---|---|---|
| LCQMC | 百度知道問句 | 0.717 | 79% | 82% | **92%** | 91% |
| BQ | 銀行客服問句 | 0.553 | 62% | 76% | **79%** | 79% |
| ATEC | 螞蟻金服客服 | 0.421 | 52% | 63% | 71% | **72%** |
| STS-B | 一般句子（翻譯） | 0.769 | 83% | 88% | **90%** | 90% |
| **平均** | | | 69% | 77% | **83%** | **83%** |

PAWS-X 也有測，但沒有列入平均：連老師都只有 0.097（接近隨機）。這個評測集專門考「同樣的詞、不同的語序」，
而靜態模型在設計上就看不到語序，所以所有學生都卡在 0.05。原始數字在 [`results/generalization.json`](results/generalization.json)。

## 發現

1. **資料領域比資料量重要。** 一樣 6 萬筆，維基百科只多 2.4 個百分點，知乎問題多了 12.2 個百分點。
   評測的對象是口語短句，訓練資料也應該是口語短句。
2. **混進不對題的資料會稍微拉低表現。** 維基 + 知乎（12 萬筆）在 LCQMC 上反而略低於只用知乎（6 萬筆）。
3. **改進可以泛化，但專業領域仍然最弱。** 知乎版在 4 個評測集裡都明顯贏過純蒸餾和維基版，其中 3 個是所有版本最高
   （BQ 與混合版幾乎打平，ATEC 則是混合版略高）。不過金融客服（ATEC、BQ）
   只保留 71–79%，因為「花唄 / 借唄」這種一字之差就決定語意的情況，詞向量平均很難分辨。
4. **我刻意沒有用 LCQMC 的訓練集來訓練。** 那樣分數會更好看，但就分不清是「模型變好」還是「背到考題分布」。

## 踩到的坑（工程筆記）

| 問題 | 原因 | 處理 |
|---|---|---|
| tokenlearn 在 M1 上無法用 GPU 訓練 | model2vec 0.13 在 `torch>=2.8` 會主動停用 MPS（已知效能退化） | 改用 CPU。靜態模型運算量小，每個 epoch 約 12 秒 |
| tokenlearn 預設的建詞表不適合中文 | `create_vocab` 以空白斷詞，中文會整句變成一個「詞」 | 用 `--vocab-size 0` 沿用老師的 WordPiece 詞表 |
| 讀知乎資料集失敗 | `featurize` 的 `--dataset-name` 預設為 `en`（給 C4 用） | 明確指定 `--dataset-name default` |
| PAWS-X 分數變成 `nan` | 句子的 token 全不在詞表時，靜態模型輸出零向量，餘弦相似度除以零 | 正規化時加上 `1e-9` |
| 標註完成後程式不會結束 | `multiprocess` 套件在 Python 3.12 結束時的清理錯誤 | 結果已完整寫入，不影響。背景執行後確認檔案數即可 |

## 如何重現

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_pipeline.sh        # M1 8GB 約 45 分鐘
```

| 檔案 | 內容 |
|---|---|
| `01_distill_compare.py` | 純蒸餾，並和老師做快速比較 |
| `02_eval.py` | LCQMC 完整測試集：品質、速度、大小 |
| `03_generalize.py` | 5 個 C-MTEB 中文評測集，輸出 `results/generalization.json` |
| `make_chart.py` | 從 JSON 畫出上方的圖 |
| `run_pipeline.sh` | 從頭到尾的完整流程，包含 tokenlearn 的標註與訓練指令 |

使用的資料與模型：老師模型 [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5)；
訓練文本 [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia)（`20231101.zh`）與
[`wangrui6/Zhihu-KOL`](https://huggingface.co/datasets/wangrui6/Zhihu-KOL)（只用問題欄位）；
評測集來自 [C-MTEB](https://huggingface.co/C-MTEB)。本 repo 不包含任何資料與模型權重，執行腳本時會自動下載。

## 限制

- 只用 Spearman 相關係數評估句子相似度，沒有測檢索（retrieval）或分類任務。
- 每個設定只跑一次，沒有多個隨機種子，所以 1 個百分點以內的差距不應視為顯著。
- 知乎資料約有 23% 的重複問題（同一個問題底下有多個回答），沒有去重。

## 下一步

- 加入金融、客服領域的文本，看 BQ / ATEC 能不能拉到 85% 以上
- 換更強的老師（`bge-base-zh-v1.5`）
- 把學生模型量化成 float16 或 int8，體積可再減半以上
- 補上檢索任務的評測（例如 C-MTEB 的 T2Retrieval）

## 致謝

實驗設計、程式與報告是和 [Claude Code](https://claude.com/claude-code)（Anthropic）協作完成的。
