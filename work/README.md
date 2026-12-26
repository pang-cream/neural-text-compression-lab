# 实验文件

下列路径相对项目的 `work/`。新克隆的源码仓库只包含这份说明，各目录会在运行时创建。随仓库提供的语料、权重和工具见[文件说明](../publication/RELEASE.md)。

| 目录 | 主要内容 |
| --- | --- |
| `data/wiki30m-normalized/` | 本轮目标 `wiki30m.txt`，UTF-8，占位符是 U+001E |
| `data/wiki30m/` | Hugging Face 原文，首篇 `00000000.txt`。逐篇来源、长度与哈希见清单（`data/manifests/wiki30m-source.json`） |
| `tokenizer/normalized/` | 词表和频数（`tokenizer/normalized/vocab.tsv`）、规则和摘要（`tokenizer/normalized/tokenizer.json`），实现见 [tokenizer.py](../tokenizer.py) |
| `weights/` | `bridge/` 是字符预测权重，`stream/` 是保留码流 GRU，在线末态未导出，其余按实验组织 |
| `archives/normalized/` | 完整归档 `.brg`，再压一层 zstd 的文件放在 `zstd/` |
| `delivery/round2/` | 可选的完整实验资料包目录。日常复现直接使用仓库中的 `dataset/`、`weights/` 和 `runtime/` |
| `data/wiki30m-pieces/` | 由 `bash publication/reproduce.sh inputs` 生成的归并片段 |
| `archives/unverified/` | 停止时尚未完成验收的候选，未列入结果 |
| `reports/normalized/` | 最终对比表（`reports/normalized/round2-overview.html`）、部署大小（`reports/normalized/round2-size.html`）、CSV（`reports/normalized/round2-overview.csv`）、每组 JSON 及 `.samples.html` |
| `reports/diagnostics/` | 量化和分项试验，不能据此判定全文无损 |
| `logs/` | 训练、SwanLab 和基准日志。在线模型的日志在 `benchmark/dense/` |
| `build/` | C++ / CUDA 二进制、外部依赖、`releases/` 下的匹配运行库和 `traces/` 下的编码临时文件 |
| `restored/` | 已还原的副本和基准的临时目录，独立解码要指定新目录 |

只查看目标开头的 300 个字符，可在本目录运行以下命令。

```bash
python -c 'print(open("data/wiki30m-normalized/wiki30m.txt", encoding="utf-8").read(300).replace(chr(30), "〈分隔〉"))'
head -20 ../dataset/tokenizer/vocab.tsv
```
