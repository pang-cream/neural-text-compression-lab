# 字节和 Unicode 字符的对照

原始实验训练和恢复使用的模型输入是全局块号和块内位置。全局块号的高位、低位各有一张嵌入表，两个嵌入与块内位置嵌入相加后送入单层 BiLSTM。原文是训练标签。字节模式的 256 个 ID 覆盖 00–FF，“中”按 UTF‑8 得到三个 ID，十六进制为 E4 B8 AD。Padding 256 仅在训练末块使用。字符模式每个 Unicode 码点一个 ID，保留换行、标点、繁简等区别，对异常 UTF‑8 使用可逆的 `surrogateescape`。 [Tokenizer 代码](tokenizer.py) · 字节映射（`work/tokenizer/raw-byte.json`）

## 全文统计

正式语料 108,968,229 字节，按 Unicode 码点切分得到 41,378,988 个 token、14,401 种字符。平均每个字符 2.63 字节，字符序列短 62.03%。该语料最常见的字节 E5 占 8.991%，最常见的字符“，”占 3.259%。此前 H256 长训的全文字节预测准确率约 8.85%，低于始终猜 E5 的基线。

直接用 zstd -3 压缩 UTF‑8 字节，带文件清单是 50,162,261 B。把文本可逆地换成 16 位字符 ID 后，zstd -3 数据流为 48,670,617 B，另有 57,604 B 的 32 位码点词表，计入同样的文件清单后约为 50,273,073 B。全文码点编码已逐字节往返验证。 全文统计 JSON（`work/reports/tokenizer-pilot/tokenization-stats.json`）

## BiLSTM 小样本

在本机 i7-13700 上用 4 个 CPU 线程，测试 64 篇共 1,351,637 字节的完整文章。两组都训练 6 轮，隐藏维度 32、batch 128、部署 FP32。字节块长 64，字符块长 24，使两组每块覆盖的原始字节数相近。字符输出 ID 分成两个小类别头，每头 69 类。两组的 XOR 纠错流均由 zstd -3 压缩，归档计入权重、词表、纠错流和头部。两个归档均在新进程用固定精度恢复，并逐字节核对 64 个文件。

| 表示 | token 数 | 权重 B | 词表 B | 纠错流 B | 归档 B | 完整恢复 MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 字节 | 1,351,637 | 134,528 | 0 | 610,567 | 753,746 | 3.70 |
| Unicode 码点 | 507,713 | 157,096 | 18,952 | 740,935 | 925,643 | 6.31 |
| 原始字节 zstd -3 | — | 0 | 0 | 596,630 | 605,148 | — |

字符版在这次 CPU 实验中恢复快约 70.5%，归档大约 22.8%。纠错前的预测准确率分别为 8.93% 字节和 1.79% 字符，指标分母对应各自的 token。结果适用于当前从地址预测 token、再对 token ID 做 XOR 的方案。两种模型的全文 SHA-256 均为 `cb58565bd03221572cf5950bad4c9a20c6d41abb4acbdc9bc6d44789eed18779`。

```bash
python tokenizer_ab.py compare work/data/wiki64 work/reports/tokenizer-rerun --epochs 6 --threads 4
python tokenizer_ab.py decode work/reports/tokenizer-rerun/codepoint.bltok work/restored/char-pilot
python codec.py verify work/data/wiki64 work/restored/char-pilot
```

小样本 JSON（`work/reports/tokenizer-pilot/comparison.json`）
