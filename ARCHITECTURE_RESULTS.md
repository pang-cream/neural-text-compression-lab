# 同语料共享模型的架构对照

同一份 11,693 篇中文文章共 108,968,229 字节。所有模型在同一语料上训练并测试重建，固定词表、64 字一块、保留一半锚点，预测另外 20,689,494 个字符。各训练组使用双 A5000、每卡 batch 1024、50 轮、AdamW 学习率 0.003 和 FP16 AMP。四组沿用同一个分解式字符输出头和纠错格式。

| 架构 | 设置 | 参数量 |
| --- | --- | ---: |
| 双向 BiLSTM | H64，两层 | 643,505 |
| 分块残差 MLP | 有序锚点展平，80 维瓶颈，一层残差混合 | 642,289 |
| 双向扩张卷积 | 96 通道，6 层三点卷积，扩张率 1、2、4、8、16、32 | 657,073 |
| 双向 Transformer | 宽度 96，两层，4 个头，前馈宽度 224 | 651,377 |

全输出准确率使用阈值 0，以全部待预测位置为分母。归档测试固定阈值 0.10，分别报告覆盖率、已输出准确率和全部待预测字符命中率。归档大小包含模型权重、字符词表、锚点压缩流、纠错流和文件清单。zstd -3 的同口径归档为 50,162,261 字节。

## 原始语料实测

| 架构 | 全输出准确率 | 阈值 0.10 的覆盖率 | 阈值 0.10 的全部命中率 | 归档 MB | 推理 B512 MB/s | 推理 B2048 MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双向两层 BiLSTM | 30.00% | 53.05% | 25.79% | 51.68 | 82.31 | 153.09 |
| 分块残差 MLP | 11.73% | 20.66% | 7.53% | 54.81 | 94.34 | 346.59 |
| 双向扩张卷积 | 29.13% | 50.50% | 24.68% | 51.89 | 49.66 | 71.99 |
| 双向 Transformer | 30.66% | 55.30% | 26.79% | 51.49 | 63.05 | 95.20 |

四组均从独立进程恢复全文并逐字节校验通过。吞吐取 4090 上预热后三次的中位数，含向主机回传预测结果。使用相同的推理路径重测了 BiLSTM。该时段 4090 还有其他显存占用，报告保留了每次计时。Transformer 在这四组中命中率最高、归档最小，BiLSTM 在命中率接近时速度更高。分块 MLP 的大 batch 推理最快，纠错流也最大。

[SwanLab 架构总表](https://swanlab.cn/@pang_cream/Interesting/runs/f1y81kji) · 本地对照表（`work/reports/architecture/summary.html`） · CSV（`work/reports/architecture/summary.csv`）

[MLP 全文恢复](https://swanlab.cn/@pang_cream/Interesting/runs/6l6cblo0) · [卷积全文恢复](https://swanlab.cn/@pang_cream/Interesting/runs/j018c56w) · [Transformer 全文恢复](https://swanlab.cn/@pang_cream/Interesting/runs/xvxe44it)

## 可逆合并分隔符

连续 Unicode 标点或空白归并成一个占位符。一串空格穿插换行也只占一个位置。分隔符字典、原分隔符序列和文件清单进入侧流，依照占位符顺序还原，保留原始标点、空格数和换行。

全文由 41,378,988 个字符缩为 39,630,696 个 token，缩短 4.23%。其中 4,406,432 个是占位符，占新序列的 11.12%。单独比较 zstd 时，归并表示连同字典、侧流及清单共 49,449,281 字节，比直接压原文节省 712,980 字节。此试验已在整份语料上还原原字节。 分隔符统计及示例（`work/reports/architecture/separators.json`）

归并版与原文版沿用同一 Transformer 架构、50 轮和每卡 batch 1024。正文对照取两种表示中都属于待预测位置的同一批原文字符，共 8,806,283 个。下表以全部待预测位置为分母，低于置信度阈值的空缺计入分母。归并版词表按归并后的语料重建，参数量为 646,511。

| 轮数 | 阈值 | 全部命中率，原文 → 归并 | 配对正文命中率，原文 → 归并 | 归并占位符命中率 |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 0 | 29.94% → 31.22% | 25.25% → 25.34% | 78.49% |
| 50 | 0 | 30.66% → 32.12% | 26.09% → 26.35% | 78.51% |
| 50 | 0.10 | 26.79% → 28.25% | 22.43% → 23.20% | 68.97% |

总命中率的增幅主要来自更容易预测的占位符。全部输出时，配对正文提高 0.26 个百分点。每种表示只训练了一次，归并也改变了正文周围的锚点位置。

归并版主归档共 47,272,146 字节，包括 1,293,022 字节 FP16 权重、57,020 字节词表、24,737,527 字节锚点流、21,183,873 字节纠错流和 704 字节主归档元数据。分隔符侧流含原文件清单，共 4,210,654 字节。两份合计 51,482,800 字节，占原文的 47.25%，比原文 Transformer 归档少 5,255 字节，比直接用 zstd -3 大 2.63%。

固定 FP16 和 batch 512，从两份归档独立恢复了 11,693 个文件、108,968,229 字节，并与原目录逐字节比较。全量 SHA-256 为 `80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947`。 配对准确率和归档开销（`work/reports/architecture/separators/summary.html`） · 六条原文与最终恢复对照（`work/reports/architecture/separators/roundtrip-samples.html`） · [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/th9v6mbe)

4090 上的配对评估在阈值 0.10 单次测得推理吞吐 57.43 → 61.58 MB/s，按原始语料字节计。归并主流的编码和解码分别为 10.39 和 21.80 MB/s，按归并文本字节计。解码加分隔符回填按原始语料约为 14.97 MB/s，包含写回目录。主流编码和解码峰值显存均为 304.0 MiB。双 A5000 训练用时 225.1 秒，按归并文本计 22.15 MB/s，主卡峰值 616.9 MiB。 编码测量（`work/reports/architecture/separators/encode.json`） · 解码测量（`work/reports/architecture/separators/decode.json`） · 回填测量（`work/reports/architecture/separators/postprocess.json`）

## 归并语料的小批量长训

两组从头训练同一 Transformer，学习率保持 0.003。每卡 batch 64 和 32 各设 100 轮，按顺序使用双 A5000。评估使用同一份归并训练语料，固定 4090、FP16、推理 batch 512。正文命中率排除占位符，按该组全部待预测正文取分母。

| 训练 batch / 卡 | 轮数 | 参数更新次数 | 全输出命中率 | 正文全输出命中率 | 0.10 覆盖率 | 0.10 已输出准确率 | 0.10 全部命中率 | 归档字节 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 50 | 15,150 | 32.12% | 26.32% | 58.88% | 47.97% | 28.25% | 51,482,800 |
| 64 | 3 | 14,514 | 29.11% | 22.55% | 53.13% | 46.22% | 24.56% | 52,241,929 |
| 64 | 7 | 33,866 | 30.35% | 24.52% | 57.19% | 46.11% | 26.37% | 51,870,629 |
| 64 | 15 | 72,570 | 30.88% | 24.66% | 58.20% | 46.49% | 27.06% | 51,785,967 |
| 64 | 100 | 483,800 | 31.83% | 26.19% | 61.40% | 46.30% | 28.43% | 51,491,184 |
| 32 | 50 | 483,800 | 30.84% | 24.91% | 55.57% | 47.68% | 26.50% | 51,814,189 |
| 32 | 100 | 967,600 | 31.24% | 25.51% | 59.44% | 46.38% | 27.57% | 51,642,507 |

batch 64 跑满 100 轮后，正文与全部命中率仍略低于 batch 1024 的旧基线。它在阈值 0.10 覆盖更多位置，已输出准确率下降，归档多 8,384 字节。训练速度为 2.90 MB/s，按归并文本计。第 15 轮在 4090 上的主归档推理吞吐为 47.28 MB/s，按归并文本计。含分隔符回填、文件写出的完整恢复吞吐为 15.61 MB/s，按原文计。 batch 64 静态汇总（`work/reports/small-batch/b64/summary.html`） · 第 100 轮六条原文与最终恢复（`work/reports/small-batch/b64/epoch0100/roundtrip.html`）

旧模型阈值 0.60 时，已输出准确率为 90.03%，覆盖率为 12.35%，全部命中率为 11.12%。这三个指标对应同一次推理。任一字符 ID 必须同时猜对两个分量，旧模型全输出时，这两个分量各自的准确率为 56.65% 和 36.38%，联合命中率为 32.12%。 阈值数据（`work/reports/small-batch/baseline-and-b64-e1.json`）

抽取 16 个完整块，保留同样的网络和 14,255 字符词表，在 CPU 上从头训练。第 50 次批量更新后，512 个待预测位置全部直接命中。全文 619,229 个完整块中，361 个块的 32 个可见锚点与其他块相同。假设对每组相同锚点和每个槽位直接存入出现次数最多的字符，锚点冲突给完整块逐字匹配带来的上限是 99.9988%。该上限不计查表存储开销。 诊断数据（`work/reports/small-batch/context-diagnostics.json`）

每个已完成校验的快照都从主归档与分隔符侧流独立恢复 11,693 个原文件，并逐字节比较和核对 SHA-256。静态报告附六条原文和最终恢复对照，也可查看归并语料的原文、模型直接预测及纠错后的对应文本。 [batch 64 训练](https://swanlab.cn/@pang_cream/Interesting/runs/1961zg0q) · [batch 64 校验](https://swanlab.cn/@pang_cream/Interesting/runs/z59apwhh) · [batch 32 校验](https://swanlab.cn/@pang_cream/Interesting/runs/csb6f4ga)

## 归并语料上的四种并行训练

四组使用同一归并语料和字符输出头，每组用一张 A5000，batch 512，学习率 0.003，均已完成 50 轮。两张卡各并跑两组，原有双卡 batch 32 训练同时继续。训练阶段显存和算力共享，训练吞吐反映实际并发负载。每组在第 1、5、15、30、50 轮保存快照，由 4090 轮流完成 FP16 推理和全文恢复。 [架构并跑总表](https://swanlab.cn/@pang_cream/Interesting/runs/0gdi15bj)

| 配置 | GPU | 训练曲线 | 静态表和六条恢复样本 |
| --- | ---: | --- | --- |
| BiLSTM，H128，三层双向 | 0 | [训练](https://swanlab.cn/@pang_cream/Interesting/runs/9d85ev4w) | [全文校验](https://swanlab.cn/@pang_cream/Interesting/runs/45monnm4) |
| 稠密残差 MLP，H352，三层 | 0 | [训练](https://swanlab.cn/@pang_cream/Interesting/runs/sgx3lugn) | [全文校验](https://swanlab.cn/@pang_cream/Interesting/runs/2qi95g3s) |
| 双向扩张卷积，224 通道，六层 | 2 | [训练](https://swanlab.cn/@pang_cream/Interesting/runs/lzfidznu) | [全文校验](https://swanlab.cn/@pang_cream/Interesting/runs/fra5ay3g) |
| 双向 Transformer，宽度 160，四层，前馈宽度 416 | 2 | [训练](https://swanlab.cn/@pang_cream/Interesting/runs/2t1yw0p2) | [全文校验](https://swanlab.cn/@pang_cream/Interesting/runs/l7uyos3z) |

| 第 5 轮 | 参数量 | 全输出命中率 | 全输出正文命中率 | 归档总 B | 推理 MB/s | 完整恢复 MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM | 1,476,079 | 34.90% | 29.18% | 52,536,215 | 39.47 | 14.58 |
| 扩张卷积 | 1,426,607 | 33.15% | 27.07% | 52,844,318 | 23.33 | 11.89 |
| 稠密 MLP | 1,436,911 | 15.13% | 5.72% | 56,193,408 | 61.99 | 16.85 |
| Transformer | 1,451,503 | 35.26% | 29.54% | 52,366,670 | 31.77 | 13.48 |

四组均从独立进程恢复全部 11,693 个文件，逐字节比较与 SHA-256 通过。推理吞吐以归并文本字节计，完整恢复吞吐以原文字节计。BiLSTM 第 30 轮的全输出命中率为 39.08%，正文为 33.78%，归档 51,503,797 字节。MLP 第 50 轮的两项命中率为 20.04% 和 11.90%。 同轮次完整静态表（`work/reports/parallel-models/epoch0005.html`） · BiLSTM 第 30 轮的六条恢复对照（`work/reports/parallel-models/bilstm-h128-l3/epoch0030/roundtrip.html`）

MLP 达到 50 轮后，GPU 0 上追加同规格 Transformer 的条件字符头对照。该头用高位 ID 选择一个低位 logits 偏置，按联合概率选择字符，推理只展开高位概率前 8 的候选。原版与条件版保留相同训练数据、网络层数、batch 和学习率。两版都报告全输出正文命中率以及阈值 0.10 下的覆盖率、准确率和归档开销。 [条件头训练](https://swanlab.cn/@pang_cream/Interesting/runs/qdqax36l) · [条件头全文校验](https://swanlab.cn/@pang_cream/Interesting/runs/9arvc26l) · [两个字符头的静态对照](https://swanlab.cn/@pang_cream/Interesting/runs/0pff4hr4)

| 第 50 轮 | 参数量 | 全输出命中率 | 全输出正文命中率 | 归档总 B | 推理 MB/s | 完整恢复 MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLSTM | 1,476,079 | 39.77% | 34.74% | 51,327,114 | 39.57 | 14.68 |
| 扩张卷积 | 1,426,607 | 35.82% | 30.06% | 52,232,624 | 24.18 | 11.84 |
| 稠密 MLP | 1,436,911 | 20.04% | 11.90% | 55,633,992 | 61.57 | 16.60 |
| Transformer | 1,451,503 | 39.80% | 34.76% | 51,235,421 | 32.36 | 13.42 |
| 条件头 Transformer | 1,465,783 | 40.15% | 34.19% | 51,317,592 | 21.93 | 11.40 |

五组均完成全文校验。条件头把全部命中率提高了 0.35 个百分点，正文降低 0.57 个百分点。第 50 轮实测（`work/reports/parallel-models/epoch0050.html`） · 条件头对照（`work/reports/parallel-models/heads/summary.html`） · 小批量 100 轮（`work/reports/small-batch/b32/summary.html`）

## 复现

从项目根目录运行。切换 `--architecture`、隐藏维度和层数可以重跑另外两种配置。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL
export NCCL_P2P_DIRECT_DISABLE=1 NCCL_CUMEM_ENABLE=0

CUDA_VISIBLE_DEVICES=2,0 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  context_train.py work/data/wiki30m work/weights/architecture/transformer-repro.pt \
  --architecture transformer --hidden 96 --layers 2 --heads 4 --ff-width 224 \
  --width 32 --block 64 --stride 2 --epochs 50 --snapshot-epochs 10 25 --batch 1024 --amp fp16

CUDA_VISIBLE_DEVICES=1 python context_quality.py work/data/wiki30m \
  work/weights/architecture/transformer-repro.pt --thresholds 0 0.10 \
  --output work/reports/architecture/repro-quality.json

CUDA_VISIBLE_DEVICES=1 python context_codec.py bench work/data/wiki30m \
  work/weights/architecture/transformer-repro.pt work/reports/architecture/repro-roundtrip.json \
  --dtype fp16 --batch 512 --confidence 0.10 --samples 6

CUDA_VISIBLE_DEVICES=1 python context_speed.py work/data/wiki30m \
  work/weights/architecture/transformer-repro.pt --batches 512 2048 --repeats 3 \
  --output work/reports/architecture/repro-speed.json
```

使用同一套 GPU 和环境变量复现归并版。先运行上方原文版训练，供末尾配对评估使用。

```bash
normalized=work/data/wiki30m-normalized-repro/wiki30m.txt
model=work/weights/architecture/transformer-separators-repro.pt
archive=work/archives/architecture/wiki30m-normalized-repro.blctx
sidecar=work/archives/architecture/wiki30m-separators-repro.blsep

python separator_ab.py prepare work/data/wiki30m "$normalized" "$sidecar"
CUDA_VISIBLE_DEVICES=2,0 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  context_train.py "$normalized" "$model" --architecture transformer --hidden 96 --layers 2 \
  --heads 4 --ff-width 224 --width 32 --block 64 --stride 2 --epochs 50 \
  --snapshot-epochs 10 25 --batch 1024 --amp fp16

CUDA_VISIBLE_DEVICES=1 python context_codec.py encode "$normalized" "$model" "$archive" \
  --dtype fp16 --batch 512 --confidence 0.10
CUDA_VISIBLE_DEVICES=1 python context_codec.py decode "$archive" work/restored/normalized-repro
python separator_ab.py restore "$sidecar" work/restored/normalized-repro/wiki30m.txt \
  work/restored/wiki30m-separators-repro
python codec.py verify work/data/wiki30m work/restored/wiki30m-separators-repro

CUDA_VISIBLE_DEVICES=1 python separator_ab.py score work/data/wiki30m "$normalized" "$sidecar" \
  work/weights/architecture/transformer-repro.pt "$model" \
  work/reports/architecture/repro-separators-paired.json --dtype fp16 --batch 512
```

长训沿用归并版训练命令，设置 `--epochs 100 --batch 64 --snapshot-epochs 3 7 15 25 50 75`。batch 32 把首个完整校验快照设为第 2 轮。记录分隔符及正文准确率的单次命令为 `context_quality.py --separator-codepoint 30`，同时传入归并语料和待评估权重。持续对照由 `separator_validation.py --help` 列出的命令生成，每次校验使用独立编码和解码进程。

四组并跑用单卡直接调用 `context_train.py`，传入各自表中的架构参数，固定 `--batch 512 --epochs 50 --snapshot-epochs 1 5 15 30 --block 64 --stride 2 --width 32 --amp fp16`。条件头 Transformer 额外使用 `--conditional-candidates 8`。多个 `separator_validation.py` 进程使用同一个 `--device-lock` 路径，即可在同一张推理卡上依次校验。用 `context_compare.py --help` 查看同轮次静态汇总的参数。
