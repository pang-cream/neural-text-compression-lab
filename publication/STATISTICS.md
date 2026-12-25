# 统计口径与证据索引

建议先打开 `实验统计.xlsx`，从导读跳到对应工作表。原始数值保存在同名或表头所列的 UTF-8 CSV。计量单位为十进制 MB、MB/s 和二进制 MiB。命中率与占比在原始 CSV 中通常以 0 到 1 的小数记录，早期对照表保留实验当时的显示精度。空值表示未测或不适用，不应按零参与计算。

## 数据范围

| 表 | 观察对象 |
| --- | --- |
| `历程.md` · `timeline.csv` | 按研究问题回顾各阶段，含相应数据表和实验链接。各记录创建时间按北京时间展示，有些为事后上传或恢复记录。不要用相邻两条记录相减推断训练耗时 |
| `byte-experiments.csv` | 原始目录的字节建模。`wrong` 为 XOR 前错误个数。训练步数与整轮分别记录。原始字节的 1,000 轮计划验证到第 100 轮 |
| `inference.csv` | 4090 上同一份原始目录的 48 组推理。四个隐藏维度、三种精度、四种 batch。只测预测及回传，三次取中位数 |
| `character-anchors.csv` | 原文目录的字符模型。偶数位已给定，阈值 0.10。漏字和错误字符均计入全部待填位置的未命中。1,000 轮模型为 H64 单层双向 LSTM |
| `capacity-summary.csv`、`architecture-summary.csv` | 早期原始目录的容量和结构对照。保留原实验表的舍入值 |
| `separator-pairs.csv` | 只对照两种表示都要补出的同一批原文正文位置。`delta_pp` 用百分点 |
| `architectures.csv` | 归并文本的架构、batch 和轮数。预测阶段的分母按归并文件。保留原始标点、边界等侧流后恢复原文目录，完整恢复按原始目录计 |
| `thresholds.csv` | 归并 Transformer 的同一份 50 轮输出，八个阈值下按全部、正文、占位符三组分别统计。覆盖率乘已输出命中率等于全部待填位置命中率 |
| `comparison.csv`、`all-archives.csv` | 最终归并单文件的代表性方案和全部已验收报告。重复测试按报告保留，不能当成独立模型数 |
| `deployments.csv` | 独立解码包清单与测试时的哈希相同。合计为完整归档加对应压缩解码包。依赖库环境、硬件及编译后的文件另备 |
| `weights.csv` | 固定研究权重列出与归档配对的量化段。一份 BiLSTM 复用于两个方案，研究文件大小按文件名去重。在线单卡方案不携带外置权重。三卡候选中止验收，仅记录训练指标 |
| `outer-zstd.csv` | 在已验证归档外再加 zstd 帧。`delta` 为二次压缩后的字节数减原字节数。`roundtrip` 仅证明内层文件还原一致，`verified` 另标从外层重新完整解文本的实测版本 |
| `online-summary.csv`、`online-curves.csv` | CPU 训练与编码同时进行。首套编号逐位贪心命中。GPU 逐路列出 Transformer 的首选命中和量化概率损失。训练曲线每行按本段新增符号统计，汇总时按 `count` 加权 |
| `tree-accuracy.csv` | 有记录的多词表实验中各套编号的贪心命中及负对数似然。它们都先于跨词表混合，不能把它们简单平均成最终码长 |
| `bit-budget.csv` | 主码流中按归并字符类别分摊的模型位数。未包含一切额外数据，实际压缩效果请看整包 |
| `samples.csv` | 每个有预览的代表方案六段。包含指定错例，不是随机准确率估计。字符位置从零计。方框表示无法唯一展开的预测转义前缀 |
| `swanlab.csv` | 从项目实际读回的完成态记录。含训练曲线点数、媒体名称和核对时间。本轮在线训练按步号逐点比较 loss、acc 和可用的回放损失，`checked_points` 合计核对过的值数，最大绝对误差小于 1e-7。各曲线误差在 `reports/swanlab.json` 的 `compared` 中。历史实验留空。训练与恢复可能是不同运行，详见模型卡 |

GPU 三路的 `code_points` 另计编码端实时进度，包含累计位数、分段位数、百万符号进度、符号速度和累计首选命中率五条曲线。每一路都从原始训练日志重建上报的步号和值，再与 SwanLab 回读数据逐点比较。该检查独立于 `train/` 的分块训练统计。详见 `reports/swanlab.json` 的 `coding` 字段。

## 指标定义

- `total_bytes` 等于档案文件长度，含所有语料相关段。代表表的 `main + weights + extra + other` 应逐字节相等。另列程序包与可选研究快照，不混加到生成归档必需的数据里。`ratio` 为总字节除以 99,716,595。`bpc` 为总字节乘 8 再除以 39,630,696 个码点。`saved_zstd` 以本轮 zstd 22 的 32,071,340 字节为基准。`remaining` 是超过 5,000,000 字节的部分。
- `wall_encode_MB_s` 是从文件到归档的速度，固定网络先行训练的成本在训练列。在线多 GPU 编码允许多个阶段并发，部分运行由文件时间估计起点。`cumulative_encode_MB_s` 按各路训练累计时间计入，并扣除等待训练轨迹的重复时间。`decode_MB_s` 含模型准备、读取归档、解码、写出和内部校验。`startup_decode_MB_s` 再含进程启动、导入和预览等工作。外部源文件比对不计入吞吐。多次恢复按中位数报告。
- `cpu_slots` 是可更新的浮点系数槽数，含未访问行，不含缓存等。`neural_params` 是固定网络或在线 Transformer 参数数。它不含 CPU 槽数。`gpu_max_MiB` 是单卡峰值，PyTorch 和 NVML 的统计范围不同。`rss_MiB` 和 `encode_tree_rss_MiB` 是解码、编码进程树的内存采样和，可能重复计入共享页。带 `single_process` 的列用 GNU time 的单进程最大 RSS，不能当作多进程所需总内存。`temporary_bytes` 只记录已计量的编码概率轨迹和临时路径文件，不是工作区总用量。
- `conditional_acc` 给定低位或锚点，`form_acc` 给定基础字，`cpu_greedy` 是第一套编号在符号树逐位贪心选择的命中率，`tf_top1` 等是各 Transformer 的下一符号首选准确率。四者预测条件不同。纠错完成后的逐字节相等是单独验收，不用训练损失代替。
- `loss` 的单位为 nats / 新符号。`estimated=True` 表示用算术流的实际长度增量换算。GPU 回放样本量和回放损失另列。重复回放不增加新符号分母。`report` 是 `reports/history/` 下的相对路径，归并实验以编号对应 `reports/normalized/`，训练记录在 `reports/training/`。

若读者需要自行复算，可对照 `source/github/publication/collect.py` 的字段映射以及每个 JSON 的 `encode`、`decode`、`trials` 和 `verification`。归并源文件、训练目标与验收目标相同。当前结果没有测试文本泛化部分。
