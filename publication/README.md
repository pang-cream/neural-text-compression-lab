# 复现最终归档与文章

在源码根目录执行 Bash 命令。可直接使用 Git 仓库的副本。分包内容见[实验附件与校验](RELEASE.md)。将 `DELIVERY` 设为资料包绝对路径，该目录内应有 `archives/`、`runtime/`、`statistics/` 等。以下脚本只写本地文件。SwanLab 仅用于查看原实验，复现不需要账号。

## 先验证一个归档

测试环境为 Ubuntu 24.04.5 x86-64、glibc 2.39、G++ 13.3.0、Python 3.11.18、NumPy 2.4.6、zstandard 0.26.0。CPU 为 AMD EPYC 7A23，48 核、96 线程、约 251 GiB 内存。需要 AVX2、GNU Make、G++ 和 OpenMP。独立解码器使用 `python -E -s`，请把所需包安装在当前 Python 环境中，临时的 `PYTHONPATH` 和用户目录包不会生效。

```bash
export DELIVERY="$PWD/work/delivery/round2"   # 按实际解压位置修改
(cd "$DELIVERY" && sha256sum --quiet -c verified-archives.sha256)
python -m pip install numpy zstandard
bash publication/reproduce.sh decode-zstd
```

脚本核验内层档案 SHA-256、解码器清单，编译所需目标，独立恢复 `work/restored/reproduced-r2-zstd-22/wiki30m.txt`。若 `work/data/wiki30m-normalized/wiki30m.txt` 已存在，再用 `cmp` 全文比对。重复恢复使用新名字，例如 `REPRO_NAME=second bash publication/reproduce.sh decode-zstd`。

| 操作 | 复现归档 | 测试时使用的解码包 |
| --- | --- | --- |
| `decode-zstd` | `r2-zstd-22` | `cpu-dual.tar.xz` |
| `decode-dual` | `r2-stack-lstm12-m29` | `cpu-dual.tar.xz` |
| `decode-six` | `r2-grove-lstm12-m28` | `cpu-six.tar.xz` |
| `decode-single` | `r2-single-replay6-score` | `gpu-single.tar.xz` |

若只带走 `.brg` 和配套解码包，解开后按包内 README 直接解码。上表的脚本还会从资料包 `statistics/comparison.csv` 读取归档哈希。每种部署的大小计入完整归档与该解码压缩包。操作系统、编译工具、库环境和硬件另需准备。只打开来自可信来源的程序与数据。

GPU 使用 PCI 顺序，实测物理 1 为 RTX 4090，0 和 2 为两张 RTX A5000，均为 24 GiB，A5000 间 NVLink NV4。驱动 595.91.07。GPU 在线模型需要对应的 NVIDIA 驱动、cuBLAS、zlib 和归档绑定的 NNCP、LibNC 二进制。三路执行顺序为 4090、A5000、A5000。另一台机器可用 `export GPU_WIDE=1 GPU_SHORT=0 GPU_SKIP=2` 替换卡号。没有跨 GPU、跨驱动或跨编译器逐位一致的保证。校验不通过时请保留错误信息，勿绕开版本和摘要检查。

## 重建语料与基准

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
python -m pip install -r requirements-dense.txt
bash publication/reproduce.sh inputs
bash publication/reproduce.sh baseline
```

`inputs` 生成归并目标和用于重排的 11,693 个归并片段，校验传输文件和逐篇字节。已经按[数据卡](../DATASET.md)下载并抽取 Wikipedia 原文件时可跳过 `inputs`，设置 `export ARTICLES=work/data/wiki30m`。原始值 `SOURCE_FILE=work/data/wiki30m-normalized/wiki30m.txt`。目标文件名参与清单。`baseline` 在新进程中恢复三次并报告中位数。

### CPU 上下文模型

先从[项目首页](../README.md)的小样本开始。完整运行按需要选择一条命令。脚本的 `stage_benchmark` 先单独完成编码，再由新进程从解包的独立程序恢复原文。全文比较通过后才生成正式报告。在线学习包含在编码和解码中，解码不需要外部训练快照。

```bash
bash publication/reproduce.sh cpu-one
bash publication/reproduce.sh cpu-dual
bash publication/reproduce.sh cpu-six
```

三者采用 4,096 个符号、简繁分组、特征掩码 414686651、在线 LSTM 及独立字形流。单词表用 `skip` 排列和 `--mix-memory 29`，双词表另加 `cluster`。六词表加入 `pairing`、`topic`、`history` 和 `divergence`，按三元组相似性重排文章，启用 256 维前馈层并将各上下文表降至 28。`--mix-memory` 表示槽数以 2 为底的对数。完整流每个分支仍需数 GiB 到十几 GiB 内存。实测峰值见 [结果](../ROUND2_RESULTS.md) 和 `statistics/comparison.csv`。解码配置由归档决定。

### 单卡在线 Transformer

三卡合并的完整恢复已停止，不在本次交付范围内。仅提供三路已完成的训练统计。

在独立源码目录运行。`gpu-build` 下载或复用 [NNCP 2024-06-05](https://bellard.org/nncp/) 上游包，由 `setup_nncp.py --arith-only` 核验后仅编译 `arith.o`。离线时可设 `NNCP_TARBALL` 为固定上游包路径，预期 SHA-256 为 `7b4be2a5871186b82cd5f1c6137a8f6fed0d0c6b2bb281793db1f0be65831119`。自行从源码完全重编 NNCP 需要 zlib 开发头文件。编码器使用 `runtime/nncp-encoder.tar.xz` 里经 SHA-256 核对的二进制版本。GPU 解码器只带相应后端。解码不需要上游下载、PyTorch、OpenCC 或 SciPy。

```bash
bash publication/reproduce.sh gpu-build
bash publication/reproduce.sh train-short
bash publication/reproduce.sh gpu-single
```

全量需要数十 GiB 主存、若干 GiB 的临时文件及数小时到十余小时的计算。脚本会把 `dense.prepare` 产生的中间概率记录放在 `work/build/traces/reproduced/`。`train-wide` 对应 `wide14`、16 层、宽度 1,024、最近 14 块回放。`train-short` 为 `replay6`、10 层、宽度 768。`train-skip` 为 `replay12`、12 层、宽度 768。后两路分别回放 6 和 12 块。每块 393,216 个新符号，批量 64，每段 64 个符号。前两路 `cluster` 编号，第三路 `skip` 编号。CPU 会重编码每一路的原始算术流，核对与训练记录一致，再将多路概率合并。推理从相同初态重建全部状态。

发布用编码包的 `nncp_trace` 去除了带本地构建目录的调试信息。原训练程序的 SHA-256 为 `e127876b06120bb57d89f39b9357a3f3a694bf7deb31455552d54d9ebef0c14a`，副本为 `ade3d2b4102aedf7530fd37cb62c576c1087f8a388627abee0c2c54a88f880c8`。打包时通过 `release.py nncp --strip-trace-debug` 核验了各 ELF 加载段，除节表位置、条目数及字符串表索引外，加载内容逐字节相同。请在同一套程序上生成并使用新轨迹。全文验收使用的 `nncp_pipe`、`nncp_score` 及两份 LibNC 库均按原始字节分发，解码不使用 `nncp_trace`。

实测编码使用 `--follow-trace` 让 CPU 和 GPU 重叠工作。复现脚本先生成轨迹再合并，因此墙钟时间会不同。用 `bash -x publication/reproduce.sh gpu-single` 可以查看展开的命令。

需要单独编译新的在线版本时，`unset BRG_NNCP_DIR` 后运行 `python setup_nncp.py` 和 `make -j4 trace score snapshot stack-mlp compact forms work/build/bridge_text.so`。将上游目录的 `nncp_trace`、`nncp_score`、两个 `libnc*.so` 和 `work/build/snapshot/nncp_pipe` 放入一个新目录，再设置 `BRG_NNCP_DIR`。新版本应重新编码和完整校验。运行时许可与修改说明见 [第三方组件](../THIRD_PARTY.md)。

### 固定网络

双向网络和 GRU 训练命令见 [RUNBOOK 第 3 节](../RUNBOOK.md)。用研究权重复测可按[模型卡](../WEIGHTS.md)的说明运行 `publication.weights restore`，将 `q` 和 `s` 分别指向转换目录中的 `bridge` 和 `stream`。研究权重保存为 SafeTensors，归档内含量化段。对已编码的 `residue11-cost-radix30`、`dual11-s100-wide-cache`、`exact24-anchors40-v2`，计算节点使用 PyTorch 2.15.0+cu132、cuDNN 9.26 和 RTX 4090。

```bash
make -j4 cuda NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_89
make -j4 compact forms work/build/variants.so work/build/context_radix
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
name=dual11-s100-wide-cache
python bridge_codec.py decode "$DELIVERY/archives/$name.brg" "work/restored/$name" \
  --threads 8 --fast-utf8
cmp work/data/wiki30m-normalized/wiki30m.txt "work/restored/$name/wiki30m.txt"
```

### 报告与图表

`work/reports/reproduced/` 保存本次基准 JSON、静态表、六组目标 / 预测 / 恢复对照。`work/reports/diagnostics/reproduced/` 仅存未经验收的编码阶段数据。若使用 `REPRO_NAME`，目录中的 `reproduced` 相应变化。`outer_bench.py` 对整份归档测试第二层 zstd，使用方法见 [RUNBOOK](../RUNBOOK.md)。

下面的重绘命令仅适用于含完整统计、样例与报告的原始实验资料包。仓库内的统计表可直接阅读。可以直接使用交付的 CSV 重建文章、工作簿和图片，无需再次训练。图表使用 [Noto Sans CJK SC](https://github.com/notofonts/noto-cjk/tree/Sans2.004) 两种字重，字体不随包分发。

```bash
python -m pip install -r requirements-publication.txt
font_dir=work/build/publication/fonts
mkdir -p "$font_dir"
base=https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/OTF/SimplifiedChinese
for weight in Regular Bold; do
  curl -fL --retry 3 "$base/NotoSansCJKsc-$weight.otf" -o "$font_dir/$weight.otf"
done
echo "2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b  $font_dir/Regular.otf" | sha256sum -c -
echo "b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a  $font_dir/Bold.otf" | sha256sum -c -
python -m publication.figures "$DELIVERY" --fonts "$font_dir"
python -m publication.timeline "$DELIVERY"
python -m publication.workbook "$DELIVERY"
python -m publication.article "$DELIVERY"
```

建议在副本上重绘，输出的 PNG 和工作簿字节可能随库版本变化。`publication.collect`、`publication.catalog`、`publication.dataset` 和 `publication.weights export` 是原始工作区的归集工具，分别需要全量实验目录、原始分片或原始训练检查点。仅使用资料包时不需要执行这些步骤。`publication.inputs` 可单独校验目标文本与逐篇索引。
