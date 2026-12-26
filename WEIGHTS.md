# 模型卡 · 固定网络与在线模型

## 选择依据

仓库只提供一份 [code11-h96.safetensors](weights/fixed/code11-h96.safetensors)。从[已验证的归并文件实验](statistics/all-archives.csv)中筛选 `stored_weights_B > 0` 的方案，再按 `total_bytes` 升序排列，最小的是 [residue11-cost-radix30](https://swanlab.cn/@pang_cream/Interesting/runs/kfvzlax6)，完整归档为 **22,625,522 字节**。

这份 BiLSTM 训练了 50 轮，输入为每块 64 个字符编号的低 11 位，输出高位的概率。模型依赖已经提供的低位信息，无法单靠权重生成全文。低位由 CPU 上下文模型编码，高位用模型概率和纠错流恢复。按部署精度计算，直接预测的命中率为 99.4555%，仍有 215,808 处错误。纠错后逐字节一致。

| 归档组成 | 字节 |
| --- | ---: |
| 编码后的低位提示 | 21,853,246 |
| 混合量化并压缩的权重 | 298,970 |
| 纠错及其他附加流 | 416,529 |
| 文件信息及其余开销 | 56,777 |
| **合计** | **22,625,522** |

[权重元数据](weights/fixed/code11-h96.json)包含两层双向 LSTM 的结构、训练参数、语料和权重摘要、训练链接以及两次部署的记录。[位宽表](weights/fixed/mixed-plan.json)按张量组设置 4、5 或 6 位。部署温度为 1.2。训练采用 FP16 混合精度，研究文件保留 FP32 张量，共 2,191,732 字节。表中的 298,970 字节是归档内实际储存的权重。

训练、调参和验收使用同一份[归并语料](DATASET.md)，词表见 [vocab.tsv](dataset/tokenizer/vocab.tsv)。结果只描述该语料上的恢复。模型可能记住文段。

## 用 CPU 检查权重

先安装与环境匹配的 PyTorch，在仓库根目录执行下列命令。转换输出目录需尚不存在。按首页命令转换过的读者可跳过 `restore`。转换仅重建 PyTorch 参数字典，逐张量核对读回结果，不包含优化器状态。

```bash
python -m pip install safetensors numpy zstandard
python -m publication.weights restore weights/fixed work/weights/imported
python - <<'PY'
from pathlib import Path
import torch
from publication.weights import load_fixed
model, cfg = load_fixed(Path("weights/fixed/code11-h96.safetensors"))
print(cfg["parameters"], cfg["train"]["completed_epochs"])
ids = torch.arange(64).reshape(64, 1)
with torch.inference_mode():
    logits = model(torch.empty(0, 1, dtype=torch.long), hints=ids % 2048)
print(tuple(logits.shape))
PY
```

应输出 `547335 50` 和 `(64, 1, 7)`。这项检查涵盖模型加载和输出形状。全文恢复需完成下一节的独立解码。

## 用这份权重生成混合量化归档

原环境使用 RTX 4090、PyTorch 2.15.0+cu132、cuDNN 9.26 和 8 个 CPU 线程。编译需要 nvcc、G++、OpenMP 及 AVX2。`--mix-memory 30` 需要约 23 GiB 上下文表以及额外工作内存。

若已生成 `work/data/wiki30m-pieces`，跳过 `inputs` 命令。请按本机显卡调整 `CUDA_VISIBLE_DEVICES` 和 `CUDA_ARCH`。新硬件上重新编码后，需在匹配的环境下解码并核验全文。

```bash
python -m pip install -r requirements-dense.txt
bash publication/reproduce.sh inputs
make -j4 all compact forms work/build/variants.so work/build/context_radix
make -j4 cuda NVCC=nvcc CUDA_ARCH=sm_89
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
mkdir -p work/{archives/fixed,reports/fixed,restored}
src=work/data/wiki30m-normalized/wiki30m.txt
archive=work/archives/fixed/residue11-cost-radix30.brg
python bridge_bench.py "$src" "$archive" work/reports/fixed/residue11-cost-radix30.json \
  --normalized --threads 8 --fast-utf8 --temp-dir work/restored \
  --mode bridge --checkpoint work/weights/imported/bridge/code11-h96.pt \
  --batch 8192 --weight-layout symbols --correction wide --compact --level 19 \
  --payload-codec context --articles work/data/wiki30m-pieces --order-policy cluster \
  --mix-memory 30 --mix-rate 4 --features 1467 --bit-budget --fold han --variant-memory 25 \
  --weight-plan weights/fixed/mixed-plan.json --temperature 1.2
python bridge_codec.py decode "$archive" work/restored/fixed --fast-utf8 --threads 8
cmp "$src" work/restored/fixed/wiki30m.txt
sha256sum "$src" work/restored/fixed/wiki30m.txt
```

`bridge_bench.py` 用独立进程编码和解码，比较全文后写出报告。最后三条命令另存一份恢复文件用于复核。训练同类模型可参阅[训练命令](RUNBOOK.md)。

## 其他方案的历史记录

下面保留各配置的测量和训练记录，仓库不再分发其余三份固定网络的权重。

| 固定网络 | 参数量 | 研究文件 B | 归档内压缩权重 B | 训练记录 |
| --- | ---: | ---: | ---: | --- |
| `code11-h96` | 547,335 | 2,191,732 | 混合精度 298,970 或 INT6 381,723 | [50 轮](https://swanlab.cn/@pang_cream/Interesting/runs/2jncofjz) |
| `b11-long-h256` | 1,479,808 | 5,920,296 | INT6 964,540 | [40 轮](https://swanlab.cn/@pang_cream/Interesting/runs/38phmdm0) 和 [续训 60 轮](https://swanlab.cn/@pang_cream/Interesting/runs/mx0rzmnj) |
| `projection24-e112-d64-v2` | 52,726,824 | 210,967,520 | INT8 49,407,294 | [基础训练 112 轮](https://swanlab.cn/@pang_cream/Interesting/runs/yf9444uz)，随后校正地址投影 |
| `anchors11-h192` | 1,065,344 | 4,262,440 | INT6 716,340 | [40 轮](https://swanlab.cn/@pang_cream/Interesting/runs/4qlr4t5p) |

- [双网络版](https://swanlab.cn/@pang_cream/Interesting/runs/y86f208r)把同一双向网络和低位流 GRU 量化到 INT6。完整恢复吞吐为 13.398 MB/s，双向网络已知低位时的命中率为 99.6650%。
- [24 专家版](https://swanlab.cn/@pang_cream/Interesting/runs/z991ltah)按全局块号分配 24 个双向 GRU 专家。已提供偶数位锚点。经过地址投影拟合，量化后 19,815,348 个奇数位置全部命中。计入锚点和两套模型后完整归档达 68,518,746 字节。

导出时将固定模型重新量化，并核对符号和逐行尺度。五个归档权重段逐字节一致。详细数据见[权重统计](statistics/weights.csv)。

## 在线 Transformer

每路 Transformer 在编码和解码时从 NNCP 的固定初始化出发，用已恢复的符号进行学习和回放。三路分别为 [wide14](https://swanlab.cn/@pang_cream/Interesting/runs/m4ao69o1)、[replay6](https://swanlab.cn/@pang_cream/Interesting/runs/fxfptooc) 和 [replay12](https://swanlab.cn/@pang_cream/Interesting/runs/9ooj3dr7)。名称中的数字是回放窗口。`train/loss` 和 `train/acc` 对新增符号计算，`train/replay_loss` 是回放批次抽样。

**最小已验证归档使用第二路 replay6**。它有 85,518,208 个在线参数，随包权重为 0 B。完整恢复需要本地生成的 `r2-single-replay6-score.brg`（19,368,908 B）、[配套解码包](runtime/gpu-single.tar.xz)（757,292 B）和匹配的 A5000 与软件环境。两文件合计 20,126,200 B。见[在线编码步骤](publication/README.md)。

三卡合并实验中止于解码阶段，没有通过全文校验，也没有导出在线末态权重。
