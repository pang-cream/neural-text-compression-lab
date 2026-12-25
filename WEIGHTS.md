# 模型卡 · 固定网络与在线模型

## 如何选文件

若目标是还原资料包中的 `.brg`，使用该档案配套的解码器和运行环境。带 BiLSTM 或 GRU 的归档已经含量化权重。在线模型在两端从固定初态同步更新，压缩包内不放训练末态。以下另存的研究权重可用于检查参数和分析预测。只下载权重无法还原文本。

训练、调参与全文还原均使用同一份归并语料。语料 SHA-256 为 `2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe`。本页以目标 B 的字符 ID 为准，参见数据卡与 `dataset/tokenizer/vocab.tsv`。命中率度量已给定某些信息后的预测效果，与生成式语言模型在未见样本上的预测能力无关。模型可能记住文段。

## 固定网络

`weights/fixed/` 下的每份 SafeTensors 都有同名 JSON，包含模型结构、训练记录、源文件摘要、训练链接、所对应的归档与量化精度。`index.json` 是简表。保存的张量为 FP32，训练使用 FP16 混合精度。表中大小均为实际文件字节数。

| SafeTensors 文件 | 参数量 | 研究文件 B | 归档内压缩权重 B | 训练记录 |
| --- | ---: | ---: | ---: | --- |
| `code11-h96` | 547,335 | 2,191,732 | 混合精度 298,970 或 INT6 381,723 | [50 轮](https://swanlab.cn/@pang_cream/Interesting/runs/2jncofjz) |
| `b11-long-h256` | 1,479,808 | 5,920,296 | INT6 964,540 | [40 轮](https://swanlab.cn/@pang_cream/Interesting/runs/38phmdm0) 和 [续训 60 轮](https://swanlab.cn/@pang_cream/Interesting/runs/mx0rzmnj) |
| `projection24-e112-d64-v2` | 52,726,824 | 210,967,520 | INT8 49,407,294 | [基础训练 112 轮](https://swanlab.cn/@pang_cream/Interesting/runs/yf9444uz)，随后校正地址投影 |
| `anchors11-h192` | 1,065,344 | 4,262,440 | INT6 716,340 | [40 轮](https://swanlab.cn/@pang_cream/Interesting/runs/4qlr4t5p) |

- [`residue11-cost-radix30`](https://swanlab.cn/@pang_cream/Interesting/runs/kfvzlax6) 使用 `code11-h96`。按频次编号，输入每块 64 个 ID 的低 11 位，输出各字符高位的概率。将组内权重按 4、5、6 位量化，参考 `mixed-plan.json`，温度 1.2。保留的低位流由 CPU 上下文模型编码。条件命中 99.4555%，纠错前错 215,808 个字符。
- [`dual11-s100-wide-cache`](https://swanlab.cn/@pang_cream/Interesting/runs/y86f208r) 使用同一双向网络与低位流 GRU，均为 INT6 存储、FP16 计算。因果 GRU 预测下一个低位 ID。这版完整恢复为 13.398 MB/s，双向网络已知低位时的命中率为 99.6650%。不同量化精度可能改变直接预测。
- [`exact24-anchors40-v2`](https://swanlab.cn/@pang_cream/Interesting/runs/z991ltah) 在 `restored/exact24-anchors40-v2` 可查样例。它按全局块号分配 24 个双向 GRU 专家，已保存偶数位锚点，高位由独立流记录。经过地址投影拟合，量化部署后 19,815,348 个奇数位置全部命中。锚点和两套模型均计费，完整归档 68,518,746 字节。112 轮的基础训练链接不单独代表最终投影，最终权重按归档内的字节确认。

`publication.weights export` 用 `weights_only=True` 读取原实验的 checkpoint，逐张量验证保存前后相同，再以归档记录的方式量化。五段权重的量化符号和逐行尺度均与解包结果逐字节一致。归档内的字节数包含压缩，研究权重与压缩器无需同时分发。

## 在 CPU 检查或转换固定网络

安装与环境匹配的 PyTorch、NumPy、zstandard 和 safetensors，在源码根目录运行。将 `DELIVERY` 设为交付目录。输出目录需尚不存在。`restore` 仅重建项目所需的 PyTorch 参数字典，不含优化器状态，序列化封装的哈希可能变化。

```bash
export DELIVERY="$PWD/work/delivery/round2"
python -m publication.weights restore "$DELIVERY/weights/fixed" work/weights/imported
python - <<'PY'
from pathlib import Path
import os
import torch
from publication.weights import load_fixed
folder = Path(os.environ["DELIVERY"])/"weights/fixed"
model, cfg = load_fixed(folder/"code11-h96.safetensors")
print(cfg["parameters"], cfg["train"]["completed_epochs"])
# 只检查输入形状与类别数，全量部署需要相同设备与固定精度
ids = torch.arange(64).reshape(64, 1)
with torch.inference_mode():
    logits = model(torch.empty(0, 1, dtype=torch.long), hints=ids % 2048)
print(tuple(logits.shape))
PY
```

完整归档以训练时的目标词表解释输入 ID。为匹配旧档案的概率与算子实现，PyTorch 解码器会检查 4090、CUDA、cuDNN、PyTorch 等部署签名。在不同硬件上做研究可导入上述权重并重新编码，需重新验证。

## 三路在线 Transformer

每路 Transformer 在编码和解码时从 NNCP 的固定初始化出发，使用可重建的历史符号进行在线学习和回放。先发出的符号由熵编码器记录，因此解码时可逐步重现相同的训练轨迹。三路分别为 [wide14](https://swanlab.cn/@pang_cream/Interesting/runs/m4ao69o1)、[replay6](https://swanlab.cn/@pang_cream/Interesting/runs/fxfptooc) 和 [replay12](https://swanlab.cn/@pang_cream/Interesting/runs/9ooj3dr7)。`wide14` 中的 14 指回放窗口，模型实际为 16 层。各实验的 `train/loss`、`train/acc` 对新符号计算，`train/replay_loss` 是回放批次抽样。

**最小已验证文件使用第二路 [replay6](https://swanlab.cn/@pang_cream/Interesting/runs/fxfptooc)**。单卡 Transformer 有 85,518,208 个在线参数，归档内随包权重为 0 B。完整恢复需要 `archives/r2-single-replay6-score.brg`（19,368,908 B）、`runtime/gpu-single.tar.xz`（757,292 B）以及匹配的 A5000 与软件环境。两文件合计 20,126,200 B。

三卡合并实验的解码已停止。未完成全文校验，没有生成在线末态权重。前面列出的四份固定模型 SafeTensors 合计 223,341,988 B，仅对应固定模型实验。配套词表在 `dataset/tokenizer/`，文件、训练记录、量化段大小和摘要见 `statistics/weights.csv`。

发布前请确认原创代码与模型权重的许可及数据署名要求。
