# BiLSTM 字节压缩实验

BiLSTM 学习从全局块号恢复该语料的字节。Tokenizer 将字节值直接映射到 0–255，脚本仅在训练末块用 256 标记 padding。模型输入是块号的两级嵌入和块内位置，双向 LSTM 的两路都只读这些输入。编码和解码以张量批次计算整块，CUDA 上使用 cuDNN。训练在待归档语料上进行，完整恢复校验覆盖该语料的每个字节。

## 环境与数据

需要 Python 3.11+。在其他机器先安装对应 CUDA 版本的 PyTorch 及依赖。Parquet 导出需要 `pyarrow`，SwanLab 记录需要 `swanlab`。

```bash
python -m pip install -r requirements.txt
python -m pip install pyarrow swanlab
mkdir -p work/{data/{manifests,sources},weights/wiki30m,logs/train,reports/{roundtrip,inference},archives,restored,tokenizer}

python tokenizer.py > work/tokenizer/raw-byte.json
python fetch_wiki.py work/data/wiki64 --count 64 --manifest work/data/manifests/wiki64-source.json

curl -fL --retry 3 -o work/data/sources/wikipedia-zh-00000.parquet \
  'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh/train-00000-of-00006.parquet?download=true'
python fetch_wiki.py work/data/wiki30m --parquet work/data/sources/wikipedia-zh-00000.parquet \
  --min-han 30000000 --manifest work/data/manifests/wiki30m-source.json
```

下载脚本验证固定版本首个分片的 SHA-256，按行号导出完整文章。每篇写为 UTF-8，保留数据集 text 字段内的换行与标点。达到 3,000 万个汉字后在当前文章结束处停止。来源和每篇的编号、长度、SHA-256 保存在独立的实验清单中。[Hugging Face 数据集](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh)

## 训练、编码和恢复

实验主机的两张 A5000 是物理卡 0 和 2，4090 是物理卡 1。以下命令使用双 A5000 训练，4090 独立编码和解码。其他机器按 PCI 顺序修改可见卡。单卡运行可直接执行 `python train.py ...`，CPU 运行可加 `--device cpu --amp fp32`。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL
export NCCL_P2P_DIRECT_DISABLE=1 NCCL_CUMEM_ENABLE=0
CUDA_VISIBLE_DEVICES=2,0 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  train.py work/data/wiki30m work/weights/wiki30m/model.pt --block 64 --hidden 32 --head nibble \
  --batch 1024 --steps 6000 --amp fp16 --log-every 500 > work/logs/train/wiki30m.log 2>&1

CUDA_VISIBLE_DEVICES=1 python codec.py encode work/data/wiki30m work/archives/corpus.blstm \
  --mode xor --checkpoint work/weights/wiki30m/model.pt --device cuda --dtype fp16 --batch 4096
CUDA_VISIBLE_DEVICES=1 python codec.py decode work/archives/corpus.blstm work/restored/wiki30m --device cuda
python codec.py verify work/data/wiki30m work/restored/wiki30m

CUDA_VISIBLE_DEVICES=1 python benchmark.py work/data/wiki30m --checkpoint work/weights/wiki30m/model.pt \
  --device cuda --dtype fp16 --batch 4096 --mode all --output work/reports/roundtrip/benchmark.json

TRAIN_GPUS=2,0 INFER_GPU=1 STEPS=2000 ./sweep.sh work/data/wiki64 work
```

`--head nibble` 将输出层从 256 个字节类别改为两组各 16 个类别，分别预测一个字节的高、低四位。训练 batch 是每卡块数，归档 batch 是单卡推理块数。SwanLab 登录后，给训练或基准加 `--swanlab cloud --workspace pang_cream --project Interesting --name 实验名`。基准加 `--samples 6` 会在全文校验通过后，生成一张包含六处原文、模型直接预测和纠错后恢复的表。表里同时显示各处的预测字节命中数和前 16 字节的十六进制。运行 `sweep.sh` 时可通过 `BILSTM_TRACKING`、`BILSTM_WORKSPACE`、`BILSTM_PROJECT` 和 `SAMPLES` 设置相同选项。

## 单独测量推理

```bash
CUDA_VISIBLE_DEVICES=1 python inference_benchmark.py work/data/wiki30m work/weights/wiki30m/model.pt \
  --precisions fp32 fp16 bf16 w8a16 --batches 512 2048 4096 \
  --output work/reports/inference/h32.matrix.json
python inference_report.py work/reports/inference/*.matrix.json \
  --output work/reports/inference/summary.html --csv work/reports/inference/summary.csv
```

推理基准预热后预测整个语料的字节位置，测量写入显存和回传主机的速率，分别取三次完整推理的中位数。`w8a16` 将权重逐行对称量化成 INT8，并随归档保存每行的 FP32 scale。部署加载时反量化为 FP16，LSTM 和输出层均以 FP16 计算。默认吞吐图只跟踪到主机速率，参数、权重大小、峰值显存和原始预测准确率在配置与对照表中。全文校验后的对照片段可以通过 `inference_report.py --validation ... --publish --run-id ...` 附回同一个 SwanLab 实验。

## 格式和校验

- 输入可以是文件或目录。按相对 POSIX 路径排序拼接原始字节，文件之间不插入分隔符。块号全局从 0 开始，块可以跨文件。目录和文件的路径、长度及偏移写入清单。解码按偏移恢复文件，也会恢复空文件和空目录。符号链接和特殊文件会被拒绝。格式只保留路径和内容。
- 归档由 16 字节头、UTF-8 JSON 清单、连续小端模型权重和可选的单个 zstd 数据帧组成。`weights` 只写模型权重，编码时遇到任何错误字节就返回退出码 2 并拒绝生成归档。`xor` 对预测字节和原始字节做 XOR，再以 zstd 压缩纠错流。`zstd` 直接压缩同一个原始字节流，使用相同的目录清单。归档总大小计入模型、纠错数据和全部元数据，训练 checkpoint 只用于编码。
- 归档记录实际部署 dtype、batch 和推理环境。末批填充重复块号以保持张量形状，写出时按原始长度截断。解码要求使用匹配的推理环境，并开启确定性算子。输出先校验全流和逐文件 SHA-256，通过后才发布目录。基准从新的 Python 进程解码，再在独立进程逐文件比对字节和目录，并复核全流 SHA-256。
- 编解码是实验原型，原始或恢复的字节流整体驻留内存。SwanLab 抽样用于人工核对，全文比对才用于判定无损。SHA-256 用于检查恢复完整性。

完整恢复实测见 [RESULTS.md](RESULTS.md)，单独推理结果见 [INFERENCE_RESULTS.md](INFERENCE_RESULTS.md)。

1000 轮实验使用 `train.py --epochs 1000 --batch 1024 --snapshot-epochs 1 10 50 100 250 500 750`。每轮遍历全部块，最后一个全局 batch 用重复块补齐。`epoch_validation.py` 可在单独进程等待这些权重快照，用固定部署配置逐字节校验并记录抽样。 [长训练对照](OVERFIT_RESULTS.md)

## 允许漏字的字符模型

`context_train.py` 用块内锚点和位置训练字符 BiLSTM。`context_codec.py` 的 `encode`、`decode` 和 `bench` 命令支持固定部署精度下的打包、恢复和校验。模型可略去低置信度字符，预览通过编辑距离对齐显示漏字。补回后的文件逐字节比对。 [字符版复现与结果](CONTEXT_RESULTS.md)

`context_train.py` 支持用 `--layers`、`--direction` 和 `--hidden` 扫描结构。使用 `context_quality.py` 在同一归档语料上测量覆盖率和预测准确率。在容量对照中，`context_slot_fit.py` 冻结共享网络并拟合逐位置记忆。 [容量与轮数对照](CAPACITY_RESULTS.md)

共享预测网络的架构实验可通过 `context_train.py --architecture` 切换 MLP、卷积和 Transformer。`context_speed.py` 做同一路径的预热推理基准。`separator_ab.py` 生成可逆的分隔符归并数据，并对两版都遮住的正文字符进行配对评估。 [架构与分隔符对照](ARCHITECTURE_RESULTS.md)
