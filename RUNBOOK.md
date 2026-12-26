# 复现实验

在项目根目录执行 Bash 命令。每个实验使用新的输出名。下文的变量贯穿各节。首次运行先按 [README](README.md) 检查小样本。

最新归档的安装、直接恢复和训练命令见 [第二轮复现](publication/README.md)。以下保留早期方法、双向网络、归并与 zstd 的操作细节。源码包中 `work/` 路径均为可生成的本地产物。

## 1. 环境与同一份语料

计算节点使用 Python 3.11.18。测试环境有 PyTorch 2.15.0、CUDA 13.2、cuDNN 9.26、NumPy 2.4.6、zstandard 0.26.0、SciPy 1.17.0、OpenCC Python 0.1.7、SwanLab 0.10.6。其他机器根据驱动安装 PyTorch。编译需要 Linux、G++、OpenMP 和 AVX2。CUDA rANS 还需要 nvcc，NNCP 还需要 make、zlib 开发文件和 cuBLAS。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=4
# 按本机驱动选择 PyTorch 并激活相应的 Python 环境
# 新环境可安装 python -m pip install -r requirements-dense.txt
mkdir -p work/{data/{sources,manifests},tokenizer,weights/{bridge,stream},archives/normalized,restored,logs/benchmark/dense,reports/{normalized,diagnostics}}
make -j4 all context compact forms work/build/context_plus work/build/context_history \
  work/build/context_radix work/build/context_fusion work/build/context_cache \
  work/build/context_blend work/build/causal_plus.so

src=work/data/wiki30m-normalized/wiki30m.txt
arc=work/archives/normalized
rep=work/reports/normalized
opts=(--normalized --threads 8 --fast-utf8 --temp-dir work/restored)
```

已有目标文件时，直接用 `sha256sum "$src"` 对照 README。使用仓库随附的 zstd 语料可执行 `bash publication/reproduce.sh inputs`，按需将后续命令的 `--articles work/data/wiki30m` 改为 `--articles work/data/wiki30m-pieces`。需要包含原始标点的目录时，按下方命令下载并重建语料。

```bash
curl -fL --retry 3 -o work/data/sources/wikipedia-zh-00000.parquet \
  'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh/train-00000-of-00006.parquet?download=true'
python fetch_wiki.py work/data/wiki30m --parquet work/data/sources/wikipedia-zh-00000.parquet \
  --min-han 30000000 --manifest work/data/manifests/wiki30m-source.json
python normalize_text.py work/data/wiki30m "$src" --tokenizer-dir work/tokenizer/normalized
sha256sum "$src"
```

[数据集固定版本](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh)。脚本验证 Parquet 摘要，按行从 0 编号，文件名为 8 位十进制序号加 `.txt`。达到 3,000 万汉字后保留当篇全文。原目录共有 11,693 篇，合计 108,968,229 字节，含 30,000,177 个汉字。原目录按路径顺序拼接的 SHA-256 为 `80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947`。

`normalize_text.py` 将 Unicode 空白和 P 类标点的连续区间合为一个 U+001E。当前目标是一个文件。可另用 `--tree` 在新目录保留原路径。若一个 UTF-8 码点或整段分隔符跨过文件边界，归入起始文件，后续文件可变空。目录模式计入每个文件的字节长度、偏移及校验值，开销与单文件不同。归档内文件清单负责真正的边界，重排索引只服务于压缩。词表见 `work/tokenizer/normalized/vocab.tsv`，首行为列名。复现不同 Unicode 版本时先复核目标 SHA-256。

## 2. CPU 在线编码与 zstd 基准

```bash
direct=(--mode tokens --payload-codec context --direct-symbols 4096 --articles work/data/wiki30m \
  --fold han --order-policy cluster --variant-memory 25 --form-span 0 --form-rate 5 \
  --mix-rate 4 --compact --bit-budget)
# 第一轮交付版，训练、编码和独立解码核验一次完成
python bridge_bench.py "$src" "$arc/local-final.brg" "$rep/local-final.json" "${opts[@]}" \
  "${direct[@]}" --features 1467 --mix-memory 30 --form-preview --level 9
# 第一轮词向量对照，第二轮复测结果见 ROUND2_RESULTS.md
python bridge_bench.py "$src" "$arc/local-lex.brg" "$rep/local-lex.json" "${opts[@]}" \
  "${direct[@]}" --features 40379 --mix-memory 29 --form-preview
python bridge_bench.py "$src" "$arc/local-zstd.brg" "$rep/local-zstd.json" "${opts[@]}" \
  --mode zstd --level 22 --repeats 3

# 分别执行编码与解码。请使用新输出名
python bridge_codec.py encode "$src" "$arc/local-cpu.brg" --normalized --threads 8 \
  "${direct[@]}" --features 1467 --mix-memory 30
python bridge_codec.py decode "$arc/local-cpu.brg" work/restored/local-cpu --fast-utf8 --threads 8
cmp "$src" work/restored/local-cpu/wiki30m.txt
sha256sum "$src" work/restored/local-cpu/wiki30m.txt
```

`--mix-memory` 是哈希表槽数的以 2 为底的对数。大表会显著增加内存。29、30、31 三档的 C++ 进程分别约需 12、23、42 GiB，另需 Python 工作内存。内存小可在**编码时**改用 26 或 27，解码必须按档案配置重建状态。计数缓存与在线权重在两端从固定初态更新。文章重排使用字符对 TF-IDF，简繁候选来自 OpenCC。归档携带逆序索引、词表、分组和字形决策，解码无需原始目录、OpenCC 或 SciPy。

`--features` 选择位掩码。443 包含窗口计数、额外上下文、线性专家、组相联表、在线 MLP、后缀插值和历史匹配。1467 增加单后续路径。40379 增加 128 维在线词向量及分层二分类，使用部分混合模型残差更新。236987 再加按通道门控的递归状态，499131 在递归分支也用残差。输入只取已经解出的符号。仅在取得一个真实符号后才更新其输入向量。`--form-span 7` 将每 7 个有字形歧义的位置分为一组，显式存储组内的多数提示。0 表示不存该提示。

## 3. 保留低位的双向网络

按 PCI 顺序，实验机器的 0、2 为 RTX A5000，1 为 RTX 4090。下面是可以独立运行的两项训练。双向模型输入是每个字符频率 ID 的低 11 位及块内上下文，输出是剩余高位的分布。因果 GRU 则根据已解出的低位预测下一个低位。GRU 可以用上一节的 CPU 在线编码器替代。每个 checkpoint 都保留训练文字的摘要、模型和训练参数。

```bash
q=work/weights/bridge
s=work/weights/stream
predictor=(--architecture residue --hint-bits 11 --single-code --cell lstm --block 64 \
  --batch 512 --lr .003 --amp fp16 --cosine)
CUDA_VISIBLE_DEVICES=0 python context_train.py "$src" "$q/demo-h96.pt" "${predictor[@]}" \
  --hidden 96 --width 64 --layers 2 --epochs 50
CUDA_VISIBLE_DEVICES=2 python context_train.py "$src" "$q/demo-h64.pt" "${predictor[@]}" \
  --hidden 64 --width 48 --layers 1 --epochs 40
CUDA_VISIBLE_DEVICES=2 python stream_model.py "$src" "$s/demo-40.pt" --bits 11 \
  --block 256 --batch 128 --epochs 40 --lr .0028
CUDA_VISIBLE_DEVICES=2 python stream_model.py "$src" "$s/demo-100.pt" --bits 11 \
  --block 512 --batch 64 --epochs 60 --lr .00065 --initialize-from "$s/demo-40.pt"
```

仓库随附的单份 BiLSTM 对应混合量化版，可以直接按[固定权重指南](WEIGHTS.md)完成编码，无需训练。下面的快速双网络示例还需要 GRU 权重，可用上面的训练命令生成。下方使用原实验的文件名。新训练时将路径换为上面的 `demo` 输出。两张 A5000 可分别训练不同模型。最初按原始字节训练的双卡 DDP 及 NVLink 配置在 [原版说明](BYTE_EXPERIMENTS.md)。

```bash
make cuda NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_89
export CUDA_VISIBLE_DEVICES=1
q=work/weights/bridge
s=work/weights/stream
base=(--mode bridge --checkpoint "$q/code11-h96.pt" --batch 8192 --precision int6 \
  --weight-layout symbols --correction wide --compact --level 19)
python bridge_bench.py "$src" "$arc/local-fast.brg" "$rep/local-fast.json" "${opts[@]}" \
  "${base[@]}" --payload-codec neural --stream-checkpoint "$s/b11-long-h256.pt" \
  --stream-precision int6 --stream-batch 8192 --stream-block 8192 --stream-align 128 \
  --stream-cache 50 160 300 520 840 1000 1200 1600
python bridge_codec.py decode "$arc/local-fast.brg" work/restored/local-fast --fast-utf8 --threads 8
cmp "$src" work/restored/local-fast/wiki30m.txt

plan=work/reports/diagnostics/local-plan.json
python -m dense.tune "$src" "$q/code11-h96.pt" "$plan" --target .99 --target-body .99
temp=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["temp"])' "$plan")
python bridge_bench.py "$src" "$arc/local-plan.brg" "$rep/local-plan.json" "${opts[@]}" \
  "${base[@]}" --payload-codec context --articles work/data/wiki30m --order-policy cluster \
  --mix-memory 30 --mix-rate 4 --features 1467 --bit-budget --fold han --variant-memory 25 \
  --weight-plan "$plan" --temperature "$temp"
```

`--correction wide` 每组最多 262,144 个位置，共用 rANS 初始状态和长度，屏蔽当前低位无法组成的高位。它传输精确高位。混合位宽方案按张量组选择 4 至 8 位，并写入量化尺度与精度表。计划文件内有抽样估计值，实际大小和准确率取自完整基准。档案不依赖外部训练 checkpoint 或这个 JSON。

## 4. 在线 Transformer

这是可选的慢速路线。使用 [NNCP 2024-06-05](https://bellard.org/nncp/) 及其 LibNC 运行库。新环境编译用下列命令。**已有正式档案时请保留对应二进制**，归档会拒绝 GPU 型号或二进制签名不一致的解码器。

```bash
python setup_nncp.py
make -j4 all mix extended history radix fusion compact forms
export CUDA_VISIBLE_DEVICES=2
trace=work/build/traces/demo-replay6
python -m dense.prepare "$src" "$trace" --originals work/data/wiki30m \
  --fold han --order-policy cluster --symbols 4096 --profile replay6
python bridge_bench.py "$src" "$arc/local-online.brg" "$rep/local-online.json" "${opts[@]}" \
  --mode tokens --payload-codec nncp --direct-symbols 4096 --online-profile replay6 \
  --use-trace "$trace" --features 1467 --mix-memory 30 --mix-rate 3 \
  --fold han --order-policy cluster --variant-memory 25 --form-span 0 --form-rate 5 \
  --form-preview --bit-budget --compact --level 19
python bridge_codec.py decode "$arc/local-online.brg" work/restored/local-online --threads 8 --fast-utf8
cmp "$src" work/restored/local-online/wiki30m.txt
```

`dense.prepare` 的输入、历史概率和普通算术流只供编码优化。复用前先重编码并核对普通流。交付归档只含紧凑流和配置信息。解码进程逐步从零训练，模型只用已经解出的数据，完全不读取编码轨迹。编码时间计入轨迹生成。控制随机性仍不足以保证 A5000 和 4090 的浮点计算逐位一致，必须用匹配的设备及软件。在线训练时只运行自己的作业，确保内存充足。

## 5. 外层压缩、汇总与校验

```bash
python outer_bench.py "$arc/local-fast.brg" --reports "$rep" --output "$rep/outer-local-fast.json" \
  --levels 3 19 22 --keep "$arc/zstd" --source "$src"
python bridge_report.py "$rep/local-final.json" "$rep/local-fast.json" "$rep/local-zstd.json" \
  --output "$rep/local-comparison.html" --samples local-final local-fast
python -m unittest discover -s tests -v
```

`outer_bench.py` 保留更小的版本，`bridge_codec.py decode` 会识别一层完整的 zstd 帧。基准每次在新 Python 进程读归档、恢复路径和文件、校验长度和摘要，再由外部程序逐字节比对。训练集就是这份待归档语料。预览中的漏字和多字可通过编辑距离对齐，最终验收要求字节、长度、路径、摘要全部一致。

SwanLab 训练加 `--swanlab cloud --workspace pang_cream --project Interesting`，基准和汇总加 `--publish`。在线训练用 `dense.prepare --publish`，随后基准可用 `--publish --run-id ID --step 12000` 追加到相同实验。曲线只跟踪变化量，大小和参数在静态表，六个对照片段在 `restored`。
