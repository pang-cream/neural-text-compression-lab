# Neural Text Compression Lab

[English](README.md) · **简体中文**

用 3000 万个汉字做神经网络文本压缩实验，对比 BiLSTM、GRU、在线 Transformer 和 zstd 的完整归档体积、解压速度和逐字节恢复结果。

**能不能让网络背下一本书，只发权重就把书还原出来？** 第一版只把块号和位置告诉 BiLSTM，结果猜错了 99,208,295 个字节。后来有一版把所有空位都填对了，整包反而比原文大 2.81 MB。最终让文件变小的办法，是让压缩端和解压端从相同的历史文本中学习。解压的人可以边读边重建模型。

[实验历程](statistics/历程.md) · [实测数据](statistics/comparison.csv) · [训练命令](RUNBOOK.md) · [数据来源](DATASET.md) · [词表](dataset/tokenizer/vocab.tsv) · [模型说明](WEIGHTS.md)

## 实验结果

最小的已验证归档有 **19,368,908 字节**，占归并文件的 19.42%，比同一输入的 zstd 22 归档小 **39.61%**。完整恢复约需 5 小时 51 分钟。5 MB 的目标没有达到。

| 方案 | 归档字节 | 完整恢复 | 解码吞吐（MB/s） | 记录 |
| --- | ---: | ---: | ---: | --- |
| zstd 22 | 32,071,340 | 0.42 秒 | 236.41 | [基准](statistics/comparison.csv) |
| 24 个双向 GRU 专家 + 锚点 GRU | 68,518,746 | 7.57 秒 | 13.17 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/z991ltah) |
| INT6 BiLSTM + GRU | 25,070,495 | 7.44 秒 | 13.40 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/y86f208r) |
| 混合量化 BiLSTM + CPU 上下文模型 | 22,625,522 | 22 分 24 秒 | 0.074210 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/kfvzlax6) |
| CPU 六词表 LSTM | 20,571,575 | 5 小时 46 分钟 | 0.004802 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/7mf0hd6b) |
| 10 层在线 Transformer + CPU | 19,368,908 | 5 小时 51 分钟 | 0.004737 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/fxfptooc) |

**哪些内容能无损恢复？** 早期实验恢复 11,693 个原文件，共 108,968,229 字节。后期将连续标点和空白合成一个 U+001E，原分隔符的具体写法在预处理时丢失。上表六项恢复的是同一份 **99,716,595 字节的归并文件**。每项都另起进程完整解压、逐字节比较并校验 SHA-256。训练、调参、验收使用同一份语料，结果不能用于判断未见文本上的表现。

三种固定网络方案在 RTX 4090 上恢复。在线 Transformer 使用一张 RTX A5000 和 CPU。zstd 和 24 专家版取三次恢复的中位数，其他各测一次。详见[硬件与软件版本](publication/README.md)。

归档包含恢复所需的全部权重、提示、纠错流、词表、排列索引和文件头。在线 Transformer 在解压时重建 85,518,208 个参数。最小归档另加 757,292 字节配套解码包，合计 **20,126,200 字节**，仍需匹配的 RTX A5000 和运行环境。恢复用时包括初始化、内部校验和写出。在线模型还计入重新学习的时间。外部逐字节比较另计。1 MB 按 1,000,000 字节算。

<details>
<summary>查看完整归档体积随网络结构、训练量和编码方式的变化</summary>

![从字节 BiLSTM 到在线 Transformer 的完整归档体积](docs/images/archive-size.png)

[折线图数据](statistics/milestones.csv) · [全部已验证测量](statistics/all-archives.csv) · [详细报告](ROUND2_RESULTS.md)

</details>

## 先在 CPU 跑通

在项目根目录用 Bash 执行。需要支持 AVX2 的 Linux x86-64 环境、GNU Make、支持 OpenMP 的 G++ 和 Python 3.11 及以上版本。无需显卡、维基百科全文、预训练权重或 SwanLab 账号。每次运行请使用新输出路径。

```bash
python -m pip install 'numpy>=1.26' 'zstandard>=0.23'
make -j4 all context compact forms work/build/context_radix
mkdir -p work/{archives/smoke,reports/smoke,restored,data/demo}
python -c 'from pathlib import Path; Path("work/data/demo/check.txt").write_bytes(("繁簡文字和数字2026"+chr(30)+"可逆压缩"*10).encode()*1024)'
src=work/data/demo/check.txt
archive=work/archives/smoke/check.brg
python bridge_codec.py encode "$src" "$archive" --normalized --mode tokens \
  --payload-codec context --features 1467 --mix-memory 17 --mix-rate 4 --compact
python bridge_codec.py decode "$archive" work/restored/check --fast-utf8
cmp "$src" work/restored/check/check.txt
sha256sum "$src" work/restored/check/check.txt

python bridge_bench.py "$src" work/archives/smoke/base.brg work/reports/smoke/base.json \
  --normalized --mode zstd --level 22 --repeats 3
```

第一组命令编码并解码一小份 Unicode 文本。成功时 `cmp` 没有输出，两行 SHA-256 应完全相同。最后一条命令用三个独立解码进程测试 zstd 22。命中率统计纠错前的预测，归档校验检查解压后的完整文件。

## 复现全文实验

语料来自 [Hugging Face 上的中文维基百科](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md)，配置为 `20231101.zh`。按顺序取训练集首分片第 0 至 11,692 行，保留最后一篇全文。[数据卡](DATASET.md)提供抽取命令、改动、署名和许可说明，[来源清单](dataset/provenance.json)给出固定版本与校验值。

### 在 CPU 上恢复语料

[归并语料](dataset/wiki30m.txt.zst)采用标准 zstd 格式，共 **32,071,054 字节**。表中 zstd 22 的实测归档另含 286 字节文件头和清单。[逐篇索引](dataset/articles.tsv)记录了 11,693 篇文章的出处和贡献历史。

```bash
python -m pip install 'zstandard>=0.23'
sha256sum --check publication/SHA256SUMS
python -m publication.inputs dataset --target work/data/wiki30m-normalized/wiki30m.txt
sha256sum work/data/wiki30m-normalized/wiki30m.txt
```

目标 SHA-256 为 `2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe`。脚本还会核对每篇文章的边界和摘要。已有 zstd 命令行工具时，也可以用 `zstd -dc dataset/wiki30m.txt.zst` 直接读取归并文本。占位符是字节 `0x1E`。

### 使用仓库里的 BiLSTM

仓库只提供一份[固定权重](weights/fixed/code11-h96.safetensors)和对应的[网络配置](weights/fixed/code11-h96.json)。选择 `code11-h96` 的依据是完整归档大小。它对应的 **22,625,522 字节**归档在所有携带固定权重且通过全文校验的方案中最小。研究权重文件为 2,191,732 字节，含 547,335 个参数。模型根据每个字符编号的低 11 位预测高位，恢复全文还需要低位提示流和纠错流。

先安装与运行环境匹配的 PyTorch，再在本地转换权重。

```bash
python -m pip install safetensors numpy zstandard
python -m publication.weights restore weights/fixed work/weights/imported
```

转换结果为 `work/weights/imported/bridge/code11-h96.pt`。按已发布的量化配置编码，见[固定网络复现命令](WEIGHTS.md)。全场最小的[在线 Transformer](https://swanlab.cn/@pang_cream/Interesting/runs/fxfptooc)由解码端从历史符号重新学习，无需下载权重。

[复现指南](publication/README.md)包含全文编码、独立解码与基准测试命令。仓库提供[配套工具](runtime/README.md)和[校验清单](publication/SHA256SUMS)。各方案的 `.brg` 归档在本地生成。详见[仓库文件说明](publication/RELEASE.md)。

## 压缩方法

- [字节模型](BYTE_EXPERIMENTS.md)根据块号和位置预测字节，把异或差值压缩后存入归档，用于纠错。
- [字符模型](ARCHITECTURE_RESULTS.md)尝试了隔字填空和给定字符编号低位、预测高位两种方法。[分词器](tokenizer.py)按出现频率降序编号，同频时按 Unicode 码点升序排列。合并简繁等字形时，另外记录恢复原字形所需的数据。
- [在线编码](ROUND2_RESULTS.md)让两端从相同初态出发，用已恢复的符号更新概率。Transformer 基于 [NNCP](https://bellard.org/nncp/)，最多回放前 6 块，归档中不保存训练末态权重。

目录模式保留相对路径、文件内容、空文件和空目录，不保留权限及时间戳。压缩不提供保密性。

[工作目录](work/README.md) · [训练曲线](statistics/online-curves.csv) · [部署成本](statistics/deployments.csv) · [第三方说明](THIRD_PARTY.md)

SwanLab 链接的可见范围取决于项目权限。仓库中的 CSV 可以离线查看。
