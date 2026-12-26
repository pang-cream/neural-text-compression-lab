# 资料来源和第三方组件

## 数据、样例和文章

实验文本由中文维基百科各条目的贡献者撰写，来自 Hugging Face 上 Wikimedia 提供的 [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)。使用 `20231101.zh` 快照的一个有序子集。已做文本拼接与连续空白、标点归并。具体修订、可下载分片、改动、署名与许可见[数据卡](DATASET.md)。逐篇出处和编辑历史链接见[逐篇索引](dataset/articles.tsv)。复用文本、可还原归档和图文样例时应保留相关署名、许可及改动信息。

## NNCP 与 LibNC

在线 Transformer 使用 Fabrice Bellard 的 [NNCP](https://bellard.org/nncp/)（[2024-06-05 发布包](https://bellard.org/nncp/nncp-2024-06-05.tar.gz)，SHA-256 为 `7b4be2a5871186b82cd5f1c6137a8f6fed0d0c6b2bb281793db1f0be65831119`）。我们通过链接包装函数连接上下文混合器、导出概率、在进程间传递符号并在恢复后保存研究快照。实现见 `dense/trace.cpp`、`dense/snapshot.c` 和 `Makefile`。实验使用 NNCP 的 enwik8 配置作为起点，参数、输入符号和处理顺序按本项目设置。未使用 enwik8 数据。

NNCP 源码许可为 MIT。实测用的 NNCP 编码包和 GPU 解码包带有 `LICENSE.nncp` 与 `readme.txt`，请随相应组件保留。上游 readme 第 6 节注明其 LibNC 库以二进制形式提供并允许自由再分发。LibNC 的实现由上游提供。资料包不含 CUDA 驱动及系统 cuBLAS 环境。

## 其他组件

- [OpenCC](https://github.com/BYVoid/OpenCC) 的 `t2s` 规则和 [opencc-python-reimplemented](https://pypi.org/project/opencc-python-reimplemented/) 0.1.7 用于编码阶段的候选字形分组。解码根据档内词表及分组复原。
- [Zstandard](https://github.com/facebook/zstd) 与 [python-zstandard](https://github.com/indygreg/python-zstandard) 用作基准、部分段的压缩和数据传输。
- 固定神经网络采用 [PyTorch](https://pytorch.org/) 及 CUDA/cuDNN，研究用参数保存为 [SafeTensors](https://github.com/huggingface/safetensors)。
- 图表用 Pillow 和 [Noto Sans CJK SC](https://github.com/notofonts/noto-cjk/tree/Sans2.004) 绘制。字体采用 SIL Open Font License 1.1，字体文件未随包分发。工作簿由 XlsxWriter 生成，用 openpyxl 复核。曲线与比较样例见 [SwanLab 项目](https://swanlab.cn/@pang_cream/Interesting)，访问受项目权限控制。

本清单说明使用的第三方组件，不对项目原创代码、权重、文章和数据统一授予许可。对外发布前由相应权利人分别确定许可和发布范围。
