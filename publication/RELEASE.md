# 仓库文件与校验方法

直接用 Git 克隆仓库即可获得语料和选定的权重。两份文件都是普通 Git 对象，无需 Git LFS。命令在仓库根目录运行。

| 文件 | 字节 | 用途 |
| --- | ---: | --- |
| [dataset/wiki30m.txt.zst](../dataset/wiki30m.txt.zst) | 32,071,054 | zstd 22 压缩的归并文本，解开得到 99,716,595 字节 |
| [dataset/articles.tsv](../dataset/articles.tsv) | 3,989,392 | 11,693 篇文章的作者历史链接、偏移量、字节长度和校验值 |
| [code11-h96.safetensors](../weights/fixed/code11-h96.safetensors) | 2,191,732 | 两层 BiLSTM，训练 50 轮，547,335 个参数 |
| [配套编解码工具](../runtime/README.md) | 1,661,364 | 两份 CPU 解码源码、单卡在线解码包和 NNCP 编码包，含第三方声明 |

这份 BiLSTM 对应 [22,625,522 字节的归档](https://swanlab.cn/@pang_cream/Interesting/runs/kfvzlax6)，在已验证的固定权重方案里最小。网络结构和原始训练参数见[权重元数据](../weights/fixed/code11-h96.json)，4 至 6 位的量化方案见[位宽表](../weights/fixed/mixed-plan.json)。其他固定网络只公开代码与实测记录。在线 Transformer 的参数在解码时重建。

## 恢复归并文本

```bash
sha256sum --check publication/SHA256SUMS
python -m pip install 'zstandard>=0.23'
python -m publication.inputs dataset --target work/data/wiki30m-normalized/wiki30m.txt
```

`publication.inputs` 按[来源信息](../dataset/provenance.json)校验压缩文件、归并文本、词表、每篇切片与整体长度。也可以用 zstd 命令行读取正文并与已生成的文件比较。

```bash
zstd -dc dataset/wiki30m.txt.zst | cmp - work/data/wiki30m-normalized/wiki30m.txt
```

`.zst` 与基准实验使用相同的标准数据帧。实验用 `.brg` 还包含 286 字节头部及清单，合计 32,071,340 字节。归并时已舍弃原标点和空白的具体写法。恢复原始目录需按[数据卡](../DATASET.md)从固定的维基百科分片重新提取。

## 复现实验

仓库省去了重复存储同一份语料的实验归档。按[模型卡](../WEIGHTS.md)或[复现指南](README.md)在本地编码并用独立进程完整恢复。统计表中的 `.brg` 名称标识历史测量，包含文件、模型和必要的附加数据。运行库和 GPU 兼容性要求见[复现指南](README.md)。使用前核验[文件清单](SHA256SUMS)及来源。

复用语料、可逆归档或样例时应保留逐篇来源、许可和预处理说明。相关条款见[第三方组件和数据来源](../THIRD_PARTY.md)。
