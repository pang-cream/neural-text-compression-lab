# 配套的编解码工具

这四个压缩包只提供实验所用的程序和配套文件，未包含语料、模型权重或概率轨迹。运行 `sha256sum -c publication/SHA256SUMS` 核验仓库中的文件。仅在确认来源可信后使用可执行程序。

| 文件 | 大小（字节） | 适用方案 |
| --- | ---: | --- |
| [cpu-dual.tar.xz](cpu-dual.tar.xz) | 83,196 | zstd、单词表及双词表 CPU 解码源码 |
| [cpu-six.tar.xz](cpu-six.tar.xz) | 95,680 | 六词表 CPU 解码源码 |
| [gpu-single.tar.xz](gpu-single.tar.xz) | 757,292 | 单卡在线 Transformer 解码源码、NNCP 后端及 LibNC |
| [nncp-encoder.tar.xz](nncp-encoder.tar.xz) | 725,196 | 生成在线轨迹和重放所用的 NNCP 程序及 LibNC |

[复现脚本](../publication/reproduce.sh)将所需工具解开到 `work/build/`，校验内部清单，再编译本地依赖。GPU 方案依赖匹配的显卡、驱动和计算库。独立解码使用原始二进制文件的 SHA-256 核对部署版本。自编译版本应重新编码和验收。硬件与软件版本见[复现指南](../publication/README.md)，上游版本、许可及修改说明见[第三方组件](../THIRD_PARTY.md)。
