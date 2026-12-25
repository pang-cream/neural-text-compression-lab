# 实验附件与校验

源码仓库提供实验代码、统计表、语料来源和词表。大文件按用途拆分。每个 ZIP 内都从同一级目录开始，按需解压到 `work/delivery/round2/` 即可。相同路径的公共文件具有相同的 SHA-256。

| 文件 | 内容 | 用途 |
| --- | --- | --- |
| `wiki30m-data.zip` | `dataset/`、来源记录、词表和逐篇索引 | 还原归并后的目标文本，也可按[数据卡](../DATASET.md)从固定上游修订自行构建 |
| `fixed-weights.zip` | `weights/`、词表、量化配置及索引 | 检查四个固定网络的 SafeTensors，见[模型卡](../WEIGHTS.md) |
| `verified-archives.zip` | `archives/`、`runtime/`、归档校验值和来源索引 | 恢复已验证的文件，含单卡在线版与 zstd 对照 |

单卡 Transformer 的网络参数随解码过程重建，使用归档和对应运行库即可，无须下载研究权重。附带的四份固定模型不能替代这套解码器。

## 校验方法

每个压缩包中都有独立的文件清单。整个 ZIP 的摘要见 [SHA256SUMS](SHA256SUMS)。假设已将 `verified-archives.zip` 保存到 `work/downloads/`，从源码根目录执行以下示例。

```bash
mkdir -p work/delivery/round2
(cd work/downloads && sha256sum --check --ignore-missing ../../publication/SHA256SUMS)
unzip -n work/downloads/verified-archives.zip -d work/delivery/round2
(cd work/delivery/round2 && sha256sum --check --quiet verified-archives.sha256)
bash publication/reproduce.sh decode-zstd
```

其他两份清单分别为 `wiki30m-data.sha256` 和 `fixed-weights.sha256`。请在新目录中解压，避免混用旧版文件。文件校验值只能发现差异，仍需确认下载来源可信。硬件与环境限制见[复现文档](README.md)。

保留数据包内的逐篇贡献者索引、许可、来源、预处理说明以及运行库随附声明，详见[第三方说明](../THIRD_PARTY.md)。原始百科目录与最终归并文件的无损范围不同。
