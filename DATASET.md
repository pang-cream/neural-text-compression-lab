# 数据卡 · 中文维基百科首批 3,000 万汉字

## 来源与抽取范围

使用 Hugging Face 的 [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) 中文配置 `20231101.zh`、`train` 划分。固定仓库修订为 `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`。这是实验使用的处理后文章文本，网页标记等在上游已经过处理。

- [固定版本数据卡](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md) · [首分片下载](https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh/train-00000-of-00006.parquet)
- 分片 `20231101.zh/train-00000-of-00006.parquet`，587,109,027 字节，230,792 行，SHA-256 为 `853ddf4a138c792ad7386d6de831788f96326c03e1e3349f7a315498392e8b56`。
- 按分片顺序取第 0 至 11,692 行，包含两端。只将 `text` 写入 UTF-8 文件，文件名为零起点的 8 位行号加 `.txt`，不添加标题、换行或边界字节。上游页面 ID 与行号各自记录。前 11,692 篇有 29,997,969 个汉字。读完下一篇才达到 3,000 万，保留了该篇全文。
- 汉字按 `fetch_wiki.HAN` 所列 Unicode 码位区间计数。其他字符数、位置和每字符位数的分母按 Unicode 码点计，不按 UTF-8 字节或字形簇计。
- 这批有序的百科文章存在选取偏差。全部文本用于训练、调参和同语料恢复，没有留出验证集。不能据此推断在新文档、对话或随机文本上的命中率及压缩率。

## 两种目标

| 目标 | 文件数 | UTF-8 字节 | 码点 | 汉字 |
| --- | ---: | ---: | ---: | ---: |
| A · 抽取的原文目录 | 11,693 | 108,968,229 | 41,378,988 | 30,000,177 |
| B · 最终归并文件 `wiki30m.txt` | 1 | 99,716,595 | 39,630,696 | 30,000,177 |

原文按相对路径排序拼接的 SHA-256 为 `80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947`。归并文件 SHA-256 为 `2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe`。

先拼接原文。若字符满足 Python `str.isspace()` 或 `unicodedata.category(c).startswith("P")`，就把连续的这样一段字符合为一个 U+001E（十六进制字节 `1E`）。例如 `甲，  \n乙` 写为 `甲\u001e乙`，其中 `\n` 和 `\u001e` 分别表示一个换行和一个占位符。原文没有 U+001E。共生成 4,406,432 个占位符，剩余正文 35,224,264 个码点。生成词表时用 Python 3.12、Unicode 15.0.0。若使用其他 Unicode 版本，请先核对归并文件摘要。

此步骤舍弃了原始符号、重复次数和空白写法，共减少 9,251,634 字节。**只承诺从最终归档无损恢复 B**。早期单独回填分隔符的实验则将对应数据另计，恢复 A。跨文件的分隔符段在来源索引中归给起始文件。最终归档内的文章置换和长度索引服务于逆向排序，输出仍是一个文件。

## 仓库中的数据

| 文件 | 用途 |
| --- | --- |
| [wiki30m.txt.zst](dataset/wiki30m.txt.zst) | 32,071,054 字节的标准 zstd 帧，解开得到目标 B。基准归档另计 286 字节封装 |
| [articles.tsv](dataset/articles.tsv) | 逐篇行号、文件名、页面 ID、题名、上游 URL、贡献历史、A 和 B 的偏移、字节数、字符数、SHA-256 |
| [provenance.json](dataset/provenance.json) | 版本、来源、抽取界限、计数方法与文件摘要 |
| [tokenizer/vocab.tsv](dataset/tokenizer/vocab.tsv) | 对 B 的 14,255 种字符按频数降序、同频按码点升序分配 ID，含频数与可读表示 |
| [tokenizer/tokenizer.json](dataset/tokenizer/tokenizer.json) | 语料摘要、词表大小、占位符与填充 ID |

`articles.tsv` 是带引号转义的制表符分隔文件。用 `csv.DictReader(f, delimiter="\t")` 读取，`title_json` 再经 `json.loads` 得到标题。所有起点以 0 开始，`raw_start` 和 `target_start` 以字节计，终点由起点加字节数得到，不含终点。`page_url` 和 `history_url` 用于查找文章及贡献者，站点现行历史可能包含快照之后的编辑。复现以固定分片及摘要为准。

训练词表由 `tokenizer.py` 实现。最后的直接编码方案还会基于 OpenCC `t2s` 的单字符建议分组简繁字形，按上下文重新排列高频字，形成 11,831 个基础字。4,096 个熵编码符号中，0 至 4,031 直接表示高频基础字，4,032 至 4,095 是转义前缀。对长尾 ID，减去 4,032 后用高 6 位选择前缀，再发送低 8 位。字形决策、词表、置换等均计入归档。恢复 B 不依赖本数据包和 OpenCC。

## 复现和审计

在仓库根目录执行 `zstd -dc dataset/wiki30m.txt.zst` 可直接读取归并文本。也可以执行下面的命令，逐项核对 11,693 篇的归并片段、偏移和 SHA-256，生成目标 B 和用于文章排序的归并片段目录。

```bash
python -m pip install zstandard
python -m publication.inputs dataset \
  --target work/data/wiki30m-normalized/wiki30m.txt --pieces work/data/wiki30m-pieces
```

归并片段与从原目录计算的归并长度逐篇一致。编码时可将 `--articles` 或 `--originals` 指向 `work/data/wiki30m-pieces`。该目录只含 B 的切片，不能由此恢复 A。若需重建原文目录、独立复核上游分片与抽取步骤，使用以下命令。

```bash
python -m pip install numpy zstandard pyarrow
mkdir -p work/data/{sources,manifests}
curl -fL --retry 3 -o work/data/sources/wikipedia-zh-00000.parquet \
  'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh/train-00000-of-00006.parquet?download=true'
python fetch_wiki.py work/data/wiki30m --parquet work/data/sources/wikipedia-zh-00000.parquet \
  --min-han 30000000 --manifest work/data/manifests/wiki30m-source.json
python normalize_text.py work/data/wiki30m work/data/wiki30m-normalized/wiki30m.txt \
  --tokenizer-dir work/tokenizer/normalized
echo '2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe  work/data/wiki30m-normalized/wiki30m.txt' | sha256sum -c -
python -m publication.dataset --out work/delivery/round2/dataset
```

`fetch_wiki.py` 校验下载分片。`publication/dataset.py` 逐篇对照分片、目录和抽取记录，用正则表达式独立复算整份归并文本，再验证传输文件解开后的字节。仓库使用 python-zstandard 0.26.0、压缩级别 22、8 个工作线程并写入校验和。不同版本或线程配置可能改变压缩后的字节。请以解压后的摘要为准。

## 署名、改动和许可

文字来自中文维基百科各条目的贡献者，经 Wikimedia 的维基百科转储和 Hugging Face 上的 `wikimedia/wikipedia` 获取。感谢各条目作者。索引中的页面和历史链接提供逐条署名途径。本文和数据包所做改动包括抽取有序子集、拼接、归并连续标点和空白，以及为实验生成可逆的词表与压缩表示。归并处理可能改变句义，数据不适合作为原文引文或事实依据。

[上游数据卡的许可声明](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md#licensing-information) 同时列出 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 和 [GFDL](https://www.gnu.org/licenses/fdl-1.3.html)，并说明部分文本可能仅按 CC 条款提供。复用文字、样例和可还原内容时，请保留上游署名、来源链接、许可链接、逐条索引和改动说明，依适用的相同方式共享条款再分发。发布前核对 [Wikimedia 转储法律说明](https://dumps.wikimedia.org/legal.html) 与 [使用条款](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)。上游数据许可与项目原创代码和模型权重的许可需分别处理。
