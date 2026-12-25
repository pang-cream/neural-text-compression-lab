# Neural Text Compression Lab

**English** · [简体中文](README.zh-CN.md)

Neural text compression experiments on 30 million Chinese characters. Compare BiLSTM, GRU, and online Transformer models with zstd on archive size, decoding speed, and byte-for-byte recovery.

**Can a neural network memorize a book so completely that the weights become the archive?** We started with a BiLSTM that received a block number and a position. It missed 99,208,295 bytes. A later model filled every missing character correctly, but the archive exceeded the original by 2.81 MB. The smallest verified archive came from a different approach. Both endpoints learn from the same history, so the decoder can reconstruct the model as it reads.

[Experiment history](statistics/历程.md) · [Measurements](statistics/comparison.csv) · [Training commands](RUNBOOK.md) · [Dataset](DATASET.md) · [Vocabulary](dataset/tokenizer/vocab.tsv) · [Model details](WEIGHTS.md)

## Results

The smallest verified archive was **19,368,908 bytes**, or 19.42% of the normalized input. It used **39.61% less space than zstd level 22** on the same file. Full recovery took 5 hours 51 minutes. We did not reach the 5 MB target.

| Method | Archive (bytes) | Full decode | Throughput (MB/s) | Record |
| --- | ---: | ---: | ---: | --- |
| zstd level 22 | 32,071,340 | 0.42 s | 236.41 | [Baseline](statistics/comparison.csv) |
| 24 bidirectional GRU experts + anchor GRU | 68,518,746 | 7.57 s | 13.17 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/z991ltah) |
| INT6 BiLSTM + GRU | 25,070,495 | 7.44 s | 13.40 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/y86f208r) |
| Mixed-precision BiLSTM + CPU context model | 22,625,522 | 22 min 24 s | 0.074210 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/kfvzlax6) |
| CPU LSTM, six vocabularies | 20,571,575 | 5 h 46 min | 0.004802 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/7mf0hd6b) |
| 10-layer online Transformer + CPU | 19,368,908 | 5 h 51 min | 0.004737 | [SwanLab](https://swanlab.cn/@pang_cream/Interesting/runs/fxfptooc) |

**What is lossless?** Early experiments recovered 11,693 files totaling 108,968,229 bytes. Later experiments replaced each run of punctuation and whitespace with one U+001E marker. That preprocessing discards the original separators. All six rows above restore the resulting **99,716,595-byte file** exactly. We decoded in a fresh process, compared every byte, and checked SHA-256. Training, tuning, and evaluation used the same corpus. The results do not measure generalization to unseen text.

The three fixed neural models ran on an RTX 4090. The online Transformer used one RTX A5000 alongside the CPU. The zstd and GRU expert timings are medians of three runs. Each other row reports one full decode. See the [hardware and software versions](publication/README.md).

Archive sizes include all required model weights, hints, correction streams, vocabularies, ordering metadata, and headers. The online Transformer rebuilds its 85,518,208 parameters during decoding. Its archive plus the 757,292-byte decoder package totals **20,126,200 bytes**. A compatible RTX A5000 and runtime are required. Full decode includes model initialization, online learning where applicable, internal checks, and file output. External byte comparison is timed separately. One MB is 1,000,000 bytes.

<details>
<summary>Archive size by architecture, training schedule, and encoding method</summary>

![Verified archive sizes for the original directory and normalized file](docs/images/archive-size-en.png)

[Chart data](statistics/milestones.csv) · [All verified measurements](statistics/all-archives.csv) · [Detailed results](ROUND2_RESULTS.md)

</details>

## Run a small CPU example

From the project root, use Bash on Linux x86-64 with AVX2, GNU Make, G++ with OpenMP, and Python 3.11 or later. This example runs without a GPU, Wikipedia download, pretrained weights, or SwanLab account. Use fresh output paths each time.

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

The first example encodes and decodes a short Unicode file. `cmp` exits silently on success, and the two SHA-256 values should match. The last command benchmarks zstd level 22 using three independent decodes. Prediction accuracy is measured before correction. Archive verification always checks the final output.

## Reproduce the full experiment

The corpus comes from [Chinese Wikipedia on Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md), configuration `20231101.zh`. We took rows 0 through 11,692 of the first training shard, including the final article in full. The [data card](DATASET.md) documents the extraction commands, changes, attribution, and license terms. The [provenance file](dataset/provenance.json) pins the revision and hashes.

| Optional package | Purpose |
| --- | --- |
| `wiki30m-data.zip` | Normalized corpus, article attribution, checksums, and tokenizer |
| `fixed-weights.zip` | Four SafeTensors models for fixed BiLSTM and GRU experiments |
| `verified-archives.zip` | Nine verified archives, matching decoders, and checksums |

Source and measurements live in Git. The large artifacts are packaged separately. See the [package guide](publication/RELEASE.md) and [SHA-256 manifest](publication/SHA256SUMS). To restore the baseline, place `verified-archives.zip` in `work/downloads/`. Neither the original corpus nor the separate model package is required.

```bash
mkdir -p work/delivery/round2
(cd work/downloads && sha256sum --check --ignore-missing ../../publication/SHA256SUMS)
unzip -n work/downloads/verified-archives.zip -d work/delivery/round2
export DELIVERY="$PWD/work/delivery/round2"
(cd "$DELIVERY" && sha256sum --check --quiet verified-archives.sha256)
python -m pip install numpy zstandard
bash publication/reproduce.sh decode-zstd
```

To recover the smallest archive on matching hardware, check the [runtime requirements](publication/README.md) before running the following command. Expect several hours of online learning during decoding.

```bash
bash publication/reproduce.sh decode-single
```

The expected SHA-256 of `wiki30m.txt` is `2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe`. To compare against an independently prepared copy, extract `wiki30m-data.zip` into the same delivery directory and run `bash publication/reproduce.sh inputs` **before** decoding.

## How the codecs work

- [Byte model](BYTE_EXPERIMENTS.md). The network predicts bytes from addresses and positions. The archive stores compressed XOR residuals to correct the prediction.
- [Character models](ARCHITECTURE_RESULTS.md). The model fills gaps given alternating characters, or predicts the upper bits of a character ID given the lower bits. The [tokenizer](tokenizer.py) ranks Unicode code points by frequency, breaking ties by code point. Optional character folding stores enough information to restore the original forms.
- [Online coding](ROUND2_RESULTS.md). Both endpoints start from a fixed state and update their probability estimates from previously decoded symbols. The Transformer uses [NNCP](https://bellard.org/nncp/) and replays up to six earlier blocks. The archive carries no final weight snapshot.

The directory codec preserves relative paths, file contents, empty files, and empty directories. Permissions and timestamps are outside its scope. Compression provides no confidentiality.

[Working directories](work/README.md) · [Training curves](statistics/online-curves.csv) · [Deployment costs](statistics/deployments.csv) · [Third-party notices](THIRD_PARTY.md)

The detailed experiment notes are in Chinese. SwanLab links may require project access. The CSV files are available offline.
