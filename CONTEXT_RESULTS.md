# 带锚点的字符 BiLSTM

每块 64 个 Unicode 码点，保存每隔一个位置的原始字符作为锚点。模型的输入是这些锚点和块内位置，双向 LSTM 用两侧上下文预测其余位置。输出限制在当前语料的可逆字符词表里。置信度低于部署阈值的位置留空，原始预测文本因此允许比原文短。

漏字的位置由相同的推理结果确定，纠错流保存用于补回这些位置的真实字符 ID。对已经输出的字符，纠错流用位图标记需要替换的位置，再按位置顺序保存真实字符 ID。锚点和纠错数据分别经 zstd 压缩。归档同时计入词表、权重、两个压缩流和路径与文件长度清单。原始预测的展示用字符 ID 做编辑距离对齐。纠错后的归档从独立进程恢复，检查原始路径和字节，并核对 SHA-256。

## 训练与复现

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL
export NCCL_P2P_DIRECT_DISABLE=1 NCCL_CUMEM_ENABLE=0
CUDA_VISIBLE_DEVICES=2,0 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  context_train.py work/data/wiki30m work/weights/context/repro.pt \
  --epochs 1000 --batch 1024 --block 64 --stride 2 --hidden 64 --width 32 \
  --amp fp16 --snapshot-epochs 1 5 10 50 100 250 500 750

CUDA_VISIBLE_DEVICES=1 python context_codec.py bench \
  work/data/wiki30m work/weights/context/repro.epoch1.pt work/reports/context/repro-epoch1.json \
  --dtype fp16 --batch 512 --confidence 0.1 --samples 6
```

`--batch 1024` 是每张训练卡的块数。4090 自动验证第 1、5、10、50、100、250、500、750 和 1000 轮的权重，独立运行编码、解码和字节比较。每个验证点保存 JSON 和 6 条原文／可漏字预测／纠错恢复 HTML 对照。 [训练曲线](https://swanlab.cn/@pang_cream/Interesting/runs/k87spbrj)

CUDA 小样本测试使用 177 个原始字节、3 个文件，刻意让预测漏掉全部 31 个待填字符。字符编辑对齐得到漏 31 个、插入 0 个，补全后 177 字节完全一致。SHA-256 为 `a51ecad008e68be9578b284165107ce5e36375e3019a3e62a6e7ccc13cc9e926`。

## 全量快照

正式语料为 11,693 个文件、108,968,229 字节。已完成的快照均逐字节恢复全文，SHA‑256 为 `80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947`。下表的漏字和错字只统计模型需要预测的位置。推理吞吐包含模型执行和结果回传，完整解码还包含读取归档、补字和文件写出。

| 轮次 | 原始预测漏字 | 原始预测错字 | 无损归档 B | 4090 推理 MB/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15,781,485 | 3,087,896 | 54,447,383 | 65.77 |
| 5 | 12,183,835 | 4,907,984 | 53,117,284 | 65.93 |
| 10 | 11,484,199 | 5,203,404 | 52,744,031 | 63.38 |
| 50 | 10,284,669 | 5,909,652 | 52,339,910 | 65.94 |
| 100 | 10,362,152 | 5,792,925 | 52,281,192 | 65.89 |
| 250 | 9,990,029 | 6,073,608 | 52,234,860 | 65.26 |
| 500 | 9,999,108 | 6,031,041 | 52,209,183 | 66.79 |
| 750 | 9,812,651 | 6,182,004 | 52,191,981 | 61.19 |
| 1000 | 10,064,369 | 5,975,060 | 52,214,315 | 65.76 |

9 个快照均已通过全文校验。阈值 0.10 下，全部待填位置的命中率从第 50 轮的 21.73% 提高至第 1,000 轮的 22.48%。最小归档出现在第 750 轮，仍比同语料的 zstd -3 归档（50,162,261 字节）大约 4.05%。[自动全文校验](https://swanlab.cn/@pang_cream/Interesting/runs/fcqwkrww) · 第 1,000 轮六条对照（`work/reports/context/epoch1000.html`）
