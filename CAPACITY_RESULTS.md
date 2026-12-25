# 同语料重建的容量与训练轮数

评估固定使用参加训练的 11,693 篇文章、41,378,988 个 Unicode token。每块 64 个字符，隔一个保留一个锚点，共 20,689,494 个待预测字符。常规恢复对照固定 FP16、推理 batch 512、置信度阈值 0.10。覆盖率和全部命中率均以待预测字符为分母，已输出准确率以实际输出的待预测字符为分母。所有归档从新进程完整恢复并逐字节校验。 [SwanLab 汇总](https://swanlab.cn/@pang_cream/Interesting/runs/lmaou8m6)

| 模型 | 轮数 | 参数量 | 覆盖率 | 已输出准确率 | 全部待预测命中率 | 全输出准确率 | 归档 MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H64 双向 1 层 | 50 | 544,177 | 50.29% | 43.20% | 21.73% | — | 52.34 |
| H64 双向 1 层 | 1000 | 544,177 | 51.36% | 43.76% | 22.48% | 26.79% | 52.21 |
| H128 双向 1 层 | 50 | 690,737 | 56.16% | 45.14% | 25.35% | 29.22% | 51.98 |
| H64 双向 2 层 | 50 | 643,505 | 53.05% | 48.61% | 25.79% | 30.00% | 51.68 |
| H64 单向 1 层 | 50 | 503,665 | 31.38% | 38.45% | 12.07% | 17.50% | 53.71 |
| H64 双向 2 层加每块向量 | 100 | 42,039,522 | 79.57% | 59.29% | 47.17% | 48.31% | 129.97 |
| 逐位置记忆容量对照 | 12 | 42,022,513 | 100.00% | 100.00% | 100.00% | 100.00% | 111.78 |

全输出准确率将阈值设为 0，由模型填满所有待预测位置。H64 单层从 50 轮到 1,000 轮，固定阈值的全部命中率提高约 0.75 个百分点。50 轮时加宽提高 3.62 个百分点，加深提高 4.06 个百分点。两层双向的归档是共享网络中最小的 51.68 MB。单向只利用左侧锚点，同轮命中率下降。 [原训练曲线](https://swanlab.cn/@pang_cream/Interesting/runs/k87spbrj) · [加深结果](https://swanlab.cn/@pang_cream/Interesting/runs/bqgcslyi) · [加宽结果](https://swanlab.cn/@pang_cream/Interesting/runs/ygltzu8s) · [单向结果](https://swanlab.cn/@pang_cream/Interesting/runs/9hylutvr)

将两层双向的阈值调到 0.60，已输出字符准确率为 91.94%，同时只覆盖 10.91% 的待预测位置，命中全部待预测字符的 10.03%。按块向量版在同阈值时，三项分别为 91.22%、33.81% 和 30.84%。 阈值与覆盖率总表（`work/reports/capacity/summary.html`）

## 逐位置记忆容量对照

冻结已经训练好的两层双向网络，给每个待预测位置增加一对可训练坐标，分别拟合目标字符 ID 的高、低位。初值统一设为 0.5，用批量 SGD 优化坐标的平方误差。解码时，这些坐标提供字符分数，冻结网络的分数仍参与选择。对照用两张 A5000、每卡 batch 1024 拟合 12 轮。

部署 FP16 后，20,689,494 个待预测字符全部直接命中。归档纠错数据只有 103 字节的压缩零位图，84,045,026 字节模型权重全部计入归档。完整归档 111,781,235 字节，原文 108,968,229 字节，同口径 zstd 归档 50,162,261 字节。4090 推理加结果回传为 58.68 MB/s，整档解码为 21.86 MB/s。全部 11,693 篇零差异恢复，SHA‑256 为 `80607927f23e6a242d7f58274994106a3644fa5063f8722338b3f5f3187f2947`。 [拟合曲线](https://swanlab.cn/@pang_cream/Interesting/runs/ypz423sw) · [六条抽样和全文恢复](https://swanlab.cn/@pang_cream/Interesting/runs/82vpfcie)

每块向量与逐位置坐标的参数量接近，重建准确率差异很大。逐位置坐标让权重承担了每个位置的字符信息，达到了 90% 的同语料重建目标，权重开销也超过了压缩所节省的空间。

## 复现

以下命令在 实验主机运行，训练语料为 `work/data/wiki30m`，权重和实验报告分别存放在 `work/weights/capacity` 和 `work/reports/capacity`。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL
export NCCL_P2P_DIRECT_DISABLE=1 NCCL_CUMEM_ENABLE=0
CUDA_VISIBLE_DEVICES=2,0 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  context_train.py work/data/wiki30m work/weights/capacity/h64-l2-repro.pt \
  --epochs 50 --batch 1024 --block 64 --stride 2 --hidden 64 --layers 2 \
  --direction bidirectional --amp fp16
CUDA_VISIBLE_DEVICES=2,0 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  context_slot_fit.py work/data/wiki30m work/weights/capacity/h64-l2-repro.pt \
  work/weights/capacity/slot-repro.pt --epochs 12 --batch 1024
CUDA_VISIBLE_DEVICES=1 python context_codec.py bench \
  work/data/wiki30m work/weights/capacity/slot-repro.pt work/reports/capacity/slot-repro.json \
  --dtype fp16 --batch 512 --confidence 0.10 --samples 6
```

汇总 CSV（`work/reports/capacity/summary.csv`） · 逐位置记忆核验 JSON（`work/reports/capacity/h64-l2-slot-ceiling/epoch0012.json`）
