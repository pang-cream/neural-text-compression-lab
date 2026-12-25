"""An address-conditioned, one-layer bidirectional LSTM for byte blocks."""
import os

import torch
from torch import nn
from torch.nn import functional as F
from tokenizer import PAD_ID, VOCAB

RADIX = 64
DTYPES = dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)


class ByteLSTM(nn.Module):
    def __init__(self, block, hidden, blocks, head="byte"):
        super().__init__()
        self.block = block
        self.head = head
        width = min(hidden, 32)
        self.low = nn.Embedding(min(blocks, RADIX), width)
        self.high = nn.Embedding((blocks + RADIX - 1) // RADIX, width)
        self.position = nn.Parameter(torch.empty(block, width))
        nn.init.normal_(self.position, std=0.5)
        self.lstm = nn.LSTM(width, hidden, bidirectional=True)
        self.output = nn.Linear(2 * hidden, VOCAB if head == "byte" else 32)

    def forward(self, ids):
        address = self.low(ids % RADIX) + self.high(ids // RADIX)
        states, _ = self.lstm(self.position[:, None, :] + address[None, :, :])
        return self.output(states)

    def loss(self, scores, target):
        scores = scores.flatten(0, 1)
        target = target.flatten()
        if self.head == "byte":
            return F.cross_entropy(scores, target, ignore_index=PAD_ID)
        high = target >> 4
        low = (target & 15).masked_fill(target == PAD_ID, 16)
        digits = torch.stack((high, low), dim=-1).flatten()
        return 2 * F.cross_entropy(scores.reshape(-1, 16), digits, ignore_index=16)

    def byte_values(self, scores):
        if self.head == "byte":
            return scores.argmax(-1)
        high, low = scores.unflatten(-1, (2, 16)).argmax(-1).unbind(-1)
        return (high << 4) | low

    def predict(self, ids):
        return self.byte_values(self(ids)).T.contiguous().to(torch.uint8)


def configure(device, threads, deterministic):
    torch.set_num_threads(threads)
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.backends.cudnn.is_available():
            raise RuntimeError("CUDA with cuDNN is required for GPU execution")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.allow_tf32 = not deterministic
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
    torch.use_deterministic_algorithms(deterministic)


def runtime_signature(device, threads):
    signature = dict(torch=str(torch.__version__), device=device.type, threads=threads)
    if device.type == "cuda":
        signature.update(gpu=torch.cuda.get_device_name(device),
                         cudnn=torch.backends.cudnn.version(), cuda=torch.version.cuda,
                         cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    else:
        signature.update(cpu_capability=torch.backends.cpu.get_cpu_capability(),
                         mkldnn=torch.backends.mkldnn.enabled)
    return signature


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_mib(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return None
