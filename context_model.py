"""Predict hidden Unicode token positions from visible anchors in a block."""
from math import isqrt, log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from corpus import tokenize
from tokenizer import frequency_tokens


def make_model(spec):
    if spec.get("architecture") in ("bridge", "residue"):
        from bridge_model import BridgeGRU

        settings = spec.copy()
        experts = settings.pop("experts", 1)
        if experts == 1:
            return BridgeGRU(**settings)
        return nn.ModuleList(BridgeGRU(**settings) for _ in range(experts))
    return ContextLSTM(**spec)


def corpus_tokens(source):
    meta, raw = tokenize(source)
    alphabet, tokens = frequency_tokens(raw)
    return meta, raw, alphabet, tokens


def indices(block, stride):
    positions = np.arange(block)
    visible = positions % stride == 0
    return positions[visible], positions[~visible]


def block_count(size, block):
    return (size + block - 1) // block


def column_count(size, block, columns):
    full, tail = divmod(size, block)
    return full * columns.size + int(np.count_nonzero(columns < tail))


def token_dtype(symbols):
    return np.dtype("<u2" if symbols <= 2**16 else "<u4")


class BlockMLP(nn.Module):
    def __init__(self, anchors, holes, width, hidden, layers):
        super().__init__()
        self.width = width
        self.holes = holes
        self.input = nn.Linear(anchors * width, hidden)
        self.residual = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers - 1))
        self.readout = nn.Linear(hidden, holes * width)

    def forward(self, anchors, holes):
        latent = F.gelu(self.input(anchors.transpose(0, 1).flatten(1)), approximate="tanh")
        for layer in self.residual:
            latent = latent + F.gelu(layer(latent), approximate="tanh")
        mixed = self.readout(latent).reshape(-1, self.holes, self.width).transpose(0, 1)
        return holes + mixed


class DilatedConv(nn.Module):
    def __init__(self, width, hidden, layers):
        super().__init__()
        self.input = nn.Conv1d(width, hidden, kernel_size=1)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.layers = nn.ModuleList(
            nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2**i, padding=2**i)
            for i in range(layers)
        )

    def forward(self, inputs):
        states = self.input(inputs.permute(1, 2, 0))
        for norm, layer in zip(self.norms, self.layers, strict=True):
            normalized = norm(states.transpose(1, 2)).transpose(1, 2)
            states = states + F.gelu(layer(normalized), approximate="tanh")
        return states.permute(2, 0, 1)


class BlockTransformer(nn.Module):
    def __init__(self, width, hidden, layers, heads, ff_width):
        super().__init__()
        self.input = nn.Linear(width, hidden)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=ff_width, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers)
        )

    def forward(self, inputs):
        states = self.input(inputs.transpose(0, 1))
        for layer in self.layers:
            states = layer(states)
        return states.transpose(0, 1)


class ContextLSTM(nn.Module):
    def __init__(self, symbols, block, stride, hidden, width, layers=1, direction="bidirectional",
                 address_blocks=0, memory_groups=0, memory_width=8, slot_memory=False,
                 architecture="lstm", heads=4, ff_width=224, conditional_candidates=0):
        super().__init__()
        self.symbols = symbols
        self.base = isqrt(symbols - 1) + 1
        self.complete, self.tail = divmod(symbols, self.base)
        rows = self.complete + bool(self.tail)
        self.rows = rows
        anchors, holes = indices(block, stride)
        self.register_buffer("anchor_pos", torch.from_numpy(anchors), persistent=False)
        self.register_buffer("hole_pos", torch.from_numpy(holes), persistent=False)
        self.embedding = nn.Embedding(symbols + 1, width, padding_idx=symbols)
        self.position = nn.Parameter(torch.empty(block, width))
        nn.init.normal_(self.position, std=0.5)
        self.architecture = architecture
        self.lstm = None
        if architecture == "lstm":
            bidirectional = direction == "bidirectional"
            self.lstm = nn.LSTM(width, hidden, num_layers=layers, bidirectional=bidirectional)
            features = hidden * (2 if bidirectional else 1)
        elif architecture == "mlp":
            self.backbone = BlockMLP(anchors.size, holes.size, width, hidden, layers)
            features = width
        elif architecture == "conv":
            self.backbone = DilatedConv(width, hidden, layers)
            features = hidden
        elif architecture == "transformer":
            self.backbone = BlockTransformer(width, hidden, layers, heads, ff_width)
            features = hidden
        else:
            raise ValueError(f"Unknown contextual model architecture: {architecture}")
        self.output = nn.Linear(features, rows + self.base)
        self.low_bias = None
        if conditional_candidates:
            self.conditional_candidates = min(conditional_candidates, rows)
            self.low_bias = nn.Parameter(torch.zeros(rows, self.base))
            self.register_buffer("low_ids", torch.arange(self.base), persistent=False)
        self.block_memory = None
        self.slot_memory = None
        if memory_groups:
            self.block_memory = nn.Embedding(address_blocks, memory_groups * memory_width)
            nn.init.normal_(self.block_memory.weight, std=0.05)
            self.memory_groups = memory_groups
            self.memory_width = memory_width
            self.register_buffer("memory_pos", torch.arange(block) * memory_groups // block,
                                 persistent=False)
            self.memory_input = nn.Linear(memory_width, width, bias=False)
            self.memory_position = nn.Parameter(torch.zeros(block, memory_width))
            self.memory_output = nn.Sequential(nn.Linear(memory_width, hidden), nn.Tanh(),
                                               nn.Linear(hidden, rows + self.base))
        if slot_memory:
            self.slot_memory = nn.Embedding(address_blocks, holes.size * 2)
            self.register_buffer("hi_centres", torch.arange(rows, dtype=torch.float32), persistent=False)
            self.register_buffer("lo_centres", torch.arange(self.base, dtype=torch.float32),
                                 persistent=False)

    def forward(self, anchors, block_ids=None):
        position = self.position[:, None, :]
        visible = self.embedding(anchors.T) + position.index_select(0, self.anchor_pos)
        inputs = position.expand(-1, anchors.shape[0], -1).index_copy(0, self.anchor_pos, visible)
        if self.block_memory is not None:
            if block_ids is None:
                raise ValueError("Block IDs are required for the learned block embeddings")
            groups = self.block_memory(block_ids).view(-1, self.memory_groups, self.memory_width)
            memory = groups.index_select(1, self.memory_pos).transpose(0, 1)
            inputs = inputs + self.memory_input(memory)
        if self.lstm is not None:
            states, _ = self.lstm(inputs)
            features = states.index_select(0, self.hole_pos)
        elif self.architecture == "mlp":
            features = self.backbone(inputs.index_select(0, self.anchor_pos),
                                     inputs.index_select(0, self.hole_pos))
        else:
            features = self.backbone(inputs).index_select(0, self.hole_pos)
        scores = self.output(features)
        if self.block_memory is not None:
            memory = memory.index_select(0, self.hole_pos)
            offsets = self.memory_position.index_select(0, self.hole_pos)
            scores = scores + self.memory_output(memory + offsets[:, None, :])
        if self.slot_memory is not None:
            if block_ids is None:
                raise ValueError("Block IDs are required for the per-position memory")
            coordinates = self.slot_memory(block_ids).view(-1, self.hole_pos.numel(), 2)
            high, low = (coordinates.float().transpose(0, 1) * max(1, self.base - 1)).unbind(-1)
            hi_prior = -32 * (high[..., None] - self.hi_centres.float()).square()
            lo_prior = -32 * (low[..., None] - self.lo_centres.float()).square()
            scores = scores.float() + torch.cat((hi_prior, lo_prior), dim=-1)
        return scores

    def loss(self, scores, targets):
        hi, lo = scores.flatten(0, 1).split((self.rows, self.base), dim=-1)
        target = targets.flatten()
        valid = target != self.symbols
        high = (target // self.base).masked_fill(~valid, -100)
        low = (target % self.base).masked_fill(~valid, -100)
        if self.low_bias is not None:
            lo = self.conditional_low(lo, high.clamp_min(0))
        return (F.cross_entropy(hi, high, reduction="sum") +
                F.cross_entropy(lo, low, reduction="sum")) / valid.sum().clamp_min(1)

    def conditional_low(self, lo, high):
        scores = lo + self.low_bias[high]
        if self.tail:
            invalid = (high[..., None] == self.complete) & (self.low_ids >= self.tail)
            scores = scores.masked_fill(invalid, -torch.inf)
        return scores

    def top_ids(self, scores, with_confidence=False):
        hi, lo = scores.float().split((self.rows, self.base), dim=-1)
        if self.low_bias is not None:
            best_hi, high = hi.topk(self.conditional_candidates, dim=-1)
            conditional = self.conditional_low(lo.unsqueeze(-2), high)
            best_lo, low = conditional.max(dim=-1)
            best, choice = (best_hi + best_lo - conditional.logsumexp(dim=-1)).max(dim=-1)
            chosen = (high * self.base + low).gather(-1, choice[..., None]).squeeze(-1)
            confidence = best - hi.logsumexp(dim=-1) if with_confidence else None
            return chosen, confidence
        best_lo, low = lo.max(dim=-1)
        best_hi, high = hi[..., :self.complete].max(dim=-1)
        best = best_hi + best_lo
        chosen = high * self.base + low
        if self.tail:
            best_tail, last_low = lo[..., :self.tail].max(dim=-1)
            tail_score = hi[..., -1] + best_tail
            use_tail = tail_score > best
            chosen = torch.where(use_tail, self.complete * self.base + last_low, chosen)
            best = torch.maximum(best, tail_score)
        log_prob = best - hi.logsumexp(dim=-1) - lo.logsumexp(dim=-1) if with_confidence else None
        return chosen, log_prob

    def predict_scores(self, scores, confidence=0.0):
        chosen, log_prob = self.top_ids(scores, bool(confidence))
        if log_prob is not None:
            chosen = chosen.masked_fill(log_prob < log(confidence), self.symbols)
        return chosen
