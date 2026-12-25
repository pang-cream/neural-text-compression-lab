"""Predict a gap using the two adjacent anchor states and optional low-bit hints."""
from math import log

import torch
from torch import nn
from torch.nn import functional as F


def expert_ranges(blocks, experts):
    if not 1 <= experts <= blocks:
        raise ValueError("Each expert needs at least one complete training block")
    return [(i * blocks // experts, (i + 1) * blocks // experts) for i in range(experts)]


class GatedTemporalBlock(nn.Module):
    """Shift within each block, then apply a pointwise gated projection."""

    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.dilation = dilation
        self.gate = nn.Linear(width * 3, width * 2)

    def forward(self, x):
        d = self.dilation
        normalized = self.norm(x)
        padded = F.pad(normalized, (0, 0, d, d))
        context = torch.cat((padded[:, :-2*d], normalized, padded[:, 2*d:]), dim=-1)
        return x + F.glu(self.gate(context), dim=-1)


class NeighborhoodEmbedding(nn.Module):
    """Four shared banks indexed by visible 3-, 4- and 6-character neighborhoods."""

    def __init__(self, symbols, rows, width):
        super().__init__()
        if rows < 2 or rows & (rows - 1) or width < 1:
            raise ValueError("Use a power of two for the hash bank size and a positive width")
        self.symbols, self.rows = symbols, rows
        self.entries = nn.Embedding(4 * rows, width)
        nn.init.normal_(self.entries.weight, std=0.15)
        self.register_buffer("offsets", torch.arange(4) * rows, persistent=False)

    def indices(self, anchors):
        # No absolute positions, block IDs, corpus labels or per-target codes.
        padded = F.pad(anchors.to(torch.long), (2, 3), value=self.symbols)
        a, b, c, d, e, f = (padded[:, i:i+anchors.shape[1]] for i in range(6))
        pair = c * 1000003 + d
        left = b * 2654435761 ^ pair
        right = e * 2246822519 ^ pair
        four = left ^ (e * 3266489917)
        six = four ^ (a * 668265263) ^ (f * 374761393)
        keys = torch.stack((left, right, four, six), dim=-1)
        keys = ((keys ^ (keys >> 16)) * 0x7feb352d) & 0xffffffff
        return ((keys ^ (keys >> 15)) & (self.rows - 1)) + self.offsets

    def forward(self, anchors):
        return self.entries(self.indices(anchors)).flatten(-2).transpose(0, 1)


class BridgeGRU(nn.Module):
    """Run the recurrent network on visible characters only, one state per gap."""

    def __init__(self, symbols, block, stride, hidden, width, layers, hint_bits=0,
                 direct=2048, direction="bidirectional", architecture="bridge", embedding_rows=0,
                 single_code=False, cell="gru", hash_rows=0, hash_width=48, block_signal=0.0,
                 position_signal=0.0, duplicate_signal=False, address_width=0):
        super().__init__()
        if stride != 2 or block % 2 or direction != "bidirectional":
            raise ValueError("The bridge model needs alternating anchors in an even block")
        if hint_bits and (1 << hint_bits) >= symbols:
            raise ValueError("The hint must leave at least two possible character IDs")
        self.all_codes = architecture == "residue"
        self.single_code = single_code
        if single_code and not self.all_codes:
            raise ValueError("One step per code requires a residue model")
        if self.all_codes and not hint_bits:
            raise ValueError("The residue model requires a positive hint width")
        anchors = torch.empty(0, dtype=torch.long) if self.all_codes else torch.arange(0, block, 2)
        targets = torch.arange(block) if self.all_codes else torch.arange(1, block, 2)
        self.register_buffer("anchor_pos", anchors, persistent=False)
        self.register_buffer("hole_pos", targets, persistent=False)
        self.symbols = symbols
        self.hint_bits = hint_bits
        self.buckets = 1 << hint_bits
        self.block_signal = block_signal
        self.position_signal = position_signal
        self.duplicate_signal = duplicate_signal
        self.address_width = address_width
        if address_width:
            if (address_width % 32 or not 32 <= address_width <= 512
                    or hint_bits or block_signal or duplicate_signal or self.all_codes):
                raise ValueError("Use an unhinted model and an address width divisible by 32")
            self.projection = nn.Linear(address_width, hidden, bias=False)
            nn.init.zeros_(self.projection.weight)
            if not position_signal:
                self.register_buffer("signal_bits", torch.arange(32), persistent=False)
            seeds = torch.arange(address_width // 32) * 0x9e3779b1 & 0xffffffff
            self.register_buffer("seeds", seeds, persistent=False)
        if duplicate_signal and not position_signal:
            raise ValueError("Duplicate filtering requires a position signal")
        if block_signal or position_signal:
            if self.all_codes or self.hint_bits or width < 32:
                raise ValueError("Use at least 32 features and an anchor-only model for block signals")
            if block_signal and position_signal:
                raise ValueError("Choose one address representation")
            self.register_buffer("signal_bits", torch.arange(32), persistent=False)
            self.width = width
        if hash_rows and (self.all_codes or hint_bits):
            raise ValueError("The shared neighborhood banks expect only complete anchors")
        self.neighborhoods = NeighborhoodEmbedding(symbols, hash_rows, hash_width) if hash_rows else None
        self.embedding_rows = min(symbols, embedding_rows or symbols)
        if not self.all_codes:
            self.embedding = nn.Embedding(self.embedding_rows + 1, width, padding_idx=self.embedding_rows)
        self.hint_embedding = nn.Embedding(self.buckets, width) if hint_bits else None
        if cell == "conv":
            if not single_code:
                raise ValueError("Gated temporal convolution requires one code per position")
            self.temporal = nn.Sequential(
                nn.Linear(width, hidden) if width != hidden else nn.Identity(),
                *(GatedTemporalBlock(hidden, 1 << (layer % 4)) for layer in range(layers)),
                nn.LayerNorm(hidden), nn.Linear(hidden, (symbols + self.buckets - 1) // self.buckets))
            return
        extra = 4 * hash_width if hash_rows else 0
        gru_width = width * (2 if hint_bits and not single_code else 1) + extra
        if cell == "gru":
            self.gru = nn.GRU(gru_width, hidden, layers, bidirectional=True)
        elif cell == "lstm":
            self.lstm = nn.LSTM(gru_width, hidden, layers, bidirectional=True)
        else:
            raise ValueError("Unknown recurrent cell")
        skip_width = gru_width if self.all_codes else gru_width + width
        context_size = hidden * 2 + skip_width
        self.mix = nn.Sequential(nn.Linear(context_size, hidden * 2), nn.LayerNorm(hidden * 2),
                                 nn.SiLU(), nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden))
        self.base = 128
        self.rare_groups = max(0, (symbols - direct) // self.base)
        self.direct = symbols - self.rare_groups * self.base
        self.primary = self.direct + self.rare_groups
        if hint_bits:
            classes = (symbols + self.buckets - 1) // self.buckets
        else:
            classes = self.primary + (self.base if self.rare_groups else 0)
        self.output = nn.Linear(hidden, classes * (2 if self.all_codes and not single_code else 1))

    @property
    def recurrent(self):
        return self.gru if hasattr(self, "gru") else getattr(self, "lstm", None)

    def address_code(self, block_ids, dtype):
        # The first 32 signs are a bijection of unsigned 32-bit block numbers.
        # Two odd multipliers disperse successive IDs without a learned address table.
        if block_ids is None:
            raise ValueError("Block signals require a global block number")
        ids = block_ids.long()
        keys = torch.stack((ids * 1664525 + 1013904223, ids * 1103515245 + 12345), dim=1)
        signs = ((keys[..., None] >> self.signal_bits) & 1).flatten(1)
        if self.width > 64:
            signs = signs.repeat(1, (self.width + 63) // 64)
        return (signs[:, :self.width].to(dtype) * 2 - 1) * self.block_signal

    def position_code(self, block_ids, dtype):
        """Disperse each global gap number into two sets of 32 fixed signs."""
        if block_ids is None:
            raise ValueError("Position signals require global block numbers")
        ids = (block_ids.long()[None, :] * self.hole_pos.numel()
               + (self.hole_pos[:, None] >> 1))
        # Integer permutations modulo 2**32. No corpus-dependent address vectors.
        keys = torch.stack((ids, ids ^ 0x5a171bd9), dim=-1)
        keys = ((keys ^ (keys >> 16)) * 0x7feb352d) & 0xffffffff
        keys = ((keys ^ (keys >> 15)) * 0x45d9f3b) & 0xffffffff
        keys = keys ^ (keys >> 16)
        signs = ((keys[..., None] >> self.signal_bits) & 1).flatten(2)
        if self.width > 64:
            signs = signs.repeat(1, 1, (self.width + 63) // 64)
        result = (signs[..., :self.width].to(dtype) * 2 - 1) * self.position_signal
        if self.duplicate_signal:
            result = result * (block_ids >= 0)[None, :, None]
        return result

    def fixed_signs(self, block_ids, dtype):
        """Corpus-independent random features of the absolute gap position."""
        slot = self.hole_pos[:, None] >> 1
        ids = block_ids.long()[None, :] * self.hole_pos.numel() + slot
        keys = ids[..., None] ^ self.seeds
        keys = ((keys ^ (keys >> 16)) * 0x7feb352d) & 0xffffffff
        keys = ((keys ^ (keys >> 15)) * 0x45d9f3b) & 0xffffffff
        keys = keys ^ (keys >> 16)
        return ((keys[..., None] >> self.signal_bits) & 1).flatten(2).to(dtype) * 2 - 1

    def forward(self, anchors, block_ids=None, hints=None):
        if self.all_codes:
            if hints is None or anchors.numel():
                raise ValueError("The residue model accepts only low-bit codes, without anchors")
            if hasattr(self, "temporal"):
                return self.temporal(self.hint_embedding(hints.T.contiguous())).transpose(0, 1)
            if self.single_code:
                codes = self.hint_embedding(hints)
                states, _ = self.recurrent(codes)
                return self.output(self.mix(torch.cat((states, codes), dim=-1)))
            length, batch = hints.shape
            pairs = self.hint_embedding(hints.T).reshape(batch, length // 2, -1).transpose(0, 1)
            states, _ = self.recurrent(pairs)
            features = self.mix(torch.cat((states, pairs), dim=-1))
            logits = self.output(features).reshape(length // 2, batch, 2, -1)
            return logits.transpose(1, 2).flatten(0, 1)
        features = self.anchor_features(anchors, block_ids, hints)
        if self.address_width:
            if block_ids is None:
                raise ValueError("Address projection expects block IDs with visibility filtering")
            selected = torch.nonzero(block_ids >= 0).flatten()
            if selected.numel():
                code = self.fixed_signs(block_ids[selected], features.dtype)
                features[:, selected] += self.projection(code)
        return self.output(features)

    def anchor_features(self, anchors, block_ids=None, hints=None):
        """Expose the frozen representation for fitting the final classifier."""
        nearby = self.neighborhoods(anchors) if self.neighborhoods is not None else None
        if self.embedding_rows < self.symbols:
            anchors = torch.where(anchors == self.symbols, self.embedding_rows,
                                  anchors % self.embedding_rows)
        left = self.embedding(anchors.T)
        if self.block_signal:
            left = left + self.address_code(block_ids, left.dtype)[None, :, :]
        if self.position_signal:
            positions = block_ids
            if self.address_width:
                # The sign carries the selection flag. Recover the original
                # absolute address for the input signal on every block.
                positions = torch.where(block_ids >= 0, block_ids, ~block_ids)
            left = left + self.position_code(positions, left.dtype)
        right = F.pad(left[1:], (0, 0, 0, 0, 0, 1))
        pair = [left, right]
        inputs = left
        if nearby is not None:
            pair.append(nearby)
            inputs = torch.cat((left, nearby), dim=-1)
        if self.hint_bits:
            if hints is None:
                raise ValueError("This checkpoint needs its low-bit stream")
            embed = self.hint_embedding(hints)
            pair.append(embed)
            inputs = torch.cat((left, embed), dim=-1)
        states, _ = self.recurrent(inputs)
        forward, backward = states.chunk(2, dim=-1)
        # For an unhinted gap, the reverse state begins on the right neighbor.
        if not self.hint_bits and nearby is None:
            backward = F.pad(backward[1:], (0, 0, 0, 0, 0, 1))
        return self.mix(torch.cat((forward, backward, *pair), dim=-1))

    def loss(self, scores, targets):
        values = scores.flatten(0, 1)
        target = targets.flatten()
        valid = target != self.symbols
        if self.hint_bits:
            classes = (target >> self.hint_bits).masked_fill(~valid, -100)
            return F.cross_entropy(values, classes)
        rare = target - self.direct
        group = torch.where(rare >= 0, self.direct + rare // self.base, target)
        total = F.cross_entropy(values[:, :self.primary], group.masked_fill(~valid, -100),
                                reduction="sum")
        if self.rare_groups:
            fine = (rare % self.base).masked_fill((rare < 0) | ~valid, -100)
            total = total + F.cross_entropy(values[:, self.primary:], fine, reduction="sum")
        return total / valid.sum().clamp_min(1)

    def top_ids(self, scores, with_confidence=False, hints=None):
        if self.hint_bits:
            if hints is None:
                raise ValueError("Missing hint stream")
            classes = scores.shape[-1]
            last_valid = hints + (classes - 1) * self.buckets < self.symbols
            logits = scores.clone()
            logits[..., -1].masked_fill_(~last_valid, -torch.inf)
            best, group = logits.max(dim=-1)
            chosen = group * self.buckets + hints
            prob = best.float() - logits.float().logsumexp(-1) if with_confidence else None
            return chosen, prob
        primary = scores[..., :self.primary]
        best, chosen = primary[..., :self.direct].max(dim=-1)
        if self.rare_groups:
            fine = scores[..., self.primary:].float()
            groups = primary[..., self.direct:].float()
            group_score, group = groups.max(dim=-1)
            low_score, low = fine.max(dim=-1)
            rare_id = group * self.base + low
            rare_score = group_score + low_score - fine.logsumexp(-1)
            chosen = torch.where(rare_score > best, self.direct + rare_id, chosen)
            best = torch.maximum(best.float(), rare_score)
        prob = best.float() - primary.float().logsumexp(-1) if with_confidence else None
        return chosen, prob

    def predict_scores(self, scores, confidence=0.0, hints=None):
        chosen, log_prob = self.top_ids(scores, bool(confidence), hints)
        if log_prob is not None:
            chosen = chosen.masked_fill(log_prob < log(confidence), self.symbols)
        return chosen
