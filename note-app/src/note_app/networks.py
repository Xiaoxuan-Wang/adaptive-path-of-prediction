"""Frozen Transformer architecture with the original checkpoint parameter names."""

import math

import torch
from torch import nn

from .encoding import (
    BAR_LENGTH,
    DENOMINATOR,
    DURATION,
    GEOMETRY_QUARTERS,
    MAX_DURATION,
    NPITCH,
    NUMERATOR,
    PHASE,
    PITCH,
    TIME,
    TPQ,
)

ACTOR_DIMS = (256, 4, 8)
DENOISER_DIMS = (256, 6, 8)


def geometry(rows):
    ticks = rows[:, :, None, TIME] - rows[:, None, :, TIME]
    delta = ticks.float() / TPQ
    features = [
        delta / GEOMETRY_QUARTERS,
        delta.sign() * torch.log1p(delta.abs()) / math.log1p(GEOMETRY_QUARTERS),
    ]
    for period in (1.0, 2.0, 4.0, 8.0):
        features.extend((torch.sin(2 * math.pi * delta / period), torch.cos(2 * math.pi * delta / period)))
    magnitude = ticks.abs()
    far = (TPQ + 1 + torch.floor(torch.log2((magnitude.float() / TPQ).clamp_min(1)) * 8)).long()
    bucket = torch.where(magnitude <= TPQ, magnitude, far.clamp_max(TPQ + 49))
    bucket = torch.where(ticks < 0, TPQ + 49 + bucket, bucket)
    return torch.stack(features, dim=-1), bucket


class EventEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pitch = nn.Embedding(NPITCH + 1, width)
        self.duration = nn.Embedding(MAX_DURATION + 1, width // 4, padding_idx=0)
        self.phase = nn.Linear(16, width)
        self.numerator = nn.Embedding(33, width // 2)
        self.denominator = nn.Embedding(33, width // 2)
        self.project = nn.Linear(3 * width + width // 4, width)
        self.register_buffer("harmonics", torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]))

    def forward(self, rows):
        phase = rows[:, :, PHASE].clamp_min(0).float() / rows[:, :, BAR_LENGTH].clamp_min(1)
        angle = 2 * math.pi * phase[:, :, None] * self.harmonics
        phase_features = torch.cat((torch.sin(angle), torch.cos(angle)), dim=-1)
        phase_features = phase_features * (rows[:, :, PHASE] >= 0).unsqueeze(-1)
        content = torch.cat(
            (
                self.pitch(rows[:, :, PITCH]),
                self.duration(rows[:, :, DURATION]),
                self.phase(phase_features),
                self.numerator(rows[:, :, NUMERATOR]),
                self.denominator(rows[:, :, DENOMINATOR]),
            ),
            dim=-1,
        )
        return self.project(content)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.distance_bias = nn.Embedding(2 * (TPQ + 49) + 1, heads)
        self.continuous_bias = nn.Linear(10, heads, bias=False)
        self.relative_value = nn.Parameter(torch.randn(heads, 10, self.width) * 0.02)
        nn.init.normal_(self.distance_bias.weight, std=0.02)

    def forward(self, content, mask, relation):
        batch, length, width = content.shape
        q, k, v = self.qkv(content).reshape(batch, length, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind(0)
        features, buckets = relation
        bias = self.distance_bias(buckets) + self.continuous_bias(features)
        logits = q @ k.transpose(-2, -1) / math.sqrt(self.width) + bias.permute(0, 3, 1, 2)
        weights = logits.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(dim=-1)
        coefficients = (weights.unsqueeze(-2) @ features.unsqueeze(1)).squeeze(-2)
        output = weights @ v + coefficients @ self.relative_value.unsqueeze(0)
        return self.output(output.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention = Attention(width, heads)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, content, mask, relation):
        content = self.norm1(content + self.attention(content, mask, relation))
        return self.norm2(content + self.ff(content))


class Encoder(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.embedding = EventEmbedding(width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))

    def forward(self, rows, mask):
        content = self.embedding(rows)
        relation = geometry(rows)
        for block in self.blocks:
            content = block(content, mask, relation)
        return content


class Actor(nn.Module):
    def __init__(self, width=256, layers=4, heads=8):
        super().__init__()
        self.encoder = Encoder(width, layers, heads)
        self.head = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
        self.note_state = nn.Embedding.from_pretrained(torch.zeros(2, width), freeze=False)

    def prepare(self, rows, valid):
        features = rows.masked_fill(~valid[..., None], 0)
        return self.encoder.embedding(features), geometry(features)

    def from_prepared(self, prepared, valid, retained):
        retained = retained & valid
        content, relation = prepared
        content = content + self.note_state(retained.long())
        for block in self.encoder.blocks:
            content = block(content, valid, relation)
        return self.head(content).squeeze(-1).masked_fill(~retained, -torch.inf).softmax(-1)

    def forward(self, rows, valid, retained):
        return self.from_prepared(self.prepare(rows, valid), valid, retained)


class CenteredCoarse(nn.Linear):
    """Score signed onsets while preserving the original centered 129-logit kernel."""

    def forward(self, features):
        slices = (slice(0, 64), slice(64, 193), slice(193, 257))
        return torch.cat([nn.functional.linear(features, self.weight[s], self.bias[s]) for s in slices], -1)


class Reconstruction(nn.Module):
    def __init__(self, width=256, layers=6, heads=8, *, target_quarters=64):
        super().__init__()
        self.encoder = Encoder(width, layers, heads)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(width, width), nn.GELU(), output(width, count))
                for name, count, output in (
                    ("coarse", 2 * target_quarters + 1, CenteredCoarse if target_quarters == 128 else nn.Linear),
                    ("fine", TPQ, nn.Linear),
                    ("pitch", NPITCH, nn.Linear),
                    ("duration", MAX_DURATION, nn.Linear),
                )
            }
        )
        self.coarse = nn.Embedding(2 * target_quarters + 1, width)
        self.fine = nn.Embedding(TPQ, width)
        self.pitch = nn.Embedding(NPITCH, width)
        self.onset_context = nn.Linear(width, width, bias=False)
        self.pitch_context = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.onset_context.weight)
        nn.init.zeros_(self.pitch_context.weight)

    def forward(self, rows, valid, target):
        representation = self.encoder(rows, valid)[:, 0]
        onset = self.onset_context(self.coarse(target[:, 0]) + self.fine(target[:, 1]))
        pitch = self.pitch_context(self.pitch(target[:, 2]))
        return (
            self.heads["coarse"](representation),
            self.heads["fine"](representation),
            self.heads["pitch"](representation + onset),
            self.heads["duration"](representation + onset + pitch),
        )


class ReconstructionLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rows, valid, target):
        logits = self.model(rows, valid, target)
        losses = [
            -scores.log_softmax(dim=-1).gather(1, target[:, head : head + 1]).squeeze(1)
            for head, scores in enumerate(logits)
        ]
        return sum(losses)
