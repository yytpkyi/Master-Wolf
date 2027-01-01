"""PyTorch port of Alpha Ark's published attention policy and Rust export."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .heads import WinHeads


def features(message):
    n = len(message["actions"])
    rows, extra = divmod(len(message["ids"]), 12)
    if (not n or not rows or extra or len(message["floats"]) != rows * 32
            or len(message["pointers"]) != n or len(message["dynamic"]) != n * 92
            or len(message["actions"][0]) != 10 or len(message["pointers"][0]) != 2):
        raise ValueError("运营张量长度或动作数不匹配")
    return (
        torch.tensor(message["ids"], dtype=torch.long).reshape(-1, 12),
        torch.tensor(message["floats"], dtype=torch.float32).reshape(-1, 32),
        torch.tensor(message["pointers"], dtype=torch.long),
        torch.tensor(message["actions"], dtype=torch.long),
        torch.tensor(message["dynamic"], dtype=torch.float32).reshape(len(message["actions"]), -1),
    )


def symlog(x):
    x = x.half().float()
    return x.sign() * x.abs().log1p()


class ArkPolicy(nn.Module):
    def __init__(self, spec, with_win_heads=False):
        super().__init__()
        d, h = spec["d"], spec["heads"]
        self.spec = spec
        self.register_buffer("offsets", torch.tensor(spec["off"]), persistent=False)
        self.emb = nn.Embedding(dict(spec["tensors"])["emb.weight"][0], d)
        self.temb = nn.Embedding(5, d)
        self.fproj = nn.Linear(5 * 32, d)
        layer = nn.TransformerEncoderLayer(d, h, spec["ffn"], dropout=0.0,
                                            activation="gelu", norm_first=True, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, spec["layers"], enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.vhead = nn.Sequential(nn.Linear(2 * d + 1, 256), nn.GELU(), nn.Linear(256, 1))
        self.ctemb = nn.Embedding(16, d)
        self.yemb = nn.Embedding(64, d)
        self.la, self.lb, self.li = [nn.Linear(d, d, bias=False) for _ in range(3)]
        self.ldyn = nn.Linear(spec["dyn"], d)
        self.qmlp = nn.Sequential(nn.Linear(4 * d, 256), nn.GELU(), nn.Linear(256, d))
        self.qln = nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, h, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.win_heads = WinHeads(2 * d + 1) if with_win_heads else None
        # Last parameter for v1 optimizer migration. Existing actions initially score identically.
        self.replacement = nn.Linear(d + 3 * 26 + 3, d, bias=False)
        nn.init.zeros_(self.replacement.weight)
        self.register_buffer("bond_bits", 1 << torch.arange(26), persistent=False)

    def critic(self, encoded):
        return self.vhead(encoded).squeeze(-1)

    def forward(self, examples, *, outcomes=False):
        device = self.offsets.device
        ids, floats, pointers, actions, dynamics = [
            pad_sequence(rows, batch_first=True, padding_value=pad).to(device)
            for rows, pad in zip(zip(*examples), (-1, 0, -1, -1, 0))]
        return self.forward_tensors(ids, floats, pointers, actions, dynamics, outcomes=outcomes)

    def forward_tensors(self, ids, floats, pointers, actions, dynamics, *, outcomes=False):
        """Shared tensor path, after variable-length examples have been collated."""
        types = ids[..., 0].clamp_min(0)
        token_mask = ids[..., 0] < 0
        offsets = self.offsets[types]
        ids_valid = (offsets >= 0) & (ids > 0)
        embeddings = self.emb((offsets + ids).masked_fill(~ids_valid, 0))
        numbers = (F.one_hot(types, 5).unsqueeze(-1) * symlog(floats).unsqueeze(-2)).flatten(-2)
        x = self.temb(types) + embeddings.masked_fill(~ids_valid[..., None], 0).sum(-2) + self.fproj(numbers)
        if hasattr(self, 'operator_features'):
            x = x + self.operator_features(ids)
        h = self.ln(self.enc(x, src_key_padding_mask=token_mask))
        units = ids[..., 0] == 1
        count = units.sum(-1, keepdim=True)
        mean = h.masked_fill(~units[..., None], 0).sum(1) / count.clamp_min(1)
        encoded = torch.cat((h[:, 0], mean, count / 10), -1)
        value = self.critic(encoded)

        t, y, a, b, item, old, granted, gained, lost, flags = actions.clamp_min(0).unbind(-1)

        def emb(index, offset):
            return self.emb(index + offset).masked_fill((index == 0)[..., None], 0)

        query = (self.ctemb(t) + self.yemb(y) + self.la(emb(a, self.spec["chess_off"]))
                 + self.lb(emb(b, self.spec["chess_off"])) + self.li(emb(item, self.spec["item_off"]))
                 + self.ldyn(symlog(dynamics)))
        masks = torch.stack((granted, gained, lost), -1)
        bonds = (masks.unsqueeze(-1) & self.bond_bits).ne(0).flatten(-2)
        flags = (flags.unsqueeze(-1) & self.bond_bits[:3]).ne(0)
        query = query + self.replacement(torch.cat((emb(old, self.spec["item_off"]), bonds, flags), -1))
        lookup = pointers.clamp_min(0).flatten(1)[..., None].expand(-1, -1, h.size(-1))
        links = h.gather(1, lookup).reshape(*pointers.shape, h.size(-1))
        links = links.masked_fill((pointers < 0)[..., None], 0).flatten(-2)
        query = self.qln(self.qmlp(torch.cat((query, links, h[:, :1].expand_as(query)), -1)))
        cross, _ = self.xattn(query, h, h, key_padding_mask=token_mask, need_weights=False)
        logits = self.out(query + cross).squeeze(-1)
        logits = logits.masked_fill(actions[..., 0] < 0, -torch.inf)
        if outcomes:
            return logits, value, self.win_heads(encoded)
        return logits, value
