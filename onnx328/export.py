"""Export the public 328 checkpoint to two dynamic-shape ONNX graphs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import onnx
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wolf.model import load_pair
from wolf.economy import features
from wolf.placement import LayoutBatch, LayoutObservation

SHA = "bb072fa21233a36a46e9faba8f8b66b2ae143bc9278716fc8991766bdabf5026"
OPSET = 18


class Attention(nn.Module):
    """Explicit dynamic head shapes avoid tracing a fixed-length fused MHA kernel."""
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, query, key, value, key_padding_mask, need_weights=False):
        a = self.attn
        def heads(x, weight, bias):
            return F.linear(x, weight, bias).reshape(
                x.size(0), x.size(1), a.num_heads, a.head_dim).transpose(1, 2)
        q, k, v = (heads(x, w, b) for x, w, b in zip(
            (query, key, value), a.in_proj_weight.chunk(3), a.in_proj_bias.chunk(3)))
        scores = (q @ k.transpose(-1, -2)) * (a.head_dim ** -0.5)
        weights = scores.masked_fill(key_padding_mask[:, None, None, :], -torch.inf).softmax(-1)
        out = (weights @ v).transpose(1, 2).reshape(query.size(0), query.size(1), a.embed_dim)
        return a.out_proj(out), None


class Encoder(nn.Module):
    def __init__(self, enc):
        super().__init__()
        assert enc.norm is None and all(layer.norm_first for layer in enc.layers)
        self.layers = enc.layers
        for layer in self.layers:
            layer.self_attn = Attention(layer.self_attn)

    def forward(self, x, src_key_padding_mask):
        for layer in self.layers:
            y = layer.norm1(x)
            x = x + layer.self_attn(y, y, y, src_key_padding_mask)[0]
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return x


class EconomyGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        model.register_buffer("observed", model.operator().detach())
        model.enc = Encoder(model.enc)
        model.xattn = Attention(model.xattn)

    def forward(self, *args):
        return self.m.forward_tensors(*args, outcomes=True)


# The beam dimension batches partial placements for the same unpadded observation.
SLOTS = ("sid", "sf", "kind", "pcls", "token_ids", "owner_by_slot", "cur_t", "cur_d")
PIECES = ("fsl", "geo", "owners", "relations", "owner_offsets", "xmask")
STATIC = ("tiles", "tcls", "gl", "ecnt", "stage", "bossid", "route")
NAMES = SLOTS + PIECES + STATIC


class PlacementGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        model.freeze_catalog()
        model.enc = Encoder(model.enc)

    def forward(self, *args):
        d = dict(zip(NAMES, args))
        bt = {k: d[k] for k in ("sid", "sf", "kind", "pcls", "fsl", *STATIC)}
        bt.update(smask=d["sid"] >= 0, fval=d["fsl"] >= 0,
                  fpcls=d["pcls"].gather(1, d["fsl"]))
        batch = SimpleNamespace(bt=bt, M=d["tiles"].shape[1], fixed_order=True,
                                **{k: d[k] for k in ("token_ids", "owner_by_slot", "owners",
                                                     "relations", "owner_offsets", "geo", "xmask")})
        _, logp, selected, legal, value, wins = self.m.distributions(
            batch, d["cur_t"], d["cur_d"], outcomes=True)
        return logp, selected, legal, value, wins


def export(folder, name, graph, inputs, outputs, axes):
    path = folder / (name + ".onnx")
    torch.onnx.export(graph.eval(), tuple(inputs.values()), str(path),
                      input_names=list(inputs), output_names=outputs,
                      opset_version=OPSET, dynamic_axes=axes, dynamo=False)
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    assert [x.name for x in model.graph.input] == list(inputs)
    print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


@torch.no_grad()
def main(folder):
    torch.set_num_threads(1)
    if hashlib.sha256((ROOT / "wolf6.4-328.pt").read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the public wolf6.4-328.pt")
    folder.mkdir(parents=True, exist_ok=True)
    econ, place = load_pair(328)
    example = json.loads((ROOT / "example.json").read_text(encoding="utf8"))
    keys = ("ids", "floats", "pointers", "actions", "dynamic")
    data = {k: x.unsqueeze(0) for k, x in zip(keys, features(example["economy"]))}
    outputs = ["logits", "value", "win_logits"]
    axes = {k: {0: "batch"} for k in (*keys, *outputs)}
    for k in (*keys, "logits"):
        axes[k][1] = "rows" if k in keys[:2] else "candidates"
    export(folder, "economy", EconomyGraph(econ), data, outputs, axes)

    obs = LayoutObservation(example["layout"])
    batch = LayoutBatch([obs, obs], "cpu")
    data = dict(batch.bt, **vars(batch))
    data["cur_t"], data["cur_d"] = batch.positions([(obs.ct, obs.cd)] * 2)
    outputs = ["log_probs", "selected", "legal", "value", "win_logits"]
    axes = {k: {0: "beam"} for k in (*NAMES, *outputs)}
    for k in SLOTS:
        axes[k][1] = "slots"
    for k in (*PIECES, *outputs[:3]):
        axes[k][1] = "pieces"
    for k in ("tiles", "tcls"):
        axes[k][1] = "cells"
    for k in ("geo", "xmask"):
        axes[k][2] = "cells"
    for k in ("log_probs", "legal"):
        axes[k][2] = "cell_directions"
    export(folder, "placement", PlacementGraph(place), {k: data[k] for k in NAMES}, outputs, axes)
    (folder / "example.json").write_bytes((ROOT / "example.json").read_bytes())
    reference = json.loads((ROOT / "reference.json").read_text(encoding="utf8"))
    (folder / "reference.json").write_bytes((json.dumps({"328": reference["328"]}, indent=2) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
