"""Wolf6.4-328 inference on encoded Rust observations. Requires NumPy and ONNX Runtime only."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def economy_inputs(event):
    n = len(event["actions"])
    rows = len(event["ids"]) // 12
    if (not n or not rows or len(event["ids"]) % 12 or len(event["floats"]) != rows * 32
            or len(event["pointers"]) != n or len(event["dynamic"]) != n * 92
            or len(event["actions"][0]) != 10 or len(event["pointers"][0]) != 2):
        raise ValueError("Invalid token or action dimensions")
    return {key: np.asarray(event[key], dtype).reshape(1, length, size)
            for key, length, size, dtype in (
                ("ids", rows, 12, np.int64), ("floats", rows, 32, np.float32),
                ("pointers", n, 2, np.int64), ("actions", n, 10, np.int64),
                ("dynamic", n, 92, np.float32))}


class Board:
    def __init__(self, features):
        if not features.get("fixedOrder"):
            raise ValueError("Expected fixedOrder=true")
        f = {k: v for k, v in features.items() if v is not None}
        s, p, m = len(f["sid"]), len(f["fsl"]), len(f["tiles"])
        if not s or not p or not m:
            raise ValueError("Empty placement request")
        self.slots, self.pieces, self.cells = s, p, m
        d = {k: np.asarray(f[k], np.int64) for k in
             ("sid", "kind", "pcls", "fsl", "stage", "bossid", "tiles", "tcls")}
        d.update({k: np.asarray(f[k], np.float32) for k in ("gl", "ecnt", "route")})
        d["sf"] = np.asarray(f["sf"], np.float32).reshape(s, -1)
        d["geo"] = np.asarray(f["geo"], np.float32).reshape(p, m, 4, 7)
        d["xmask"] = (np.asarray(f["xm"], bool).reshape(p, m, 4) if f.get("xm") is not None
                      else np.ones((p, m, 4), bool))
        d["token_ids"] = np.asarray(f.get("tokenIds", [-1] * s), np.int64)
        d["owners"] = np.asarray(f.get("owners", [-1] * p), np.int64)
        d["relations"] = np.asarray(f.get("relations", [0] * p), np.int64)
        slots = self.fsl = d["fsl"]
        if (np.any((slots < 0) | (slots >= s)) or len(np.unique(slots)) != p
                or np.any((d["owners"] < -1) | (d["owners"] >= s))
                or np.any((d["token_ids"] < -1) | (d["token_ids"] >= 511))):
            raise ValueError("Invalid slot, owner or summon ID")
        d["owner_by_slot"] = np.full(s, -1, np.int64)
        d["owner_by_slot"][slots] = d["owners"]
        d["owner_offsets"] = np.zeros((p, 37, 41), bool)
        for i, offsets in enumerate(f.get("offsets") or []):
            for r, c in offsets:
                if -18 <= r <= 18 and -20 <= c <= 20:
                    d["owner_offsets"][i, r + 18, c + 20] = True
        self.required = slots[d["owners"] < 0]
        self.tiles = np.where(d["kind"] == 3, f["tok"], -1).astype(np.int64)
        self.dirs = np.where(d["kind"] == 3, f["tokd"], 0).astype(np.int64)
        pinned = slots[np.asarray(f["pinned"], bool)]
        self.tiles[pinned] = np.asarray(f["ys"])[pinned]
        self.dirs[pinned] = np.asarray(f["ds"])[pinned]
        self.data = d

    def inputs(self, tiles, dirs):
        ct = np.asarray(tiles, np.int64).reshape(-1, self.slots)
        cd = np.asarray(dirs, np.int64).reshape(ct.shape)
        d = {k: np.broadcast_to(a, (len(ct), *a.shape)) for k, a in self.data.items()}
        return dict(d, cur_t=ct, cur_d=cd)


class Policy:
    device = "cpu"

    def __init__(self, directory, threads=1):
        self.directory = Path(directory)
        self.checkpoint = self.directory / "economy.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        def open_model(name):
            return ort.InferenceSession(str(self.directory / name), options,
                                        providers=["CPUExecutionProvider"])
        self.economy = open_model("economy.onnx")
        self.placement = open_model("placement.onnx")

    def score(self, event):
        logits, value, wins = self.economy.run(None, economy_inputs(event))
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite policy scores")
        return logits[0], float(value.item()), wins[0]

    def step(self, board, tiles, dirs):
        return self.placement.run(None, board.inputs(tiles, dirs))

    def layout(self, features, width=16, round_number=0):
        """Fixed-order beam search. Only terminal prefixes may skip optional summons."""
        if width < 1:
            raise ValueError("Beam width must be positive")
        b = Board(features)
        beam = [(0.0, b.tiles, b.dirs, False)]
        for _ in range(b.pieces + 1):
            active = [prefix for prefix in beam if not prefix[3]]
            if not active:
                break
            expanded = [prefix for prefix in beam if prefix[3]]
            logp, selected, legal, _, _ = self.step(b, [x[1] for x in active], [x[2] for x in active])
            for i, (total, old_t, old_d, _) in enumerate(active):
                if not selected[i].any():
                    if (old_t[b.required] >= 0).all():
                        expanded.append((total, old_t, old_d, True))
                    continue
                p = int(selected[i].argmax())
                slot = b.fsl[p]
                valid = np.flatnonzero(legal[i, p])
                order = np.argsort(-logp[i, p, valid], kind="stable")[:width]
                for td in valid[order]:
                    increment = float(logp[i, p, td])
                    if not np.isfinite(increment):
                        raise ValueError("Non-finite placement score")
                    t, d = old_t.copy(), old_d.copy()
                    t[slot], d[slot] = divmod(int(td), 4)
                    expanded.append((total + increment, t, d, (t[b.fsl] >= 0).all()))
            beam = sorted(expanded, key=lambda x: -x[0])[:width]
        for _, t, d, _ in beam:
            if (t[b.required] >= 0).all():
                return dict(tiles=t.tolist(), dirs=d.tolist())
        # The Rust caller handles an infeasible layout in the same way as with PyTorch.
        return dict(tiles=b.tiles.tolist(), dirs=b.dirs.tolist())

    def placement_wins(self, features, plan):
        return self.step(Board(features), plan["tiles"], plan["dirs"])[-1][0]


def smoke_test(directory):
    folder = Path(directory)
    case = json.loads((folder / "example.json").read_text(encoding="utf8"))
    expected = json.loads((folder / "reference.json").read_text(encoding="utf8"))["328"]
    policy = Policy(folder)
    logits, _, _ = policy.score(case["economy"])
    np.testing.assert_allclose(logits, expected["logits"], rtol=1e-4, atol=1e-5)
    for width in (16, 32):
        plan = policy.layout(case["layout"], width)
        for key in ("tiles", "dirs"):
            np.testing.assert_array_equal(plan[key], expected[str(width)][key])
        print("Wolf6.4-328 ONNX OK", "beam", width, "action", int(logits.argmax()), plan)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", nargs="?", default=Path(__file__).resolve().parent)
    smoke_test(cli.parse_args().directory)
