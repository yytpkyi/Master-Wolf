"""Compare the two inference backends on identical encoded, unpadded observations."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine243"))
from run import TorchPolicy, worker, receive, play
from runtime import Board, Policy, smoke_test
from wolf.placement import LayoutBatch, LayoutObservation


class Compare:
    def __init__(self, folder):
        self.ref, self.ort = TorchPolicy(), Policy(folder)
        self.n = Counter()
        self.error = Counter()

    def close(self, name, x, y):
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-5, equal_nan=False, err_msg=name)
        self.error[name] = max(self.error[name], float(np.abs(x - y).max(initial=0)))

    def score(self, event):
        x, y = self.ref.score(event), self.ort.score(event)
        for key, a, b in zip(("action", "value", "win_logits"), x, y):
            self.close(key, a, b)
        np.testing.assert_equal(x[0].argmax(), y[0].argmax())
        self.n["actions"] += 1
        return y

    def layout(self, features, width, round_number):
        x = self.ref.layout(features, width, round_number)
        y = self.ort.layout(features, width, round_number)
        np.testing.assert_equal(x, y)
        self.n["layouts"] += 1
        obs, board = LayoutObservation(features), Board(features)
        batch = LayoutBatch([obs], "cpu")
        tiles, dirs = obs.ct.copy(), obs.cd.copy()
        np.testing.assert_equal(tiles, board.tiles)
        np.testing.assert_equal(dirs, board.dirs)
        for _ in range(obs.pieces + 1):
            ct, cd = batch.positions([(tiles, dirs)])
            _, lp, sel, legal, v, wins = self.ref.placement.distributions(batch, ct, cd, outcomes=True)
            olp, osel, olegal, ov, owins = self.ort.step(board, tiles, dirs)
            np.testing.assert_equal(sel.numpy(), osel)
            np.testing.assert_equal(legal.numpy(), olegal)
            self.close("placement_value", v.numpy(), ov)
            self.close("placement_win_logits", wins.numpy(), owins)
            self.n["prefixes"] += 1
            if not osel.any():
                break
            p = osel[0].argmax()
            slot = board.fsl[p]
            mask = olegal[0, p]
            self.close("location", lp.numpy()[0, p, mask], olp[0, p, mask])
            t, d = x["tiles"][slot], x["dirs"][slot]
            if t < 0 or not mask[t * 4 + d]:
                raise ValueError("Decoded move outside the legal mask")
            self.n["summons"] += int(board.data["owners"][p] >= 0)
            tiles[slot], dirs[slot] = t, d
        np.testing.assert_equal(tiles, x["tiles"])
        np.testing.assert_equal(dirs, x["dirs"])
        return y


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    smoke_test(args.folder)
    compare = Compare(args.folder)
    for mode in ("solo", "pressure"):
        with worker(mode) as proc:
            if receive(proc).get("policyAbi") != "wolf-v4":
                raise RuntimeError("Unexpected policy ABI")
            for i in range(args.games):
                game = play(proc, compare, mode, args.seed + i, args.beam)
                print(mode, game["seed"], game["actions"], game["layouts"], flush=True)
    print("Totals", dict(compare.n))
    print("Max absolute errors", dict(compare.error))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--seed", type=int, default=930641000)
    cli.add_argument("--games", type=int, default=1, help="Number of seeds per mode")
    cli.add_argument("--beam", type=int, default=16)
    main(cli.parse_args())
