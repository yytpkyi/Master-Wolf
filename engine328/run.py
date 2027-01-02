"""Play an offline game, or serve the same policy over JSON lines."""
import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from build import ALPHA, HERE, PROFILE, SP, TARGET, WORK

sys.path.insert(0, str(HERE.parent))


class TorchPolicy:
    checkpoint = HERE.parent / "wolf6.4-328.pt"

    def __init__(self, device="cpu", update=328):
        if update == 243:
            self.checkpoint = HERE.parent / "wolf6-243.pt"
        from wolf.model import load_pair
        self.device = device
        self.economy, self.placement = (m.to(device) for m in load_pair(update))
        self.economy.observed = self.economy.operator()
        self.placement.freeze_catalog()

    def score(self, event):
        from wolf.economy import features
        logits, value, wins = self.economy([features(event)], outcomes=True)
        return logits[0].cpu().numpy(), value.item(), wins[0].cpu().numpy()

    def layout(self, features, width, round_number=0):
        from wolf.placement import decode
        return decode(self.placement, [(round_number, features, False)], beam_width=width)[0][0]

    def placement_wins(self, features, plan):
        from wolf.placement import LayoutBatch, LayoutObservation
        batch = LayoutBatch([LayoutObservation(features)], self.device)
        ct, cd = batch.positions([(plan["tiles"], plan["dirs"])])
        return self.placement.distributions(batch, ct, cd, outcomes=True)[-1][0].cpu().numpy()


def win_rates(logits):
    return np.exp(-np.logaddexp(0, -logits)).tolist()


def environment(mode):
    pressure = mode == "pressure"
    buffs = "multi_abyss" if pressure else "single20"
    teacher = WORK / "teacher"
    econ = str(teacher / "econ-v0.3.0")
    gen = str(teacher / "placement-v0.1.0.genrs")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SH_", "ECON_", "WOLF_", "WOLF5_", "COOP_", "EVAL_"))}
    env.update(
        SH_TRAIN_MODE="mode_multi_abyss" if pressure else "mode_single_20",
        SH_DATA_DIR=str(SP / "data/versions/act3autochess-v3_1_1"),
        SH_ENEMY_BUFFS=str(ALPHA / f"training/econ/full/enemy_buffs_{buffs}.json"),
        SH_TABLES=str(PROFILE / "tables.json"), SH_SIMDATA=str(PROFILE / "simdata.json"),
        SH_LOADOUT=str(PROFILE / "loadout.json"), SH_DIY=str(PROFILE / "diy.json"),
        ECON_DIY_POOL=str(PROFILE / "wolf-pool.json"), ECON_DIY_TIERS="5",
        ECON_VERSION="act3autochess@V3_1_1", ECON_POTENTIAL="1", ECON_CULTIVATE="6=3,*=0",
        ECON_MORPHFEAT="1", ECON_OFFER_WAIT="1", SH_OFFER_LOCK="1",
        ECON_NO_ITEM_SELL="1", ECON_ITEM_DESTROY="1", SH_ITEM_ROW="1",
        SH_NO_AUTOSELL="1", SH_LIVE_LAYERS="1", SH_COCOON_FIX="1",
        SH_DEV_FIXES="all", SH_REAL_FIXES="all", ECON_DIY="1", SH_MAP_FEAT="1",
        SH_OVERFLOW_STAY="0", ECON_OFFER_FEAT="1", ECON_MERGE_FEAT="1", SH_SUMMON_PLACE="0",
        COOP_BASE_MODEL=econ, ECON_GEN_RS=gen, WOLF_ECON_MODEL=econ, WOLF_GEN_MODEL=gen,
        WOLF5_BOSS_HP="4" if pressure else "1", WOLF5_CORE_HP="4" if pressure else "1", WOLF_BATTLE_PACK=str(WORK / "battle.json"))
    return env


def send(proc, message):
    proc.stdin.write(json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n")
    proc.stdin.flush()


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"Rust process exited ({proc.poll()}). Check stderr.")
    return json.loads(line)


@contextmanager
def worker(mode, stdio=False):
    name = "wolf_live_031" if stdio else "sh_env"
    exe = TARGET / "release" / (name + (".exe" if os.name == "nt" else ""))
    if not exe.is_file() or not (PROFILE / "simdata.json").is_file():
        raise SystemExit("Run python engine328/build.py first")
    with subprocess.Popen([str(exe)] + ([] if stdio else ["pressure"]),
                          cwd=ALPHA, env=environment(mode), text=True, encoding="utf8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1) as proc:
        try:
            yield proc
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=4)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                proc.kill()


def layout(model, event, beam):
    if not event["features"].get("fixedOrder"):
        raise ValueError("Expected a fixed-order placement request")
    return model.layout(event["features"], beam, event["round"])


def play(proc, pair, mode, seed, beam, update=328):
    pressure = mode == "pressure"
    send(proc, dict(command="game", seed=seed, original=(update == 243), train=True, nativeEcon=False, jointLayout=True,
                    learnSummons=True, rescueWaveCopies=0, trainingLife=18, supportMultiplier=1, copies=pressure,
                    forcedFirst=False, requireDeployment=True))
    actions = layouts = 0
    while True:
        event = receive(proc)
        kind = event["event"]
        if kind == "policy":
            scores, _, _ = pair.score(event)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite logits")
            send(proc, {"action": int(scores.argmax())})
            actions += 1
        elif kind == "layout":
            plan = layout(pair, event, beam)
            send(proc, dict(tiles=plan["tiles"], dirs=plan["dirs"], candidates=[]))
            result = receive(proc)
            if result["event"] != "layout_result" or not result["applied"]:
                raise RuntimeError(f"Placement failed in round {event['round']}")
            layouts += 1
        elif kind == "done":
            if event.get("error") or not event["rounds"] or event["seed"] != seed:
                raise RuntimeError(event.get("error") or "Invalid result")
            if pressure != any(len(r["teammateHoldings"]) == 3 for r in event["rounds"]):
                raise RuntimeError("Unexpected teammate configuration")
            if any(r["original"] != (update == 243) for r in event["rounds"]):
                raise RuntimeError("Wrong movement rules")
            event.update(update=update, mode=mode, actions=actions, layouts=layouts, beam=beam)
            return event
        else:
            raise RuntimeError(f"Unexpected event {kind}")


def call(proc, op, query):
    send(proc, dict(query, api=1, op=op))
    reply = receive(proc)
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]


def request(proc, pair, op, query, beam):
    result = call(proc, op, query)
    if op == "status":
        result.update(update=328, beam_width=beam, econ="master_wolf", placement="master_wolf",
                      checkpoint=str(pair.checkpoint), profile="wolf",
                      scorer="disabled", device=pair.device)
    if op in ("rank", "card", "diy"):
        scores, value, wins = pair.score(result.pop("observation"))
        ranked = result["ranked"]
        if sorted(c["index"] for c in ranked) != list(range(len(scores))):
            raise ValueError("Candidate count mismatch")
        for action, score in zip(sorted(ranked, key=lambda c: c["index"]), scores.tolist()):
            action["logit"] = score
        ranked.sort(key=lambda c: c["logit"], reverse=True)
        result.update(value=value, win_rates=win_rates(wins))
    if op == "layout" and "observation" in result:
        plan = layout(pair, dict(round=result["round"], features=result["observation"]), beam)
        output = call(proc, "decode_layout", dict(query, chosen_tiles=plan["tiles"], chosen_dirs=plan["dirs"]))
        if query.get("report_outcomes"):
            output["placement_win_rates"] = win_rates(pair.placement_wins(result["observation"], plan))
        return output
    return result


def serve(proc, pair, beam):
    for line in sys.stdin:
        try:
            q = json.loads(line)
            response = request(proc, pair, q.pop("op"), q, beam)
            print(json.dumps({"result": response}, ensure_ascii=False, allow_nan=False), flush=True)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["solo", "pressure"], default="solo")
    parser.add_argument("--seed", type=int, default=930641000)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--onnx", type=Path, help="Use a Wolf6.4-328 ONNX directory on CPU instead of PyTorch")
    parser.add_argument("--output", type=Path, help="Save full round summaries as JSONL to a new file")
    parser.add_argument("--baseline243", action="store_true", help="Play Wolf243 on r8 with its original movement rules")
    parser.add_argument("--stdio", action="store_true", help="JSONL request mode for external adapters")
    args = parser.parse_args()
    if args.baseline243 and args.stdio:
        parser.error("--baseline243 is for offline evaluation only")
    update = 243 if args.baseline243 else 328
    if min(args.beam, args.games, args.threads) < 1 or not 0 <= args.seed <= 2**32 - args.games:
        parser.error("Invalid count or seed")
    if args.onnx:
        if args.device != "cpu":
            parser.error("--onnx currently requires --device cpu")
        if args.baseline243:
            from onnx243.runtime import Policy
        else:
            from onnx328.runtime import Policy
        context = nullcontext()
    else:
        import torch
        torch.set_num_threads(args.threads)
        context = torch.inference_mode()
    with context, worker(args.mode, args.stdio) as proc:
        pair = Policy(args.onnx, args.threads) if args.onnx else TorchPolicy(args.device, update)
        if args.stdio:
            return serve(proc, pair, args.beam)
        ready = receive(proc)
        if ready.get("battleCore") != "simcore-0.3.4-r8" or ready.get("policyAbi") != "wolf-v4":
            raise RuntimeError(ready)
        print(ready, flush=True)
        out = args.output.open("x", encoding="utf8") if args.output else None
        try:
            for seed in range(args.seed, args.seed + args.games):
                game = play(proc, pair, args.mode, seed, args.beam, update)
                if out:
                    print(json.dumps(game, ensure_ascii=False), file=out, flush=True)
                bosses = [(r["phase"], r["won"], r["damageFraction"], r["battleSeconds"])
                          for r in game["rounds"] if r["phase"] != "normal"]
                print(seed, len(game["rounds"]), game["actions"], game["layouts"], bosses, flush=True)
        finally:
            if out:
                out.close()


if __name__ == "__main__":
    main()
