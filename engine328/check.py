"""Regression checks against the compiled encoder using a synthetic preparation."""
import argparse
from run import call, worker, request, TorchPolicy, receive, send


def check(pair):
    hand = dict(uid=1, name="山", slot=0)
    field = dict(uid=2, name="空弦", cell=[1, 1], dir="right")
    q = dict(round=6, level=4, hp=18, cap=6, money=4, map="m01", board=[field],
             bench=[hand], tiles=[[x, y, y == 1] for y in range(4) for x in range(7)])
    with worker("solo", stdio=True) as proc:
        def rank(**changes):
            rows = request(proc, pair, "rank", dict(q, **changes), 16)["ranked"]
            return {(a["kind"], a.get("uid")) for a in rows}

        assert call(proc, "status", {})["policyAbi"] == "wolf-v4"
        choices = rank()
        assert ("field", 1) in choices and ("bench", 2) in choices, choices
        assert ("end", None) not in choices
        assert ("field", 1) not in rank(benched=[1])
        assert ("end", None) in rank(benched=[1])
        assert rank(refill=True, benched=[1]) == {("field", 1)}
        assert rank(refill=True, cap=1) == {("end", None)}
        assert rank(refill=True, tiles=[[1, 1, True]]) == {("end", None)}
        assert call(proc, "status", {})["refillPolicy"] == "2A-v1"
        assert ("bench", 2) not in rank(fielded=[2])
        assert ("end", None) in rank(cap=1)
        assert ("end", None) in rank(bench=[])
        assert ("field", 1) not in rank(tiles=[[1, 1, True]])
        assert ("end", None) in rank(tiles=[[1, 1, True]])
        assert request(proc, pair, "layout", dict(q, field_uid=1), 16)["plan"]
        q["wave"] = {"counts": {"enemy_1000_gopro_2": 5}, "routes": []}
        plan = request(proc, pair, "layout", dict(q, report_outcomes=True), 16)
        assert len(plan["placement_win_rates"]) == 2
        assert len(plan["plan"]) == 1 and plan["scored"] == 0, plan
        owner = dict(field, name="Mon3tr")
        token = dict(owner=2, token="token_10050_monstr_prosts", slot=0)
        full = dict(board=[owner], bench=[], summons=[token], unknown_bench=list(range(1, 10)))
        assert not any(a == "field_token" for a, _ in rank(**dict(full, unknown_bench=[])))
        assert any(a == "field_token" for a, _ in rank(**full))
        assert not any(a == "field_token" for a, _ in rank(**full, tiles=[[1, 1, True]]))
        assert not any(a == "field_token" for a, _ in rank(**full, refill=True))
        print("OK: legal tiles, end mask, two-way masks and refill, deployment and beam placement")
    with worker("solo") as proc:
        assert receive(proc)["event"] == "ready"
        send(proc, dict(command="auditSummons", roster=[
            "chess_char_2_17_a", "chess_char_4_15_a", "chess_char_5_20_a"]))
        audit = receive(proc)
        assert audit["event"] == "summon_audit" and audit["results"], audit
        errors = [row for row in audit["results"] if not row["success"]]
        assert not errors, errors
        print("Summon checks:", len(audit["results"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--onnx")
    args = cli.parse_args()
    if args.onnx:
        from onnx328.runtime import Policy
        check(Policy(args.onnx))
    else:
        import torch
        torch.set_num_threads(1)
        with torch.inference_mode():
            check(TorchPolicy())
