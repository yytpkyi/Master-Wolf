"""Export the Wolf6.4-328 fixed loadout from the pinned Stronghold data."""
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SP = ROOT / ".work/sp"
DATA = SP / "data/versions/act3autochess-v3_1_1"
UPSTREAM = ROOT / ".work/alpha"
PROFILE_EXPORTER = ROOT / "export-profile.mjs"


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f"Upstream JS does not match the pinned version at {before!r}")
    return code.replace(before, after, 1)


CONFIG = ROOT / "player.json"
TOOLS = UPSTREAM / "engine/tools"
VERSION = "act3autochess@V3_1_1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def export(folder):
    cfg = read(CONFIG)
    chess = read(DATA/"chess.json")
    presets = {(str(r["tier"]), r["name"]): r for k, r in chess.items()
               if k.endswith("_a") and not r["isDiy"] and not r["isHidden"]}
    loadout = {}
    for tier, skills in cfg["skills"].items():
        for name, skill in skills.items():
            r = presets[tier, name]
            elite = chess[r["goldenId"]]
            module = cfg["modules"].get(name, elite["module"]["id"])
            loadout[r["chessId"]] = dict(skill=skill-1, module=module)
    custom = cfg["custom5"]
    write(folder/"loadout.json", {k:dict(skill=v["skill"],module=v["module"] or "none") for k,v in loadout.items()})
    write(folder/"wolf-pool.json", {"pool":[dict(c, tiers=[5]) for c in custom]})
    write(folder/"opening.json", dict(operatorProfile=cfg["operatorProfile"], diy={}))
    node = shutil.which("node") or "node"
    env = dict(os.environ, SP_REPO=str(SP), SRL=str(UPSTREAM/"training"),
               ECON_VERSION=VERSION, ECON_DIY_POOL=str(folder/"wolf-pool.json"),
               SH_TRAIN_OPENING=str(folder/"opening.json"), WOLF_LOADOUT=str(folder/"loadout.json"))
    apply = ("\nconst { applyTrainingProfile } = await import('" + PROFILE_EXPORTER.as_uri() +
             "'); applyTrainingProfile(ps, data);\n")
    for name in ("diy", "tables", "simdata"):
        script = folder/f"gen_{name}.mjs"
        code = (TOOLS/script.name).read_text(encoding="utf8")
        args = []
        if name == "diy":
            code = replace_once(code, "const ps = m.order[0];", "const ps = m.order[0];"+apply)
        else:
            code = replace_once(code, "const ECON = `${ROOT}training/econ/`;", "const ECON = process.env.SRL + '/econ/';")
            code = replace_once(code, "econPath('loadout.json')", "process.env.WOLF_LOADOUT")
            code = replace_once(code, "if (res && res.ok)", "if (!res?.ok) throw Error(JSON.stringify(res)); if (res.ok)")
            code = replace_once(code, "const gd = ps.gd || m.gd;", apply+"const gd = ps.gd || m.gd;")
        if name == "simdata":
            args = ["--diy",str(folder/"diy.json"),"--potential","1"]
        script.write_text(code, encoding="utf8")
        dest = folder/(name+".json")
        subprocess.run([node,script,dest,"--version",VERSION,*args],cwd=UPSTREAM,env=env,check=True)
        if name == "diy":
            data = read(dest)
            # Keep all configured candidates available for recognition and ban replacement.
            data["limits"]["5"] = len(custom)
            data["bringLimits"]["5"] = cfg["bringLimit5"]
            t = data["tiers"]["5"]
            by_id = {c["charId"]:c for c in t["cands"]}
            t["cands"] = [by_id[c["charId"]] for c in custom]
            for pick, c in zip(custom,t["cands"]):
                expected = dict(charId=pick["charId"],skillIndex=pick["skill"]-1,uniEquipId=pick["module"])
                for form in c["forms"]:
                    if form["kept"] != expected or form["cult"] != [1,3]:
                        raise ValueError((pick,form["kept"],form["cult"]))
            write(dest,data)
    sim = read(folder/"simdata.json")
    for k, choice in loadout.items():
        for key in (k,chess[k]["goldenId"]):
            actual = sim["loadouts"][key].split("|")
            cult = [1, 3 if chess[k]["rarity"]==6 else 0]
            if actual[0] != str(choice["skill"]) or sim["cultivation"][key] != cult or (
                    key!=k and actual[1] != (choice["module"] or "none")):
                raise ValueError((chess[k]["name"], key, choice,actual,sim["cultivation"][key]))
    if len(sim["diy"]) != len(custom)*cfg["bringLimit5"]*2 or not all(sim["diy"].values()):
        raise ValueError("自选战斗数据不完整")
