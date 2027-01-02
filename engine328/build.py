"""Build Wolf6.4-328 from source without changing any upstream checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "engine243"
WORK = HERE / ".work"
RUN = WORK / "run"
ALPHA = WORK / "alpha"
SP = WORK / "sp"
PROFILE = WORK / "profile"
TARGET = WORK / "target"
REPOS = {
    "alpha": ("Archettto/alpha-ark", "48cda56acf9d1679130f1b853212dd436e85515c"),
    "simcore": ("134820134820/Arknights-Stronghold-Rust", "12503a3a419ee7befe2ad137fba1c60e4403b67b"),
    "sp": ("sganggs/Stronghold-Protocol", "3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa"),
}
BRIDGE = ("https://raw.githubusercontent.com/bluenight258/arknights-stronghold-ai/"
          "cac8e81e3c73ca9e0bd115129727954f91d5cc0e/stronghold_maa/alphaark/alphaark_cpu.rs")
WEIGHTS = {
    "econ-v0.3.0": "ada427681431824c859ba67b968232b29745b1d8f49114aec7ba2be34098b131",
    "econ-v0.3.0.json": "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6",
    "placement-v0.1.0.genrs": "5f449997f31c390c1328ca00ab5b4b262f62efa0a02b05f505e9ab26c34a1c7b",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, sha=None):
    if dest.is_file() and (sha is None or digest(dest) == sha):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", dest.name, flush=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
        shutil.copyfileobj(src, out)
    if sha and digest(tmp) != sha:
        raise ValueError(f"SHA-256 mismatch for {url}")
    tmp.replace(dest)


def upstream(key):
    repo, rev = REPOS[key]
    root = WORK / key
    if root.is_dir():
        return
    archive = WORK / f"{rev}.zip"
    download(f"https://codeload.github.com/{repo}/zip/{rev}", archive)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp, zipfile.ZipFile(archive) as z:
        prefix = repo.split("/")[-1] + "-" + rev
        for item in z.infolist():
            parts = item.filename.split("/")
            if parts[0] != prefix or ".." in parts or "\\" in item.filename or ":" in item.filename:
                raise ValueError(item.filename)
            if key == "alpha" and parts[1] not in ("training", "engine", "data"):
                continue
            z.extract(item, tmp)
        (Path(tmp) / prefix).rename(root)


def patch(folder, files, check_applied=False):
    data = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(folder.parent.resolve()))
    cmd = ["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn"]
    if check_applied and subprocess.run(cmd + ["--reverse", "--check"], cwd=folder,
            input=data, env=env, stderr=subprocess.DEVNULL).returncode == 0:
        return
    subprocess.run(cmd, input=data, cwd=folder, env=env, check=True)


def assemble():
    for key in ("alpha", "simcore"):
        upstream(key)
    bridge = WORK / "alphaark_cpu.rs"
    download(BRIDGE, bridge)
    raw = bridge.read_text(encoding="utf8").encode()
    if hashlib.sha256(raw).hexdigest() != "abf7c13b6bc6f601d8376d37dff73379f0e52858e641844000edda9b6196ad24":
        raise ValueError("Unexpected alphaark_cpu.rs revision")
    hashes = json.loads((BASE / "sources.json").read_text(encoding="utf8"))
    fixed = json.loads((HERE / "sources.json").read_text(encoding="utf8"))
    hashes["simcore"] = fixed["simcore"]
    for key, src, dest in (("simcore", WORK / "simcore", RUN / "simcore"),
                           ("alpha", ALPHA / "engine", RUN / "alpha/engine")):
        shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "target"))
        for rel in hashes[key]:
            f = dest / rel
            if f.is_file():
                f.write_bytes(f.read_text(encoding="utf8").encode())
        overlay = (BASE if key == "alpha" else HERE) / key
        patch(dest, sorted((overlay).rglob("*.patch")))
        for f in overlay.rglob("*.rs"):
            out = dest / f.relative_to(overlay)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(f.read_text(encoding="utf8").encode())
        for rel, expected in hashes[key].items():
            if digest(dest / rel) != expected:
                raise RuntimeError(f"Unexpected source after patching {key}/{rel}")
    (dest / "src/wolf_live.rs").write_bytes(raw)
    patch(dest, [BASE / "live.patch"])
    if digest(dest / "src/wolf_live.rs") != "15bff1b7b0d9a743c682d639b9c7eeaa454ca681b2d14e1cdaf89bbb6956d700":
        raise RuntimeError("Unexpected encoder after patching")
    # Use the same pinned AlphaArk bridge as 243, then apply only 328 changes.
    for rel in fixed["alpha"]:
        f = dest / rel
        if f.is_file():
            f.write_bytes(f.read_text(encoding="utf8").encode())
    patch(dest, sorted((HERE / "alpha").rglob("*.patch")))
    shutil.copyfile(HERE / "alpha/src/refill.rs", dest / "src/refill.rs")
    for rel, expected in fixed["alpha"].items():
        if hashlib.sha256((dest / rel).read_text(encoding="utf8").encode()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected 328 source {rel}")
    version = "training/econ/versions/v3_1_1"
    shutil.copytree(ALPHA / version, RUN / "alpha" / version, dirs_exist_ok=True)
    print("Verified patched sources", flush=True)


def resources():
    from account import export
    upstream("alpha")
    upstream("sp")
    for name in ("sp-data.patch", "sp-code.patch"):
        patch(SP, [ALPHA / "data" / name], check_applied=True)
    PROFILE.mkdir(exist_ok=True)
    export(PROFILE)
    pack = WORK / "battle.json"
    expected = "b56cea0025c57a5c5332b65868662f5870274fac3568ae892e083e6a598fa17b"
    if not pack.exists() or digest(pack) != expected:
        archive = WORK / "r8.tar.gz"
        download(f"https://github.com/{REPOS['simcore'][0]}/releases/download/v0.3.4/"
                 "act3autochess-v3_1_1-data-r8.tar.gz", archive,
                 "a5ce25e17de06a1034d57fe75655e969023d6ba7989519a7349d1e95336e6402")
        with tarfile.open(archive) as t, t.extractfile("data/battle.json") as src, pack.open("wb") as f:
            shutil.copyfileobj(src, f)
    if digest(pack) != expected:
        raise ValueError("Unexpected battle.json")
    for name, sha in WEIGHTS.items():
        download(f"https://github.com/Archettto/alpha-ark/releases/download/v0.3.0/{name}",
                 WORK / "teacher" / name, sha)
    print("Account, battle pack and reference assets ready")


def build(args):
    assemble()
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET), CARGO_PROFILE_RELEASE_LTO="false",
               CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16", CARGO_PROFILE_RELEASE_DEBUG="0")
    cmd = ["cargo", "build", "--release", "--locked", "--bin", "sh_env", "--bin", "wolf_live_031",
           "-j", str(args.jobs)]
    if args.offline:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=RUN / "alpha/engine", env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", "--jobs", type=int, default=3)
    parser.add_argument("--offline", action="store_true", help="Use the local Cargo cache")
    parser.add_argument("--only", choices=("code", "data"))
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    if args.only != "data":
        build(args)
    if args.only != "code":
        resources()
