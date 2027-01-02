"""Build a self-contained Wolf6.4-328 inference archive from an explicit file list."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import onnx
import onnxruntime as ort

from export import ROOT, SHA, OPSET
from runtime import smoke_test


def digest(data):
    return hashlib.sha256(data).hexdigest()


def as_json(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf8")


def describe(data):
    model = onnx.load_model_from_string(data)
    onnx.checker.check_model(model, full_check=True)
    if [(op.domain, op.version) for op in model.opset_import] != [("", OPSET)]:
        raise ValueError("Unexpected graph opset")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    def spec(values):
        return {v.name: dict(type=v.type, shape=v.shape) for v in values}
    return dict(sha256=digest(data), inputs=spec(session.get_inputs()), outputs=spec(session.get_outputs()))


def main(folder):
    if digest((ROOT / "wolf6.4-328.pt").read_bytes()) != SHA:
        raise ValueError("Unexpected source checkpoint")
    smoke_test(folder)
    files = {name: (ROOT / name).read_bytes() for name in
             ("example.json", "NOTICE.md", "upstream/LICENSE", "upstream/NOTICE.md")}
    for name in ("runtime.py", "README.md"):
        files[name] = (ROOT / "onnx328" / name).read_bytes()
    reference = json.loads((ROOT / "reference.json").read_bytes())
    files["reference.json"] = as_json({"328": reference["328"]})
    graphs = {}
    for name in ("economy.onnx", "placement.onnx"):
        files[name] = (folder / name).read_bytes()
        graphs[name] = describe(files[name])
    files["manifest.json"] = as_json(dict(model="Wolf6.4-328", checkpoint_sha256=SHA, opset=OPSET,
                                          policy_abi="wolf-v4", refill_policy="2A-v1", beam_width=16, graphs=graphs))
    files["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(files.items())).encode()
    archive = folder.parent / "wolf6.4-328-onnx-v1.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(archive, archive.stat().st_size, digest(archive.read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    main(cli.parse_args().folder)
