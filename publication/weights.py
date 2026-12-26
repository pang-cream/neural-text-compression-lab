"""Export the fixed networks, verify their deployed bytes, or check optional online snapshots."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import struct

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from dense.snapshot import digest

SRC = "2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe"
BILSTM = "residue11-cost-radix30"
DUAL = "dual11-s100-wide-cache"
EXPERT = "exact24-anchors40-v2"
FIXED = [
    ("bridge/code11-h96", ("2jncofjz",), (BILSTM, DUAL)),
    ("stream/b11-long-h256", ("38phmdm0", "mx0rzmnj"), (DUAL,)),
    ("bridge/projection24-e112-d64-v2", ("yf9444uz",), (EXPERT,)),
    ("stream/anchors11-h192", ("4qlr4t5p",), (EXPERT,)),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_from(config):
    if config["role"] == "stream":
        from stream_model import StreamGRU
        model = StreamGRU(**config["spec"])
    elif config["role"] == "bridge":
        from context_model import make_model
        model = make_model(config["spec"])
    else:
        raise ValueError("Unsupported fixed model")
    return model.eval()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_fixed(path):
    """Instantiate the project's PyTorch module from a fixed .safetensors file."""
    cfg = read_json(path.with_suffix(".json"))
    require(cfg["file"] == path.name and cfg["sha256"] == digest(path), f"Unexpected weights: {path}")
    state = load_file(path, device="cpu")
    require(cfg["source_sha256"] == SRC and sum(t.numel() for t in state.values()) == cfg["parameters"]
            and all(torch.isfinite(t).all() for t in state.values()), "Wrong source, size or coefficients")
    net = model_from(cfg)
    net.load_state_dict(state, strict=True)
    require(all(torch.equal(v, state[k]) for k, v in net.state_dict().items()), "State load changed coefficients")
    return net, cfg


def verify_bytes(cfg, net, archive, report):
    """Requantize the research model and compare against deployed row scales and symbols."""
    from bridge_codec import load_archive
    from bridge_inference import pack_model
    from dense.compact import parameter_bytes

    data = read_json(report)
    enc = data["encode"]
    spec, parts = load_archive(archive)
    file_sha = digest(archive)
    is_stream = cfg["role"] == "stream"
    key = "stream_weights" if is_stream else "weights"
    precision = spec["stream_precision" if is_stream else "precision"]
    plan = None if is_stream else spec.get("weight_plan")
    model_cfg = spec["stream_model" if is_stream else "model"]
    expected = dict(cfg["spec"])
    if is_stream:
        expected["block"] = model_cfg["block"]
    require(model_cfg == expected and cfg["train"] == enc["stream_train" if is_stream else "train"]
            and enc["source_sha256"] == data["verification"]["sha256"] == SRC
            and enc.get("archive_sha256", file_sha) == file_sha and spec == enc["spec"]
            and data["verification"]["verified"], "Unverified or inconsistent archive")
    packed = pack_model(net.half(), precision, plan, spec.get("weight_layout", "packed"))
    require(packed == parameter_bytes(spec, parts, key), f"{key} does not match {archive}")
    return dict(archive=archive.name, archive_sha256=file_sha, segment=key, bytes=len(parts[key]),
                packed_sha256=sha256(packed).hexdigest(), precision=precision, plan=plan,
                block=model_cfg["block"], identical=True)


def export(work, out):
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for name, ids, archives in FIXED:
        checkpoint = work / "weights" / f"{name}.pt"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(set(ck) == {"state", "train", "spec", "source_sha256"} and ck["source_sha256"] == SRC,
                f"Unexpected checkpoint: {checkpoint}")
        state = {k: v.contiguous() for k, v in ck["state"].items()}
        require(all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in state.values()),
                f"Unexpected precision: {checkpoint}")
        target = out / (checkpoint.stem + ".safetensors")
        save_file(state, target, metadata={"format": "pt", "source_sha256": SRC, "checkpoint": checkpoint.name})
        config = {k: v for k, v in ck.items() if k != "state"}
        config.update(file=target.name, role=name.split("/")[0], sha256=digest(target),
                      original_checkpoint=checkpoint.name, checkpoint_sha256=digest(checkpoint),
                      dtype="F32", bytes=target.stat().st_size, parameters=sum(t.numel() for t in state.values()),
                      training_runs=["https://swanlab.cn/@pang_cream/Interesting/runs/" + i for i in ids])
        path = target.with_suffix(".json")
        path.write_text(json.dumps(config, indent=2) + "\n")
        model, _ = load_fixed(target)
        require(all(torch.equal(state[k], v) for k, v in model.state_dict().items()), "Export altered tensors")
        config["deployments"] = [verify_bytes(config, model, work / f"archives/normalized/{a}.brg",
                                              work / f"reports/normalized/{a}.json") for a in archives]
        path.write_text(json.dumps(config, indent=2) + "\n")
        index.append({k: v for k, v in config.items() if k not in {"spec", "train"}})
        print(f"{target.name}: {config['parameters']:,} parameters. Matched {', '.join(archives)}.", flush=True)
        del state, ck, model
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    (out / "mixed-plan.json").write_text(json.dumps({"bits": index[0]["deployments"][0]["plan"]}, indent=2) + "\n")


def restore_pt(folder, output):
    """Rebuild torch checkpoint dictionaries for the project's training/encoding tools."""
    # A public checkout has one model. Older research bundles can contain four.
    selected = []
    for name, _, _ in FIXED:
        path = folder / (Path(name).name + ".safetensors")
        if path.is_file():
            selected.append((name, path))
    require(selected, f"No supported SafeTensors models found in {folder}")
    output.mkdir(parents=True, exist_ok=False)
    for name, path in selected:
        model, config = load_fixed(path)
        require(config["role"] == name.split("/")[0], f"Incorrect model role for {path.name}")
        ck = {k: config[k] for k in ("source_sha256", "spec", "train")}
        ck["state"] = model.state_dict()
        target = output / (name + ".pt")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            torch.save(ck, f)
        reread = torch.load(target, map_location="cpu", weights_only=True)
        require(all(torch.equal(v, reread["state"][k]) for k, v in ck["state"].items()), "PT mismatch")
        print(target)


def online(folder, archive, report):
    """Check LibNC final parameter counts and finite values with an independent SafeTensors reader."""
    snap = read_json(folder / "snapshot.json")
    data = read_json(report)
    enc, dec = data["encode"], data["decode"]
    require(data["verification"]["verified"] and
            snap["archive_sha256"] == digest(archive) == enc["archive_sha256"] and
            snap["target_sha256"] == data["verification"]["sha256"] == dec["sha256"] == enc["source_sha256"]
            and digest(folder / "base-vocabulary.tsv") == snap["base_vocabulary_sha256"]
            and snap["models"] == dec["snapshots"] and len(snap["models"]) == 3, "Unbound research snapshots")
    total = 0
    for i, row in enumerate(snap["models"]):
        p = folder / row["file"]
        with p.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
        require(row["bytes"] == p.stat().st_size and digest(p) == row["sha256"]
                and row["raw_sha256"] == digest(p, 8+length), "Incorrect tensor data or metadata")
        counts = Counter()
        with safe_open(p, framework="pt", device="cpu") as f:
            require(all(row[k] == v for k, v in f.metadata().items()), "Metadata mismatch")
            require(len(f.keys()) == row["tensors"], "Tensor count mismatch")
            for k in f.keys():
                tensor = f.get_tensor(k)
                require(bool(torch.isfinite(tensor).all()), f"Nonfinite tensor {k}")
                counts[f.get_slice(k).get_dtype()] += tensor.numel()
        encoder, decoder = enc["online_models"][i], dec["online_models"][i]
        require(dict(counts) == row["by_dtype"] and
                row["parameters"] == sum(counts.values()) == decoder["params"] == encoder["online_params"]
                and row["hits"] == decoder["hits"] == encoder["online_hits"]
                and row["profile"] == encoder["profile"], "The snapshot belongs to another model")
        total += p.stat().st_size
        print(p.name, dict(counts), row["sha256"])
    print("Snapshot bytes, excluding index and vocab", total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    ex = actions.add_parser("export")
    ex.add_argument("--work", type=Path, default=Path("work"))
    ex.add_argument("--out", type=Path, default=Path("work/delivery/round2/weights/fixed"))
    rt = actions.add_parser("restore")
    rt.add_argument("folder", type=Path)
    rt.add_argument("output", type=Path)
    check = actions.add_parser("online")
    check.add_argument("folder", type=Path)
    check.add_argument("archive", type=Path)
    check.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "export":
        export(args.work, args.out)
    elif args.action == "restore":
        restore_pt(args.folder, args.output)
    else:
        online(args.folder, args.archive, args.report)


if __name__ == "__main__":
    main()
