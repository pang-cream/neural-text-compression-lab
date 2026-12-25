"""Optional online NNCP entropy codec. Its weights are regenerated during decoding."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
NNCP = Path(os.environ.get("BRG_NNCP_DIR",
            ROOT / "work" / "build" / "external" / "nncp-2024-06-05")).resolve()
PROFILES = {
    "tiny": (4, 512, 12288, 65536),
    "medium": (8, 512, 262144, 3145728),
    "deep": (12, 768, 393216, 3145728),
    "replay12": (12, 768, 393216, 4718592),
    "replay6": (10, 768, 393216, 2359296),
    "large": (16, 1024, 393216, 6291456),
    "wide14": (16, 1024, 393216, 5505024),
}


def parameters(profile, symbols):
    """Exact size for the enwik8 GEGLU configuration printed by nc_get_param_count."""
    layers, width, _, _ = PROFILES[profile]
    return (layers*(13*width*width + 331*width) + 320*(width//128)
            + 2*width + 2*symbols*width + symbols)


def command(profile, symbols):
    layers, width, block, replay = PROFILES[profile]
    if not 256 < symbols <= 65535 or symbols % 8:
        raise ValueError("Use a 16-bit symbol stream with a multiple-of-eight vocabulary")
    return ["--profile", "enwik8", "--n_layer", str(layers), "--d_model", str(width),
            "--n_head", str(width // 128), "--d_inner", str(3 * width),
            "--n_symb", str(symbols), "--batch_size", "64", "--block_len", str(block),
            "--retrain_len", str(replay)]


def cuda_device(index=0):
    """Read a logical CUDA device using the driver, with no PyTorch dependency."""
    import ctypes as ct
    from uuid import UUID
    lib = ct.CDLL("libcuda.so.1")
    device = ct.c_int()
    name = ct.create_string_buffer(256)
    serial = ct.create_string_buffer(16)
    if (lib.cuInit(0) or lib.cuDeviceGet(ct.byref(device), index)
            or lib.cuDeviceGetName(name, len(name), device)
            or lib.cuDeviceGetUuid(serial, device)):
        raise RuntimeError("The online configuration needs a visible CUDA device")
    return name.value.decode(), "GPU-" + str(UUID(bytes=serial.raw))


def binary_signature(program="nncp", index=0):
    if program != "nncp" and not (program.startswith("nncp_") and program[5:].isalnum()):
        raise ValueError("Unexpected NNCP program name")
    files = [NNCP / name for name in (program, "libnc.so", "libnc_cuda.so")]
    if not all(path.is_file() for path in files):
        raise RuntimeError(f"Install the matching NNCP runtime for {program}")
    return dict(gpu=cuda_device(index)[0], binaries=[sha256(path.read_bytes()).hexdigest() for path in files])


def _monitor(process, report, progress=None):
    """Sample total device allocations of this codec and its NNCP subprocess."""
    try:
        import pynvml as nv
        nv.nvmlInit()
        handle = nv.nvmlDeviceGetHandleByUUID(cuda_device()[1])
        pids = {os.getpid(), process.pid}
        peak, child_peak = 0, 0
        next_log = 0
        while process.poll() is None:
            used = {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)
                    if p.pid in pids and p.usedGpuMemory is not None}
            peak = max(peak, sum(used.values()))
            child_peak = max(child_peak, used.get(process.pid, 0))
            if progress and time.monotonic() >= next_log:
                progress()
                next_log = time.monotonic() + 15
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        if child_peak:
            report.update(online_peak_MiB=child_peak / 2**20, online_processes_MiB=peak / 2**20)
    except Exception as error:
        # Missing telemetry is independent of the codec and must never orphan it.
        report["online_monitor_error"] = str(error)
    finally:
        process.wait()


def run(content, action, options=(), report=None):
    # No pretrained parameters, dictionaries, existing corpus files or network inputs.
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        s for s in (str(NNCP), "/usr/local/cuda/lib64", env.get("LD_LIBRARY_PATH")) if s)
    with TemporaryDirectory(dir=ROOT / "work" / "build", prefix="online-") as folder:
        directory = Path(folder)
        source, dest = directory / "input", directory / "output"
        source.write_bytes(content)
        program = [str(NNCP / "nncp"), "--cuda", *options, action, str(source), str(dest)]
        log_dir = ROOT / "work" / "logs" / "benchmark" / "dense"
        log_dir.mkdir(parents=True, exist_ok=True)
        name = f"nncp-{action}-{time.time_ns()}-{os.getpid()}.log"
        with (log_dir / name).open("wb") as output:
            with subprocess.Popen(program, env=env, cwd=directory, stdout=output, stderr=output) as child:
                _monitor(child, report if report is not None else {})
            if child.returncode:
                raise RuntimeError(f"NNCP exited with code {child.returncode}. Check {log_dir / name}")
        return dest.read_bytes(), name


def encode(values, symbols, profile, spec, report):
    if values.dtype != np.dtype("<u2") or int(values.max()) >= symbols:
        raise ValueError("Expected in-range 16-bit IDs for NNCP")
    raw = values.astype(">u2").tobytes()
    info = dict(profile=profile, symbols=symbols, signature=binary_signature(),
                raw_bytes=len(raw), sha256=sha256(raw).hexdigest())
    start = time.perf_counter()
    data, log = run(raw, "c", command(profile, symbols), report)
    info["coded_sha256"] = sha256(data).hexdigest()
    spec["online"] = info
    report["online_seconds"] = time.perf_counter() - start
    report["online_log"] = log
    report["online_params"] = parameters(profile, symbols)
    report["online_tokens"] = len(values)
    return data


def decode(payload, spec, report):
    info = spec["online"]
    if sha256(payload).hexdigest() != info["coded_sha256"]:
        raise ValueError("Damaged online payload")
    if binary_signature() != info["signature"]:
        raise ValueError("Use matching NNCP binaries and GPU")
    start = time.perf_counter()
    raw, log = run(payload, "d", report=report)
    report["online_seconds"] = time.perf_counter() - start
    report["online_log"] = log
    report["online_params"] = parameters(info["profile"], info["symbols"])
    report["online_tokens"] = len(raw)//2
    if len(raw) != info["raw_bytes"] or sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("NNCP did not restore the same symbols")
    return np.frombuffer(raw, dtype=">u2").astype("<u2")
