"""Pack the source distribution or a standalone decoder, without corpus text.

Names are selected from a fixed set of patterns. Temporary files, corpus files,
checkpoints, traces, API configuration and logs never enter these packages.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import lzma
from pathlib import Path
import posixpath
import re
import struct
import subprocess
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
DIRECT = (
    "bridge_codec.py", "bridge_text.cpp", "bridge_text.py", "codec.py",
    "context_table.py", "corpus.py", "separator_probe.py", "tokenizer.py", "character_samples.py",
    "online_payload.py", "dense/__init__.py", "dense/adaptive.py", "dense/compact.py",
    "dense/ordering.py", "dense/tokens.py", "dense/variants.py", "dense/permutation.py",
    "dense/tree.py", "dense/phrases.py", "dense/quotient.py", "dense/retained.py",
    "dense/context.cpp", "dense/variants.cpp", "dense/stack.py", "dense/stack.cpp","dense/ensemble.py",
    "dense/catalog.cpp", "dense/forms.cpp", "dense/*.hpp", "Makefile",
)
CPU_COMMANDS = """# 直接字符流的 CPU 解码器

在 Linux x86-64 AVX2 上使用 G++ 及 Python 3.11+。安装 NumPy 和 zstandard。
将要解码的直接字符 .brg 文件置于本目录，命名为 input.brg。解码会创建一个全新的输出目录。
没有训练集、词典、预训练模型或编码轨迹。支持 CPU 的 tokens / context 归档和 zstd 基准。

```bash
sha256sum -c SHA256SUMS
python -m pip install numpy zstandard
make -j4 work/build/bridge_text.so work/build/variants.so compact forms \\
  work/build/context work/build/context_plus work/build/context_history \\
  work/build/context_radix work/build/context_fusion work/build/context_cache work/build/context_blend \\
  work/build/context_continuation work/build/context_fields work/build/context_retrieval \\
  work/build/context_score work/build/context_lstm stack-cpu ensemble stack-mlp ensemble-mlp
python bridge_codec.py decode input.brg restored --fast-utf8 --threads 4
```
"""
GPU_COMMANDS = """# 直接字符流的 GPU 解码器

解压后在本目录执行。归档记录 GPU 型号与 NNCP 程序、LibNC 的摘要，需要匹配的 NVIDIA 显卡、
驱动和 cuBLAS。使用 Linux x86-64、AVX2、G++、OpenMP、zlib 以及 Python 3.11 以上。
不读取原文、训练权重或编码时的概率记录。请用 CUDA_VISIBLE_DEVICES 选择正确的显卡。

```bash
sha256sum -c SHA256SUMS
python -m pip install numpy zstandard
make -j4 work/build/bridge_text.so compact forms
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
python bridge_codec.py decode input.brg restored --fast-utf8 --threads 8
```

双模型版需要按归档顺序指定两张显卡。在线模型从固定初始状态开始学习，恢复可能持续数小时。
在新机器上只解码可信来源的归档。复现测试适用的软件版本和全文校验值见交付目录 README.md。
"""
FULL = ("*.py", "*.cpp", "*.cu", "requirements*.txt", "Makefile", "*.sh", "*.md", "dense/*.cpp", "dense/*.c",
        "dense/*.py", "dense/*.hpp", "tests/*.py", "work/README.md", ".gitignore",
        "publication/*.py", "publication/*.md", "publication/*.sh", "publication/SHA256SUMS",
        ".gitattributes", "docs/images/archive-size.png", "docs/images/archive-size-en.png",
        "statistics/*.csv", "statistics/*.md", "dataset/provenance.json",
        "dataset/tokenizer/tokenizer.json", "dataset/tokenizer/vocab.tsv", "runtime/README.md",
        "weights/fixed/code11-h96.json", "weights/fixed/mixed-plan.json")


def source_doc(name, data):
    """The source distribution has no run outputs. Keep their paths as literal text."""
    def display_path(m):
        title, url = m.groups()
        # Keep the source-only tarball small and point omitted assets to the Git checkout.
        path = posixpath.normpath(posixpath.join(posixpath.dirname(name), url))
        if (path in {"dataset/wiki30m.txt.zst", "dataset/articles.tsv",
                     "weights/fixed/code11-h96.safetensors"}
                or path.startswith("runtime/") and path.endswith(".tar.xz")):
            return f"[{title}](https://github.com/pang-cream/neural-text-compression-lab/blob/main/{path})"
        if name=="work/README.md" and not url.startswith(("../","https://")):
            return f"{title}（`{url}`）" if title!=url else f"`{url}`"
        if url.startswith("work/") and url!="work/README.md":
            return f"{title}（`{url}`）"
        return m.group()
    return re.sub(r"\[([^\]\n]+)\]\(([^)\n]+)\)",display_path,data.decode("utf-8")).encode("utf-8")


def collect(mode, release, backend=None):
    paths = {}
    if mode == "gpu":
        if not backend or not backend.startswith("nncp_") or not backend[5:].isalnum():
            raise ValueError("Specify --backend nncp_<name> for the GPU package")
        paths = collect("cpu", release)
        paths.pop("SHA256SUMS")
        # Context coding has already been compiled into this GPU executable.
        # The only native helpers needed at install time are forms, the catalog
        # and UTF-8 restoration. Keep the corresponding headers.
        multi=backend=="nncp_pipe"
        for key in (() if multi else tuple(paths)):
            if ((key.endswith(".hpp") and key not in
                    ("dense/network.hpp","dense/range.hpp","dense/mix.hpp","dense/form_links.hpp"))
                    or key in ("dense/context.cpp","dense/quotient.py","dense/retained.py",
                               "dense/stack.py","dense/stack.cpp","dense/ensemble.py")):
                del paths[key]
        pair=backend=="nncp_duet"
        command=GPU_COMMANDS.replace("export CUDA_VISIBLE_DEVICES=0",
                       "export CUDA_VISIBLE_DEVICES=1,0" if pair else "export CUDA_VISIBLE_DEVICES=0")
        if multi:
            paths["dense/snapshot.py"] = (ROOT / "dense/snapshot.py").read_bytes()
            command=command.replace("compact forms","compact forms stack-cpu stack-mlp").replace(
                "export CUDA_VISIBLE_DEVICES=0","export CUDA_VISIBLE_DEVICES=1,0,2").replace(
                "双模型版需要按归档顺序指定两张显卡。","三模型版按 4090、A5000、A5000 的顺序指定显卡。")
        paths["README.md"] = command.replace("解压后在本目录执行。",f"本包提供 {backend}。解压后在本目录执行。").encode()
        paths["dense/prepare.py"] = (ROOT/"dense/prepare.py").read_bytes()
        if pair or multi:
            paths["dense/duet.py"] = (ROOT/"dense/duet.py").read_bytes()
        runtime = collect("nncp", release)
        for name in (backend, "libnc.so", "libnc_cuda.so", "LICENSE.nncp", "readme.txt", "VERSION"):
            paths["work/build/external/nncp-2024-06-05/"+name] = runtime[name]
    elif mode == "nncp":
        # NNCP and its shared libraries must match the hashes in a GPU archive.
        versions = ROOT / "work/build/releases" / release
        entries = (versions / "SHA256SUMS").read_text().splitlines()
        for line in entries:
            digest, name = line.split()
            if (name not in {"LICENSE.nncp", "readme.txt", "VERSION", "libnc.so", "libnc_cuda.so", "nncp"}
                    and not (name.startswith("nncp_") and name[5:].isalnum())):
                raise ValueError(f"Unexpected runtime file {name}")
            data = (versions / name).read_bytes()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Runtime digest mismatch for {name}")
            paths[name] = data
        if "LICENSE.nncp" not in paths:
            raise ValueError("Missing NNCP license")
    else:
        if mode == "cpu":
            paths["README.md"] = CPU_COMMANDS.encode()
        for pattern in DIRECT if mode == "cpu" else FULL:
            hits = list(ROOT.glob(pattern))
            if not hits:
                raise ValueError(f"Missing {pattern}")
            for f in hits:
                if f.is_symlink() or not f.is_file():
                    raise ValueError(f"Expected a regular file under {ROOT}")
                name=f.relative_to(ROOT).as_posix()
                data=f.read_bytes()
                paths[name] = source_doc(name,data) if mode=="source" and name.endswith(".md") else data
    paths["SHA256SUMS"] = "".join(f"{sha256(paths[k]).hexdigest()}  {k}\n"
                                  for k in sorted(paths)).encode()
    return paths


def encoder_image(data):
    """Check all PT_LOAD contents except the ELF section-table bookkeeping."""
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected an ELF64 little-endian trace encoder")
    offset, = struct.unpack_from("<Q",data,32)
    entry,count = struct.unpack_from("<HH",data,54)
    if entry!=56 or not count or offset+entry*count>len(data):
        raise ValueError("Invalid ELF program header")
    buf=bytearray(data)
    # Debug sections live outside PT_LOAD. Their removal can change the
    # section table's offset, number of entries and string-table index.
    buf[40:48]=bytes(8)
    buf[60:64]=bytes(4)
    pieces=[]
    for i in range(count):
        start=offset+i*entry
        kind,_,loc,_,_,size,_,_=struct.unpack_from("<IIQQQQQQ",data,start)
        if kind==1:
            if loc+size>len(data):
                raise ValueError("Truncated load segment")
            pieces.append((data[start:start+entry],bytes(buf[loc:loc+size])))
    if not pieces:
        raise ValueError("No executable segments")
    return pieces


def public_encoder(files):
    """Strip build-directory debug data on a copy. Never modify decoder files."""
    raw=files["nncp_trace"]
    with TemporaryDirectory() as folder:
        before=Path(folder)/"before"
        after=Path(folder)/"after"
        before.write_bytes(raw)
        subprocess.run(["objcopy","--strip-debug",str(before),str(after)],check=True)
        clean=after.read_bytes()
    if encoder_image(raw)!=encoder_image(clean) or b"/home/" in clean:
        raise ValueError("Debug cleanup failed or affected the loaded program")
    files["nncp_trace"]=clean
    files.pop("SHA256SUMS")
    files["SHA256SUMS"]="".join(f"{sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files)).encode()
    print("nncp_trace",sha256(raw).hexdigest(),"->",sha256(clean).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("cpu","gpu","source","nncp"))
    p.add_argument("output", type=Path)
    p.add_argument("--release", default="20261214")
    p.add_argument("--backend", help="Only include this GPU executable and its runtime")
    p.add_argument("--strip-trace-debug",action="store_true",help="remove local build paths from the encoder copy")
    args = p.parse_args()
    if not args.release.isdecimal() or not args.output.name.endswith(".tar.xz"):
        p.error("Choose a numeric release and a .tar.xz destination")
    contents = collect(args.kind,args.release,args.backend)
    if args.strip_trace_debug:
        if args.kind!="nncp" or "nncp_trace" not in contents:
            p.error("--strip-trace-debug needs an NNCP package containing nncp_trace")
        public_encoder(contents)
    folder = {"cpu":"decoder", "gpu":"gpu-decoder", "source":"bilstm-byte-codec",
              "nncp":"nncp-2024-06-05"}[args.kind]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    buf=BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as archive:
        for name, data in sorted(contents.items()):
            item = tarfile.TarInfo(folder+"/"+name)
            item.size = len(data)
            item.mode = 0o755 if Path(name).name.startswith("nncp") or name.endswith(".sh") else 0o644
            archive.addfile(item, BytesIO(data))
    raw=buf.getvalue()
    options=[lzma.compress(raw,preset=8)]
    if args.kind in ("nncp","gpu"):
        # Executable filters are part of the XZ standard. Keep either filter
        # only after checking that it preserves the exact archive.
        plain={"id":lzma.FILTER_LZMA2,"preset":7|lzma.PRESET_EXTREME}
        options.extend(lzma.compress(raw,filters=f) for f in
                       ([plain],[{"id":lzma.FILTER_X86},plain]))
    smallest=min(options,key=len)
    if lzma.decompress(smallest)!=raw:
        raise RuntimeError("Package compression failed")
    with args.output.open("xb") as out:
        out.write(smallest)
    print(args.output.stat().st_size, sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
