#!/usr/bin/env bash
# Offline by default. The GPU-build step fetches the checksum-pinned upstream tar
# only if a local copy wasn't provided. No experiment is posted to a cloud service.
set -euo pipefail
cd "$(dirname "$0")/.."

action=${1:-help}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
bundle=$(realpath -m "${DELIVERY:-$PWD}")
source_file=${SOURCE_FILE:-work/data/wiki30m-normalized/wiki30m.txt}
pieces=${ARTICLES:-work/data/wiki30m-pieces}
id=${REPRO_NAME:-reproduced}
if [[ ! "$id" =~ ^[a-zA-Z0-9_-]+$ ]]; then echo 'Use a simple run name' >&2; exit 2; fi
archive=work/archives/"$id"
report=work/reports/"$id"
workdir="$PWD/work/build/$id"
stages=work/reports/diagnostics/"$id"
logs=work/logs/benchmark/"$id"
root=work/build/traces/"$id"
wide="$root/wide14"
simple="$root/replay6"
other="$root/replay12"
first_gpu=${GPU_WIDE:-1}
second_gpu=${GPU_SHORT:-0}
third_gpu=${GPU_SKIP:-2}
expected=2d12ba1a3b66309595fbec26ab711be839a2a627c6ebffb150caa8d4efef98fe
common=(--normalized --threads 8 --fast-utf8 --temp-dir work/restored)
direct=(--mode tokens --direct-symbols 4096 --fold han --features 414686651
        --mix-rate 1 --form-span 0 --variant-memory 25 --compact --bit-budget --form-preview --level 9)

check_target() {
    printf '%s  %s\n' "$expected" "$source_file" | sha256sum -c -
}

# Retain the tested archive's exact decoder source and binaries in a private
# build directory. Compiler products are additional files outside its manifest.
use_decoder() {
    local tag=$1 name=decoder
    shift
    if [[ "$tag" == gpu-* ]]; then name=gpu-decoder; fi
    local dir="$workdir/$tag"
    if [[ ! -d "$dir" ]]; then
        mkdir -p "$dir"
        tar -xJf "$bundle/runtime/$tag.tar.xz" -C "$dir"
    fi
    decoder="$dir/$name"
    (cd "$decoder" && sha256sum --quiet -c SHA256SUMS &&
        make -j4 work/build/bridge_text.so compact forms "$@")
}

check_archive() {
    local name=$1
    local item="$bundle/archives/$name.brg"
    local target="$PWD/work/restored/$id-$name"
    if [[ ! -f "$item" ]]; then
        item="$PWD/$archive/$name.brg"
    fi
    if [[ ! -f "$item" ]]; then
        echo "No $name.brg found. First run the matching encoder or set DELIVERY to a full archive bundle." >&2
        exit 1
    fi
    test ! -e "$target"
    # Verify the archive against the dataset-independent report before decoding.
    python - "$bundle/statistics/comparison.csv" "$item" <<'PY'
import csv, hashlib, pathlib, sys
p=pathlib.Path(sys.argv[2])
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    x,=[r for r in csv.DictReader(f) if r["name"]==p.stem]
if hashlib.sha256(p.read_bytes()).hexdigest()!=x["archive_sha256"]:
    raise ValueError("Archive checksum mismatch")
PY
    (cd "$decoder" && env -u BRG_NNCP_DIR python -E -s bridge_codec.py decode \
        "$item" "$target" --fast-utf8 --threads 8)
    printf '%s  %s\n' "$expected" "$target/wiki30m.txt" | sha256sum -c -
    if [[ -f "$source_file" ]]; then cmp "$source_file" "$target/wiki30m.txt"; fi
}

stage_benchmark() {
    local name=$1
    shift
    local pending="$stages/$name.pending.json"
    test ! -e "$report/$name.json"
    python -u bridge_bench.py "$source_file" "$archive/$name.brg" "$pending" \
        "${common[@]}" "${direct[@]}" --encode-only "$@"
    python -u bridge_bench.py "$source_file" "$archive/$name.brg" "$report/$name.json" \
        "${common[@]}" --form-preview --resume-encoding "$pending" --decoder "$decoder" "${extra[@]}"
}

load_encoders() {
    export BRG_NNCP_DIR="$workdir/encoder/nncp-2024-06-05"
    (cd "$BRG_NNCP_DIR" && sha256sum --quiet -c SHA256SUMS)
    test -x work/build/replay_score
}

if [[ "$action" == help ]]; then
    echo 'The repository is the default data and runtime location. DELIVERY overrides it.'
    echo 'Rebuild data with inputs. Select baseline, cpu-one, cpu-dual, cpu-six.'
    echo 'For single-GPU encoding, run gpu-build, train-short, then gpu-single.'
    echo 'For archives matching comparison.csv use decode-zstd, decode-dual, decode-six or decode-single.'
    echo 'The experimental triple-GPU commands require unpublished artifacts.'
    exit 0
fi
mkdir -p "$report" "$archive" "$stages" "$workdir" "$logs" work/restored
extra=()
case "$action" in
inputs)
    python -m publication.inputs "$bundle/dataset" --target "$source_file" --pieces "$pieces"
    ;;
baseline)
    check_target
    use_decoder cpu-dual
    python bridge_bench.py "$source_file" "$archive/r2-zstd-22.brg" "$report/r2-zstd-22.json" \
        "${common[@]}" --mode zstd --level 22 --repeats 3 --decoder "$decoder"
    ;;
cpu-one|cpu-dual|cpu-six)
    check_target
    test -d "$pieces"
    make -j4 work/build/bridge_text.so compact forms
    settings=(--payload-codec context --order-policy skip --mixer lstm --form-rate 4 --articles "$pieces")
    if [[ "$action" == cpu-one ]]; then
        make -j4 work/build/context_lstm
        use_decoder cpu-dual work/build/context_lstm
        stage_benchmark r2-lstm12-m29 "${settings[@]}" --form-split 85 --form-version 3 --mix-memory 29
    elif [[ "$action" == cpu-dual ]]; then
        make -j4 stack-cpu
        use_decoder cpu-dual stack-cpu
        stage_benchmark r2-stack-lstm12-m29 "${settings[@]}" --form-split 85 --form-version 3 --mix-memory 29 --stack-policy cluster
    else
        export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE
        make -j4 route ensemble-mlp
        use_decoder cpu-six ensemble-mlp
        stage_benchmark r2-grove-lstm12-m28 "${settings[@]}" --mix-memory 28 --stack-policy cluster \
            --extra-policy pairing --extra-policy topic --extra-policy history --extra-policy divergence \
            --lexical-mlp --article-order trigram --form-split 89 --form-version 4
    fi
    ;;
gpu-build)
    # Only upstream arith.o is needed for the CPU-side trace replay tool.
    # Never build inside a released runtime.
    unset BRG_NNCP_DIR
    if [[ -n "${NNCP_TARBALL:-}" ]]; then
        python setup_nncp.py --arith-only --tar "$NNCP_TARBALL"
    else
        python setup_nncp.py --arith-only
    fi
    make -j4 work/build/bridge_text.so compact forms stack-mlp work/build/replay_score
    mkdir -p "$workdir/encoder"
    if [[ ! -e "$workdir/encoder/nncp-2024-06-05" ]]; then
        tar -xJf "$bundle/runtime/nncp-encoder.tar.xz" -C "$workdir/encoder"
    fi
    load_encoders
    ;;
train-wide|train-short|train-skip)
    check_target
    test -d "$pieces"
    load_encoders
    case "$action" in
    train-wide)  gpu=$first_gpu; trace=$wide; profile=wide14; policy=cluster ;;
    train-short) gpu=$second_gpu; trace=$simple; profile=replay6; policy=cluster ;;
    train-skip)  gpu=$third_gpu; trace=$other; profile=replay12; policy=skip ;;
    esac
    CUDA_VISIBLE_DEVICES="$gpu" python -u -m dense.prepare "$source_file" "$trace" \
        --originals "$pieces" --fold han --order-policy "$policy" --symbols 4096 \
        --profile "$profile" 2>&1 | tee "$logs/$profile.log"
    python -m dense.training_report "$trace" "$report/training/$profile.json"
    ;;
gpu-single|gpu-triple)
    check_target
    load_encoders
    if [[ "$action" == gpu-single ]]; then
        export CUDA_VISIBLE_DEVICES="$second_gpu"
        use_decoder gpu-single
        test -f "$simple/complete.json"
        stage_benchmark r2-single-replay6-score --payload-codec nncp --online-profile replay6 \
            --use-trace "$simple" --mixer score --order-policy cluster --mix-memory 30 --form-version 5 \
            --form-split 90 --form-rate 3
    else
        export CUDA_VISIBLE_DEVICES="$first_gpu,$second_gpu,$third_gpu"
        use_decoder gpu-triple stack-mlp
        for t in "$wide" "$simple" "$other"; do test -f "$t/complete.json"; done
        if [[ ${SAVE_MODELS:-0} == 1 ]]; then extra=(--save-models "work/weights/$id/r2-triple-stack"); fi
        stage_benchmark r2-triple-stack --payload-codec nncp --online-profile wide14 --use-trace "$wide" \
            --peer-trace "$simple" --stack-trace "$other" --primary-percent 82 --mixer score \
            --order-policy cluster --stack-policy skip --mix-memory 29 --form-version 4 \
            --form-split 89 --form-rate 4 --lexical-mlp
    fi
    ;;
decode-zstd)   use_decoder cpu-dual; check_archive r2-zstd-22 ;;
decode-dual)   use_decoder cpu-dual stack-cpu; check_archive r2-stack-lstm12-m29 ;;
decode-six)
    export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE
    use_decoder cpu-six ensemble-mlp
    check_archive r2-grove-lstm12-m28
    ;;
decode-single)
    export CUDA_VISIBLE_DEVICES="$second_gpu"
    use_decoder gpu-single
    check_archive r2-single-replay6-score
    ;;
decode-triple)
    export CUDA_VISIBLE_DEVICES="$first_gpu,$second_gpu,$third_gpu"
    use_decoder gpu-triple stack-mlp
    check_archive r2-triple-stack
    ;;
*) echo "Unknown action $action. Run $0 help" >&2; exit 2 ;;
esac
