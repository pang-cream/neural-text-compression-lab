#!/usr/bin/env bash
set -euo pipefail

source_dir=$(realpath "${1:?Usage: sweep.sh SOURCE OUTPUT_DIR}")
out=$(realpath -m "${2:?Usage: sweep.sh SOURCE OUTPUT_DIR}")
python_bin=${PYTHON_BIN:-python}
steps=${STEPS:-4000}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
weights="$out/weights/parameter-sweep"
logs="$out/logs/train/parameter-sweep"
reports="$out/reports/parameter-sweep"
mkdir -p "$weights" "$logs" "$reports"
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
tracking=(--swanlab "${BILSTM_TRACKING:-disabled}" --project "${BILSTM_PROJECT:-bilstm-byte-codec}")
if [[ -n ${BILSTM_WORKSPACE:-} ]]; then
  tracking+=(--workspace "$BILSTM_WORKSPACE")
fi

run_train() {
  local name=$1 block=$2 hidden=$3 batch=$4 count=$5 amp=$6 head=$7
  CUDA_VISIBLE_DEVICES=${TRAIN_GPUS:-0,2} "$python_bin" -m torch.distributed.run \
    --standalone --nproc-per-node=2 train.py "$source_dir" "$weights/$name.pt" \
    --block "$block" --hidden "$hidden" --batch "$batch" --steps "$count" \
    --amp "$amp" --head "$head" --log-every 500 "${tracking[@]}" --name "bilstm-sweep-$name-train" \
    > "$logs/$name.train.log" 2>&1
  cat "$logs/$name.train.log"
}

run_bench() {
  local checkpoint=$1 name=$2 dtype=$3 batch=$4 mode=$5
  CUDA_VISIBLE_DEVICES=${INFER_GPU:-1} "$python_bin" benchmark.py \
    "$source_dir" --checkpoint "$weights/$checkpoint.pt" --mode "$mode" --device cuda \
    --dtype "$dtype" --batch "$batch" --output "$reports/$name.json" --samples "${SAMPLES:-0}" \
    "${tracking[@]}" --name "bilstm-sweep-$name-roundtrip"
}

for config in 'l64-h64-b128 64 64 128' 'l32-h64-b256 32 64 256' \
              'l128-h64-b64 128 64 64' 'l64-h32-b128 64 32 128' \
              'l64-h128-b128 64 128 128' 'l64-h64-b256 64 64 256'; do
  read -r name block hidden batch <<< "$config"
  count=$((steps * 8192 / (block * batch)))
  run_train "$name" "$block" "$hidden" "$batch" "$count" fp16 byte
  run_bench "$name" "$name-fp16-d256" fp16 256 xor
done

base=l64-h64-b128
run_bench "$base" "$base-fp32-d256" fp32 256 xor
run_bench "$base" "$base-bf16-d256" bf16 256 xor
run_bench "$base" "$base-fp16-d64" fp16 64 xor
run_bench "$base" "$base-fp16-d1024" fp16 1024 xor
run_bench "$base" "$base-final" fp16 256 all
