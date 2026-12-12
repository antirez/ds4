#!/bin/bash
# Per-kernel decode time, ms/token (gen 40 minus gen 8, 2048 ctx, X10 corpus or repo text).
# usage: prof.sh <label> <ds4-bench binary> [ENV=VAL...]
set -u
label=$1; bin=$2; shift 2
T=$(cd "$(dirname "$0")" && pwd)
out=$T/../prof/$label; mkdir -p "$out"
cd /home/dante/Projects/ds4
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/home/dante/Projects/aurora/mesa/build/src/asahi/vulkan/asahi_devenv_icd.aarch64.json}
export HK_SYSMEM=53687091200 DS4_VK_SHADER_DIR=${DS4_VK_SHADER_DIR:-/home/dante/Projects/ds4/vulkan}
corpus=/run/media/dante/X10/ds4-profiles/2026-11-24-m1-max/m1max-q2/corpus.txt
[[ -r $corpus ]] || corpus=speed-bench/promessi_sposi.txt
for g in 8 40; do
  env "$@" DS4_VK_PROFILE=1 "$bin" --backend vulkan -m gguf/Qwen3.8-Flash-Next-Q2.gguf --prompt-file "$corpus" \
    --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2177 --prefill-chunk 1024 --gen-tokens $g \
    --teacher-forced-decode --power 100 > "$out/g$g.log" 2>&1
done
python3 -I "$T/diffprof.py" "$out/g8.log" "$out/g40.log" 32 | grep -v _wait
