#!/bin/bash
# usage: run-cts.sh <arm-name> <caselist> [HK_PERFTEST value]
set -u
W=$(cd "$(dirname "$0")" && pwd)
C=/home/dante/Projects/aurora/build/mdi-submission/cts/deqp-vk/external/vulkancts/modules/vulkan
export VK_DRIVER_FILES=/home/dante/Projects/aurora/mesa/build/src/asahi/vulkan/asahi_devenv_icd.aarch64.json
export HK_PERFTEST=${3:-}
cd "$C"
./deqp-vk --deqp-caselist-file="$W/$2" --deqp-log-filename="$W/$1.qpa" --deqp-log-images=disable \
    --deqp-log-shader-sources=disable --deqp-visibility=hidden > "$W/$1.log" 2>&1
tail -12 "$W/$1.log"
