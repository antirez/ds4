#!/bin/sh
set -e

GLM_UNSLOTH_REPO="unsloth/GLM-5.2-GGUF"
GLM_ANTIREZ_REPO="antirez/GLM-5.2-GGUF"
GLM53_REPO="antirez/glm-5.3-flash-gguf"
GLM53_FULL_REPO="antirez/glm-5.3-gguf"
QWEN38_REPO="antirez/qwen3.8-flash-next-gguf"
QWEN38_MMPROJ_REPO="ggml-org/Qwen3.8-Flash-Next-GGUF"
QWEN4_35B_REPO="antirez/qwen4-35b-a3b-gguf"
M5_NANO_REPO="antirez/mistral-5-nano-gguf"
M5_FLASH_REPO="antirez/mistral-5-flash-gguf"
REPO="antirez/deepseek-v4-gguf"
DS41_REPO="antirez/deepseek-v4.1-flash-gguf"
DS41_Q2_FILE="DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf"
DS41_Q4_FILE="DeepSeek-V4.1-Flash-Q4.gguf"
DS41_MXFP4_BASE="DeepSeek-V4.1-Flash-1214-MXFP4-experts"
DS41_VISION_FILE="DeepSeek-V4.1-Flash-1214-Vision.gguf"
DS41_VISION_1017_FILE="DeepSeek-V4.1-Flash-1017-Vision.gguf"
DS41_VISION_ORIGINAL_FILE="DeepSeek-V4.1-Flash-Vision.gguf"
DS4F_Q2_FILE="DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf"
DS4F_Q4_FILE="DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731.gguf"
DS4F_MXFP4_FILE="DeepSeek-V4-Flash-MXFP4Experts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-mxfp4-0731.gguf"
DS4F_Q2_Q4_FILE="DeepSeek-V4-Flash-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-fixed-0731.gguf"
PRO_Q2_IMATRIX_FILE="DeepSeek-V4-Pro-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-Instruct-imatrix-0813.gguf"
PRO_Q4_LAYERS00_30_FILE="DeepSeek-V4-Pro-Q4K-Layers00-30.gguf"
PRO_Q4_LAYERS31_OUTPUT_FILE="DeepSeek-V4-Pro-Q4K-Layers-31-output.gguf"
DS4F_DSPARK_FILE="DeepSeek-V4-Flash-DSpark-support-0731.gguf"
DS4F_VISION_Q2_FILE="DeepSeek-V4-Flash-Vision-Exp-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8.gguf"
DS4F_VISION_Q2_Q4_FILE="DeepSeek-V4-Flash-Vision-Exp-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8.gguf"
DS4F_VISION_MXFP4_FILE="DeepSeek-V4-Flash-Vision-Exp-MXFP4Experts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out.gguf"
DS4F_VISION_ENCODER_FILE="DeepSeek-V4-Flash-Vision-Encoder.gguf"
DS4F_VISION_DSPARK_FILE="DeepSeek-V4-Flash-Vision-Exp-DSpark-support.gguf"
GLM_UNSLOTH_Q4_REMOTE_BASE="UD-Q4_K_XL/GLM-5.2-UD-Q4_K_XL"
GLM_UNSLOTH_Q4_LOCAL_BASE="GLM-5.2-UD-Q4_K_XL"
GLM_UNSLOTH_Q4_FIRST_FILE="$GLM_UNSLOTH_Q4_LOCAL_BASE-00001-of-00011.gguf"
GLM_ANTIREZ_IQ2XXS_FILE="GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf"
GLM_ANTIREZ_Q2_FILE="GLM-5.2-UD-Q2_K_RoutedQ2K.gguf"
GLM_ANTIREZ_Q4_FILE="GLM-5.2-UD-Q4_K_RoutedQ4K.gguf"
GLM53_FULL_Q2_FILE="GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf"
GLM53_Q2_FILE="GLM-5.3-Flash-Q2.gguf"
GLM53_Q4_FILE="GLM-5.3-Flash-Q4_K.gguf"
GLM53_FP8_FILE="GLM-5.3-Flash-FP8.gguf"
GLM53_VISION_FILE="GLM-5.3-Flash-Vision-Encoder.gguf"
QWEN38_Q4_FILE="Qwen3.8-Flash-Next-Q4.gguf"
QWEN38_Q2_FILE="Qwen3.8-Flash-Next-Q2.gguf"
QWEN38_VISION_FILE="mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"
QWEN4_35B_Q4_FILE="Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
QWEN4_35B_BF16_FILE="Qwen4-35B-A3B-BF16.gguf"

M5_NANO_BEST_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf"
M5_NANO_BALANCED_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf"
M5_NANO_COMPACT_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf"
M5_NANO_SMALLEST_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf"
M5_FLASH_BEST_FILE="NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf"
M5_FLASH_BALANCED_FILE="NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf"
M5_FLASH_SMALLEST_FILE="NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf"

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT_DIR=${DS4_GGUF_DIR:-"$ROOT/gguf"}
case "$OUT_DIR" in
    /*) ;;
    *) OUT_DIR="$ROOT/$OUT_DIR" ;;
esac
TOKEN=${HF_TOKEN:-}

# Use the same advice in the guide and when selecting a file.
mistral5_choice() {
    case "$1" in
        mistral5-nano-best)
            MODEL_FILE=$M5_NANO_BEST_FILE
            size=54.49
            advice="Start here with 128 GB of RAM. Keeping both expert
       matrices in Mistral's MXFP4 format gave the best Nano results."
            ;;
        mistral5-nano-balanced)
            MODEL_FILE=$M5_NANO_BALANCED_FILE
            size=45.66
            advice="My pick for a 64 GB Mac. Keeping MXFP4 for the up
       projection and using Q2_K for down saves almost 9 GiB with little
       loss in quality."
            ;;
        mistral5-nano-compact)
            MODEL_FILE=$M5_NANO_COMPACT_FILE
            size=36.82
            advice="If balanced leaves too little room for context, Q2_K
       on both matrices saves another 9 GiB. We saw a bigger loss on code."
            ;;
        mistral5-nano-smallest)
            MODEL_FILE=$M5_NANO_SMALLEST_FILE
            size=33.76
            advice="Use this if the last 3 GiB matter. IQ2_XXS up and
       Q2_K down scored slightly worse than compact."
            ;;
        mistral5-flash-best)
            MODEL_FILE=$M5_FLASH_BEST_FILE
            size=226.32
            advice="Keep both expert matrices in MXFP4 for the best
       Flash quality if you can afford the disk space and extra SSD reads."
            ;;
        mistral5-flash-balanced)
            MODEL_FILE=$M5_FLASH_BALANCED_FILE
            size=147.41
            advice="Start here for SSD streaming with 128 GB of RAM.
       Calibrated Q2_K saves 79 GiB over best, at some cost to quality,
       especially on code."
            ;;
        mistral5-flash-smallest)
            MODEL_FILE=$M5_FLASH_SMALLEST_FILE
            size=133.75
            advice="Fit more experts in the same RAM. IQ2_XXS up and
       Q2_K down save 14 GiB over balanced with a small further loss in quality."
            ;;
        *) return 1 ;;
    esac
    printf '  ./download_model.sh %s\n       %s GiB. %s\n' "$1" "$size" "$advice"
}

mistral5_guide() {
    cat <<'EOF'
Mistral 5

  Pick one file. Each includes Q8_0 dense weights, BF16 vision and MTP.
  Only the routed experts change. These are file sizes. Leave some RAM
  for the OS, context and working buffers.

  Nano 95B (7B active)
EOF
    for tier in best balanced compact smallest; do
        mistral5_choice "mistral5-nano-$tier"
    done
    echo
    echo "  Flash 422B (24B active)"
    echo "  Even the smallest Flash needs --ssd-streaming on a 128 GB machine."
    for tier in best balanced smallest; do
        mistral5_choice "mistral5-flash-$tier"
    done
    echo
    echo "  See docs/MISTRAL5.md for the quality and speed measurements."
}

usage() {
    cat <<EOF
DwarfStar GGUF downloader

Usage:
  ./download_model.sh ds4f-q2 [--token TOKEN]
  ./download_model.sh ds4f-q2-q4 [--token TOKEN]
  ./download_model.sh ds4f-q4 [--token TOKEN]
  ./download_model.sh ds4f-mxfp4 [--token TOKEN]
  ./download_model.sh ds4f-dspark [--token TOKEN]
  ./download_model.sh ds4f-vision-q2 [--token TOKEN]
  ./download_model.sh ds4f-vision-q2-q4 [--token TOKEN]
  ./download_model.sh ds4f-vision-mxfp4 [--token TOKEN]
  ./download_model.sh ds4f-vision-encoder [--token TOKEN]
  ./download_model.sh ds4f-vision-dspark [--token TOKEN]
  ./download_model.sh ds41f-q2 [--token TOKEN]
  ./download_model.sh ds41f-q4 [--token TOKEN]
  ./download_model.sh ds41f-mxfp4 [--token TOKEN]
  ./download_model.sh ds41f-vision [--token TOKEN]
  ./download_model.sh ds41f-vision-1017 [--token TOKEN]
  ./download_model.sh ds41f-vision-original [--token TOKEN]
  ./download_model.sh pro-q2-imatrix [--token TOKEN]
  ./download_model.sh pro-q4-layers00-30 [--token TOKEN]
  ./download_model.sh pro-q4-layers31-output [--token TOKEN]
  ./download_model.sh pro-q4-split [--token TOKEN]
  ./download_model.sh glm-unsloth-q4 [--token TOKEN]
  ./download_model.sh glm-antirez-iq2xxs [--token TOKEN]
  ./download_model.sh glm-antirez-q2 [--token TOKEN]
  ./download_model.sh glm-antirez-q4 [--token TOKEN]
  ./download_model.sh glm53-full-q2 [--token TOKEN]
  ./download_model.sh glm53-q2 [--token TOKEN]
  ./download_model.sh glm53-q4 [--token TOKEN]
  ./download_model.sh glm53-fp8 [--token TOKEN]
  ./download_model.sh glm53-vision [--token TOKEN]
  ./download_model.sh qwen38-q2 [--token TOKEN]
  ./download_model.sh qwen38-q4k [--token TOKEN]
  ./download_model.sh qwen38-vision [--token TOKEN]
  ./download_model.sh qwen4-35b-q4k [--token TOKEN]
  ./download_model.sh qwen4-35b-bf16 [--token TOKEN]
  ./download_model.sh mistral5           (show the choices without downloading)

Targets:

  ds4f-q2
       2-bit routed experts, about 81 GB on disk.
       Recommended model for 96 and 128 GB RAM machines.

  ds4f-q2-q4
       Mixed Flash quant: mostly q2 routed experts, with the last 6 layers
       using q4 routed experts. About 98 GB on disk. Good for higher
       quality inference for 128 GB MacBooks. Works on DGX Spark but loading
       may struggle compared to ds4f-q2.

  ds4f-q4
       4-bit routed experts, about 153 GB on disk.
       Recommended model for machines with 256 GB RAM or more.

  ds4f-mxfp4
       Native DeepSeek V4 Flash MXFP4 routed experts, about 156 GB on disk.
       Supported by Metal and CUDA; Blackwell uses FP4 tensor cores for batched
       expert work, while CUDA decode keeps Q8 activations.

  ds4f-dspark
       Optional DSpark speculative decoding support GGUF for Flash 0731, about
       6 GB. Enable it with --dspark and --mtp-model when running ds4 or ds4-server.

  ds4f-vision-q2
       DeepSeek V4 Flash Vision Experimental with 2-bit routed experts, about
       81 GiB, plus its vision encoder. Recommended for 96 and 128 GB Macs.

  ds4f-vision-q2-q4
       Mixed Vision Experimental quant with routed experts in layers 37-42 at
       Q4_K and the others at 2 bits, about 91 GiB, plus its vision encoder.

  ds4f-vision-mxfp4
       Native MXFP4 Vision Experimental model, about 145 GiB, plus its vision
       encoder. Intended for CUDA or two 128 GB Macs using tensor parallelism.

  ds4f-vision-encoder
       Standalone Vision Experimental encoder, about 0.9 GiB. Use this when
       the matching language GGUF is already present.

  ds4f-vision-dspark
       Matching DSpark speculative decoding support for Vision Experimental,
       about 5.6 GiB. It is not compatible with the 0731 language checkpoint.

  ds41f-q2
       DeepSeek V4.1 Flash 1214 calibrated Q2, about 341 GiB on disk.
       Main weights occupy 152 GiB. Engram tables stay on disk. Use SSD
       streaming on one 128 GB Mac or DGX Spark, or tensor parallelism on two.

  ds41f-vision
       V4.1 Flash 1214 vision encoder for ds41f-q2 and ds41f-mxfp4.
       Pass it with --vision FILE on Metal. Each encoder is about 0.9 GiB
       and leaves ./ds4flash.gguf alone.

  ds41f-vision-1017
       Vision encoder for the older V4.1 Flash 1017 Q2 and MXFP4 files.

  ds41f-vision-original
       Vision encoder for the original V4.1 Flash release, including ds41f-q4.

  ds41f-q4
       DeepSeek V4.1 Flash calibrated Q4, about 483 GiB on disk. Main weights
       occupy 294 GiB; Engram tables stay on disk. Metal only: use SSD streaming
       on smaller Macs or full residency on a 512 GB Mac. Downloads two parts
       and joins them automatically; allow another 37 GiB of free disk space.

  ds41f-mxfp4
       DeepSeek V4.1 Flash 1214 MXFP4 routed experts, about 467 GiB on disk.
       Downloads and verifies all nine GGUF shards, then restores the original
       page-aligned GGUF for DwarfStar. Retains the shards: allow about 935 GiB
       of disk space for shards plus output. Downloads and merging can resume.

  pro-q2-imatrix
       DeepSeek V4 PRO 0813 q2 imatrix quant, as a single GGUF file. About
       430 GB on disk; intended for 512 GB RAM machines.

  pro-q4-layers00-30
       First half of the DeepSeek V4 PRO Q4 routed-expert quant, layers 0..30.
       Use on the coordinator in a two-Mac-Studio distributed run. About 426 GB.

  pro-q4-layers31-output
       Second half of the DeepSeek V4 PRO Q4 routed-expert quant, layers
       31..output. Use on the worker in a two-Mac-Studio distributed run.
       About 412 GB.

  pro-q4-split
       Downloads both PRO Q4 split files into the download directory. About
       838 GB total. This target does not update ./ds4flash.gguf.

  glm-unsloth-q4
       GLM 5.2 Unsloth UD-Q4_K_XL quant from unsloth/GLM-5.2-GGUF.
       Downloads all 11 shards and links ./ds4flash.gguf to the first shard.

  glm-antirez-iq2xxs
       GLM 5.2 antirez routed IQ2_XXS GGUF from antirez/GLM-5.2-GGUF.
       Includes Q2_K block 78 and is intended for reduced-memory testing.

  glm-antirez-q2
       GLM 5.2 antirez routed Q2_K GGUF from antirez/GLM-5.2-GGUF.
       About 262 GB on disk.

  glm-antirez-q4
       GLM 5.2 antirez routed Q4_K GGUF from antirez/GLM-5.2-GGUF.
       About 434 GB on disk.

  glm53-full-q2
       Full GLM 5.3 routed IQ2_XXS/Q2_K GGUF, about 197 GiB on disk.
       Intended for 256 GB machines or SSD streaming on smaller systems.

  glm53-q2
       GLM 5.3 Flash imatrix Q2 GGUF, about 90 GiB on disk. Intended for
       resident inference on 128 GB Macs.

  glm53-q4
       GLM 5.3 Flash Q4_K GGUF, about 178 GiB on disk. Intended for two-Mac
       tensor parallelism or single-Mac SSD streaming.

  glm53-fp8
       Text-only GLM 5.3 Flash native FP8 GGUF, about 305 GiB on disk. It
       preserves the released weights without requantization. DwarfStar
       inference support for this paired FP8-code/scale format is pending.

  glm53-vision
       GLM 5.3 Flash vision encoder, about 1.1 GB on disk. Load it separately
       with --vision; this target does not update ./ds4flash.gguf.

  qwen38-q2 (alias: qwen38-iq2)
       Qwen3.8-Flash-Next Q2: one 137.10 GiB GGUF. Main/MTP weights
       occupy 41.73 GiB; original BF16 n-grams stay on disk.
       Imatrix IQ2_XXS gate/up and Q2_K down experts (640 logical inputs,
       padded to 768 on disk), with higher-precision dense/control tensors.
       Smaller option for 64 GB Macs: start with --ctx 8192 and
       --prefill-chunk 1024. Context buffers need additional RAM.
       Keep the file on a local SSD. Add --mtp for speculation.

  qwen38-q4k
       Qwen3.8-Flash-Next Q4: one 165.11 GiB GGUF. Main/MTP weights
       occupy 69.74 GiB; original BF16 n-grams stay on disk.
       Imatrix Q4_K gate/up and MXFP4 down routed experts. Fits 128 GB
       Macs with room for context buffers. Add --mtp for speculation.

  qwen38-vision
       Qwen3.8-Flash-Next vision encoder, about 0.6 GB on disk. Load it
       with --vision; this target does not update ./ds4flash.gguf.

  qwen4-35b-q4k
       Qwen4-35B-A3B with Q4_K routed experts, 61.70 GiB. Includes the BF16
       vision encoder, MTP and the n-gram table, which can stay on SSD.

  qwen4-35b-bf16
       Unquantized Qwen4-35B-A3B, 105.91 GiB. Includes the same BF16 vision
       encoder, MTP and the 38.15 GiB n-gram table, which can stay on SSD.

$(mistral5_guide)

Options:
  --token TOKEN  Hugging Face token. Otherwise HF_TOKEN or the local HF token
                 cache is used if present.

Environment:
  DS4_GGUF_DIR   Directory used for downloaded GGUF files.
                 Default: ./gguf

After main-model downloads the script updates:
  ./ds4flash.gguf -> <download directory>/<selected model>

Then the default commands work:
  ./ds4 -p "Hello"
  ./ds4-server --ctx 100000

Qwen3.8 and Qwen4 include n-grams and MTP. Add --mtp to enable speculation.
  ./ds4 --mtp

After downloading DSpark support, enable it explicitly:
  ./ds4 --dspark --mtp-model <download directory>/$DS4F_DSPARK_FILE

PRO, V4.1, GLM, Qwen and Mistral files use the official Hugging Face CLI.
You can pass --token TOKEN after any download target.
EOF
}

if [ $# -eq 0 ]; then
    usage
    exit 1
fi

MODEL=$1
shift
MODEL_FILES=
LINK_MODEL=1
FORCE_HF_DOWNLOAD=0
FLATTEN_DOWNLOADS=0

case "$MODEL" in
    ds4f-q2) MODEL_FILE=$DS4F_Q2_FILE ;;
    ds4f-q2-q4) MODEL_FILE=$DS4F_Q2_Q4_FILE ;;
    ds4f-q4) MODEL_FILE=$DS4F_Q4_FILE ;;
    ds4f-mxfp4) MODEL_FILE=$DS4F_MXFP4_FILE; FORCE_HF_DOWNLOAD=1 ;;
    ds4f-dspark) MODEL_FILE=$DS4F_DSPARK_FILE; LINK_MODEL=0 ;;
    ds4f-vision-q2)
        MODEL_FILE=$DS4F_VISION_Q2_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        FORCE_HF_DOWNLOAD=1
        ;;
    ds4f-vision-q2-q4)
        MODEL_FILE=$DS4F_VISION_Q2_Q4_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        FORCE_HF_DOWNLOAD=1
        ;;
    ds4f-vision-mxfp4)
        MODEL_FILE=$DS4F_VISION_MXFP4_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        FORCE_HF_DOWNLOAD=1
        ;;
    ds4f-vision-encoder)
        MODEL_FILE=$DS4F_VISION_ENCODER_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    ds4f-vision-dspark)
        MODEL_FILE=$DS4F_VISION_DSPARK_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    ds41f-q2)
        REPO=$DS41_REPO
        MODEL_FILE=$DS41_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ds41f-q4)
        REPO=$DS41_REPO
        MODEL_FILE=$DS41_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ds41f-mxfp4)
        REPO=$DS41_REPO
        MODEL_FILE="$DS41_MXFP4_BASE.gguf"
        for part in 00001 00002 00003 00004 00005 00006 00007 00008 00009; do
            MODEL_FILES="$MODEL_FILES $DS41_MXFP4_BASE-${part}-of-00009.gguf"
        done
        FORCE_HF_DOWNLOAD=1
        ;;
    ds41f-vision|ds41f-vision-1017|ds41f-vision-original)
        REPO=$DS41_REPO
        case "$MODEL" in
            ds41f-vision)          MODEL_FILE=$DS41_VISION_FILE ;;
            ds41f-vision-1017)     MODEL_FILE=$DS41_VISION_1017_FILE ;;
            ds41f-vision-original) MODEL_FILE=$DS41_VISION_ORIGINAL_FILE ;;
        esac
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    pro-q2-imatrix) MODEL_FILE=$PRO_Q2_IMATRIX_FILE ;;
    pro-q4-layers00-30) MODEL_FILE=$PRO_Q4_LAYERS00_30_FILE; LINK_MODEL=0 ;;
    pro-q4-layers31-output) MODEL_FILE=$PRO_Q4_LAYERS31_OUTPUT_FILE; LINK_MODEL=0 ;;
    pro-q4-split)
        MODEL_FILES="$PRO_Q4_LAYERS00_30_FILE $PRO_Q4_LAYERS31_OUTPUT_FILE"
        LINK_MODEL=0
        ;;
    glm-unsloth-q4)
        REPO=$GLM_UNSLOTH_REPO
        MODEL_FILE=$GLM_UNSLOTH_Q4_FIRST_FILE
        MODEL_FILES=
        for part in 00001 00002 00003 00004 00005 00006 00007 00008 00009 00010 00011; do
            MODEL_FILES="$MODEL_FILES $GLM_UNSLOTH_Q4_REMOTE_BASE-${part}-of-00011.gguf"
        done
        FORCE_HF_DOWNLOAD=1
        FLATTEN_DOWNLOADS=1
        ;;
    glm-antirez-q2)
        REPO=$GLM_ANTIREZ_REPO
        MODEL_FILE=$GLM_ANTIREZ_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm-antirez-iq2xxs)
        REPO=$GLM_ANTIREZ_REPO
        MODEL_FILE=$GLM_ANTIREZ_IQ2XXS_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm-antirez-q4)
        REPO=$GLM_ANTIREZ_REPO
        MODEL_FILE=$GLM_ANTIREZ_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-full-q2)
        REPO=$GLM53_FULL_REPO
        MODEL_FILE=$GLM53_FULL_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-q2)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-q4)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-fp8)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_FP8_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    glm53-vision)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_VISION_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    qwen38-q2|qwen38-iq2)
        REPO=$QWEN38_REPO
        MODEL_FILE=$QWEN38_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    qwen38-q4k)
        REPO=$QWEN38_REPO
        MODEL_FILE=$QWEN38_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    qwen38-vision)
        REPO=$QWEN38_MMPROJ_REPO
        MODEL_FILE=$QWEN38_VISION_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    qwen4-35b-q4k)
        REPO=$QWEN4_35B_REPO
        MODEL_FILE=$QWEN4_35B_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    qwen4-35b-bf16)
        REPO=$QWEN4_35B_REPO
        MODEL_FILE=$QWEN4_35B_BF16_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    mistral5)
        mistral5_guide
        exit 0
        ;;
    mistral5-*)
        if ! mistral5_choice "$MODEL"; then
            echo "Unknown model: $MODEL" >&2
            mistral5_guide >&2
            exit 1
        fi
        case "$MODEL" in
            mistral5-nano-*)  REPO=$M5_NANO_REPO ;;
            mistral5-flash-*) REPO=$M5_FLASH_REPO ;;
        esac
        FORCE_HF_DOWNLOAD=1
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "Unknown model: $MODEL" >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --token)
            shift
            if [ $# -eq 0 ]; then
                echo "Missing value after --token" >&2
                exit 1
            fi
            TOKEN=$1
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

if [ -z "$TOKEN" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
    TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi

needs_hf_download() {
    if [ "${FORCE_HF_DOWNLOAD:-0}" -eq 1 ]; then
        return 0
    fi
    case "$1" in
        "$PRO_Q2_IMATRIX_FILE"|"$PRO_Q4_LAYERS00_30_FILE"|"$PRO_Q4_LAYERS31_OUTPUT_FILE")
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

find_hf_command() {
    if command -v hf >/dev/null 2>&1; then
        printf '%s\n' hf
        return 0
    fi
    for dir in "$HOME"/Library/Python/*/bin "$HOME"/.local/bin; do
        if [ -x "$dir/hf" ]; then
            printf '%s\n' "$dir/hf"
            return 0
        fi
    done
    return 1
}

local_download_name() {
    if [ "${FLATTEN_DOWNLOADS:-0}" -eq 1 ]; then
        basename "$1"
    else
        printf '%s\n' "$1"
    fi
}

artifact_identity() {
    case "$1" in
        "$QWEN38_Q2_FILE")
            expected_bytes=147207127040
            expected_sha=b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9
            ;;
        "$QWEN38_Q4_FILE")
            expected_bytes=177280286720
            expected_sha=680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a
            ;;
        "$QWEN4_35B_Q4_FILE")
            expected_bytes=66253568128
            expected_sha=9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956
            text_bytes=65350746112
            text_sha=53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3
            ;;
        "$QWEN4_35B_BF16_FILE")
            expected_bytes=113716312192
            expected_sha=deff0ff86733e9eb9e30b289eb2a499733318d1aed88dd5a696f495584d7ded6
            text_bytes=112813490176
            text_sha=7a56f6d18788f3a02e300ad8ab256e0f3823c139ce8b9acffb407cfdef0fcac7
            ;;
        "$M5_NANO_BEST_FILE")
            expected_bytes=58510837120
            expected_sha=e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b
            ;;
        "$M5_NANO_BALANCED_FILE")
            expected_bytes=49023321472
            expected_sha=e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a
            ;;
        "$M5_NANO_COMPACT_FILE")
            expected_bytes=39535805824
            expected_sha=24db6b0a66070b27be69cdd73a6a8604e86de53a7bc2af3f26129d45223ba2b2
            ;;
        "$M5_NANO_SMALLEST_FILE")
            expected_bytes=36251665792
            expected_sha=9c5a7cecf1d1e9fa289a086d7d9408991cb4bfe457b981a2d6983582dfe2d6cb
            ;;
        "$M5_FLASH_BEST_FILE")
            expected_bytes=243008308608
            expected_sha=2014790432c82d61df1ee5089be0dfc91ac8685097d6c4e8cdfa54726241b519
            ;;
        "$M5_FLASH_BALANCED_FILE")
            expected_bytes=158274979200
            expected_sha=83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470
            ;;
        "$M5_FLASH_SMALLEST_FILE")
            expected_bytes=143609595264
            expected_sha=82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6
            ;;
        "$DS41_Q2_FILE")
            expected_bytes=365713686528
            expected_sha=72090daaef7e4337a7a2800cb9cc5a4293feadac97215a7bae8746ee4bc474c9
            ;;
        "$DS41_Q4_FILE")
            expected_bytes=518596067328
            expected_sha=a5e2e2c3ada4b2e98d9f9e4b50f6d9c2a12c2c96f5da165c07e13aff9264984e
            ;;
        "$DS41_Q4_FILE.part1")
            expected_bytes=480000000000
            expected_sha=6442b1f9224079662c02003c0ef9ef6be6e2aff509510f681dab9e6cc41df246
            ;;
        "$DS41_Q4_FILE.part2")
            expected_bytes=38596067328
            expected_sha=7c3e10646c918eeaffbc39305a75ec96117450262c61454ff194cef00d7617f0
            ;;
        "$DS41_MXFP4_BASE.gguf")
            expected_bytes=501609136128
            expected_sha=07a977bdf3306897096716567312682c7fa89a4592b65e292c78a4dce2b08a0e
            ;;
        "$DS41_MXFP4_BASE-00001-of-00009.gguf")
            expected_bytes=49353784352
            expected_sha=1eefdc99f71994d1b45ac300e8e882aa026fb01bf74d0964ff4e5c0248d258e1
            ;;
        "$DS41_MXFP4_BASE-00002-of-00009.gguf")
            expected_bytes=49412635712
            expected_sha=e10d4e1e250d4f23f07b4b6d36b487221fcc7409aa7d3a41b270574b305484f3
            ;;
        "$DS41_MXFP4_BASE-00003-of-00009.gguf")
            expected_bytes=49582960352
            expected_sha=e29843ae187d056d4e179b0d9eb8c6dfb6a5727c3e4d7d99adb15d61a5954dd1
            ;;
        "$DS41_MXFP4_BASE-00004-of-00009.gguf")
            expected_bytes=49418206432
            expected_sha=33e779414347972c43cd6cc898e3394ff983d9453ade279cd0281a4c6783a64b
            ;;
        "$DS41_MXFP4_BASE-00005-of-00009.gguf")
            expected_bytes=49412829632
            expected_sha=322d2b98d3a46cf022bcff4da4e54bfec751d7ccd51e6366504020aeedacbeba
            ;;
        "$DS41_MXFP4_BASE-00006-of-00009.gguf")
            expected_bytes=49257603776
            expected_sha=e9085d165311df587d975c5494cf1fd8c03259a80ffefd8b4d068babc0563f29
            ;;
        "$DS41_MXFP4_BASE-00007-of-00009.gguf")
            expected_bytes=2406482112
            expected_sha=3b31c3b5537efcb02e5f54d3bd509a8adef25f2fad9e17ae6d4c57a7aca4cc06
            ;;
        "$DS41_MXFP4_BASE-00008-of-00009.gguf")
            expected_bytes=101377628544
            expected_sha=e239ba18b632586f592f41509d9e0ae2714481d08b54a9192fb64857dc72f622
            ;;
        "$DS41_MXFP4_BASE-00009-of-00009.gguf")
            expected_bytes=101380404256
            expected_sha=80f47e952b96c8e62f8c7baeac35f292fc1c506a4775d259c82ec2e6b43c03c5
            ;;
        "$DS41_VISION_FILE")
            expected_bytes=970555552
            expected_sha=3e31d657b6c4a45ecabc46a836abaaa32b8ef0700e6d467f3f5de04ffe968ee8
            ;;
        "$DS41_VISION_1017_FILE")
            expected_bytes=970555552
            expected_sha=861f1097e8686111fa23dc4a6bf139fd0c4cc114db2f1b4090a267f7683c0dbf
            ;;
        "$DS41_VISION_ORIGINAL_FILE")
            expected_bytes=970555552
            expected_sha=cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15
            ;;
        *) return 1 ;;
    esac
}

verify_download() {
    artifact_identity "$1" || return 0
    if [ "$(wc -c < "$2")" -ne "$expected_bytes" ]; then
        echo "Incorrect file size: $2. Move the incomplete file aside and retry." >&2
        exit 1
    fi
    echo "Verifying SHA-256: $2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual_sha=$(sha256sum < "$2")
    else
        actual_sha=$(shasum -a 256 < "$2")
    fi
    actual_sha=${actual_sha%% *}
    if [ "$actual_sha" != "$expected_sha" ]; then
        echo "Checksum mismatch: $2. The file was not accepted." >&2
        exit 1
    fi
}

# The old Qwen4 GGUF is an exact prefix of the current one. Verify the
# prefix and the proposed result before appending anything to a working model.
upgrade_qwen4() {
    HF_TOKEN="$TOKEN" python3 - "$out" "$url" "$text_bytes" "$text_sha" "$expected_bytes" "$expected_sha" <<'PY'
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

path, url, boundary, old_sha, total, new_sha = sys.argv[1:]
path, boundary, total = Path(path), int(boundary), int(total)
chunk = 8 << 20
with path.open("r+b") as model:
    fcntl.flock(model, fcntl.LOCK_EX)
    st = os.fstat(model.fileno())
    if not boundary <= st.st_size <= total:
        sys.exit(f"Incorrect file size: {path}")
    print(f"Verifying SHA-256: {path}", flush=True)
    digest = hashlib.sha256()
    while model.tell() < boundary:
        data = model.read(min(chunk, boundary - model.tell()))
        if not data:
            sys.exit(f"Unexpected end of file: {path}")
        digest.update(data)
    if digest.hexdigest() != old_sha:
        sys.exit(f"Checksum mismatch: {path}. The file was not changed.")
    if st.st_size == total:  # Another downloader finished while we waited.
        for data in iter(lambda: model.read(chunk), b""):
            digest.update(data)
        if digest.hexdigest() != new_sha:
            sys.exit(f"Checksum mismatch: {path}")
        sys.exit(0)
    if path.is_symlink() or st.st_nlink != 1:
        sys.exit(f"Cannot append to a linked model. Make a private copy of {path} first.")

    print("Downloading just the Qwen4 vision encoder", flush=True)
    with tempfile.TemporaryFile(dir=path.parent) as tail:
        cmd = ["curl", "-fL", "--retry", "3", "--range", f"{boundary}-{total-1}",
               "--max-filesize", str(total - boundary)]
        header = None
        token = os.environ.pop("HF_TOKEN", "")
        if token:
            cmd += ["-H", "@-"]
            header = f"Authorization: Bearer {token}\n".encode()
        if subprocess.run(cmd + [url], input=header, stdout=tail).returncode:
            sys.exit("Could not fetch the vision encoder. The model was not changed.")
        if tail.tell() != total - boundary:
            sys.exit("Incorrect vision encoder size. The model was not changed.")
        tail.seek(0)
        for data in iter(lambda: tail.read(chunk), b""):
            digest.update(data)
            # A previous append may have been interrupted. Keep only a
            # matching partial encoder, never overwrite unrelated bytes.
            if not data.startswith(model.read(len(data))):
                sys.exit("Unrecognized data after the Qwen4 weights. The model was not changed.")
        if digest.hexdigest() != new_sha:
            sys.exit("Checksum mismatch for the vision encoder. The model was not changed.")
        if shutil.disk_usage(path.parent).free < total - st.st_size:
            sys.exit("Insufficient space to add vision. The model was not changed.")
        tail.seek(st.st_size - boundary)
        try:
            shutil.copyfileobj(tail, model, chunk)
            model.flush()
            if model.tell() != total:
                sys.exit("Incomplete write of the vision encoder.")
            os.fsync(model.fileno())
        except BaseException:
            model.truncate(st.st_size)
            raise
    print(f"Updated Qwen4 with built-in vision: {path}")
PY
}

download_one_hf() {
    file=$1
    local_file=$(local_download_name "$file")
    out="$OUT_DIR/$local_file"
    hf_out="$OUT_DIR/$file"
    part="$out.part"

    mkdir -p "$(dirname "$out")"

    if [ -s "$out" ]; then
        if [ "$REPO" = "$QWEN4_35B_REPO" ]; then
            artifact_identity "$file"
            bytes=$(wc -c < "$out")
            if [ "$bytes" -ge "$text_bytes" ] && [ "$bytes" -lt "$expected_bytes" ]; then
                upgrade_qwen4
                return
            fi
        fi
        verify_download "$file" "$out"
        echo "Already downloaded: $out"
        return
    fi

    if [ -e "$part" ]; then
        echo "Found curl partial download: $part" >&2
        echo "The Hugging Face downloader cannot resume curl .part files." >&2
        echo "Move or remove that partial download before retrying this target." >&2
        exit 1
    fi

    HF_CMD=$(find_hf_command || true)
    if [ -z "$HF_CMD" ]; then
        echo "Large GGUF downloads require the official Hugging Face CLI." >&2
        echo "Install it with:" >&2
        echo "  python3 -m pip install -U huggingface_hub hf_xet" >&2
        exit 1
    fi

    echo "Downloading $file"
    echo "from https://huggingface.co/$REPO"
    echo "using $HF_CMD download"
    echo "If the download stops, run the same command again to resume it."

    if [ -n "$TOKEN" ]; then
        "$HF_CMD" download "$REPO" "$file" --repo-type model --local-dir "$OUT_DIR" --token "$TOKEN"
    else
        "$HF_CMD" download "$REPO" "$file" --repo-type model --local-dir "$OUT_DIR"
    fi

    if [ "$hf_out" != "$out" ] && [ -s "$hf_out" ]; then
        mv "$hf_out" "$out"
        rmdir "$(dirname "$hf_out")" 2>/dev/null || true
    fi

    if [ ! -s "$out" ]; then
        echo "Hugging Face download finished but expected file is missing: $out" >&2
        exit 1
    fi
    verify_download "$file" "$out"
}

download_one() {
    file=$1
    local_file=$(local_download_name "$file")
    out="$OUT_DIR/$local_file"
    part="$out.part"
    aria2_part="$out.aria2"
    url="https://huggingface.co/$REPO/resolve/main/$file"

    if needs_hf_download "$file"; then
        download_one_hf "$file"
        return
    fi

    mkdir -p "$(dirname "$out")"

    if [ -e "$aria2_part" ]; then
        echo "Found incomplete aria2 download sidecar: $aria2_part" >&2
        echo "Finish or remove that partial download before using this curl downloader." >&2
        exit 1
    fi

    if [ -s "$out" ]; then
        echo "Already downloaded: $out"
        return
    fi

    echo "Downloading $file"
    echo "from https://huggingface.co/$REPO"
    echo "If the download stops, run the same command again to resume it."

    # Prefer the Hugging Face CLI when available: it is xet-bridge native
    # and resumable. The plain curl path below 400s on some large files
    # (e.g. the ~430 GB PRO bundle) because Hugging Face's xet bridge
    # rejects range-less GETs above a certain size.
    HF_BIN=$(command -v hf 2>/dev/null || command -v huggingface-cli 2>/dev/null || true)
    if [ -n "$HF_BIN" ]; then
        # Pass the token via HF_TOKEN env rather than --token so it does
        # not appear in `ps` output of the child process.
        if [ -n "$TOKEN" ]; then
            HF_TOKEN="$TOKEN" "$HF_BIN" download "$REPO" "$file" --local-dir "$OUT_DIR"
        else
            "$HF_BIN" download "$REPO" "$file" --local-dir "$OUT_DIR"
        fi
        return
    fi

    if [ -n "$TOKEN" ]; then
        curl -fL --progress-meter -C - -H "Authorization: Bearer $TOKEN" -o "$part" "$url"
    else
        curl -fL --progress-meter -C - -o "$part" "$url"
    fi

    mv "$part" "$out"
}

download_ds41_q4() {
    q4_out="$OUT_DIR/$DS41_Q4_FILE"
    if [ -e "$q4_out" ]; then
        verify_download "$DS41_Q4_FILE" "$q4_out"
        echo "Already downloaded: $q4_out"
        return
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        echo "Joining the Q4 download requires Python 3." >&2
        exit 1
    fi
    if [ ! -e "$q4_out.assembling" ]; then
        download_one_hf "$DS41_Q4_FILE.part1"
    fi
    download_one_hf "$DS41_Q4_FILE.part2"
    artifact_identity "$DS41_Q4_FILE"
    q4_bytes=$expected_bytes
    q4_sha=$expected_sha
    artifact_identity "$DS41_Q4_FILE.part1"
    python3 - "$q4_out" "$expected_bytes" "$q4_bytes" "$q4_sha" <<'PY'
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import sys

out = Path(sys.argv[1])
boundary, total = map(int, sys.argv[2:4])
expected = sys.argv[4]
first, second, pending = (Path(str(out) + suffix)
                          for suffix in (".part1", ".part2", ".assembling"))

def verify(path):
    if path.stat().st_size != total:
        sys.exit("Incorrect file size: " + str(path))
    print("Verifying SHA-256: " + str(path), flush=True)
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(16 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        sys.exit("Checksum mismatch: " + str(path) +
                 ". Move this file aside before retrying; it was not accepted.")

# Keep this lock file: unlinking it could allow two different locks for the
# same download. The first part becomes the output without a second full copy.
with Path(str(pending) + ".lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if out.exists():
        verify(out)
        sys.exit(0)
    if not pending.exists():
        if first.stat().st_size != boundary:
            sys.exit("Incorrect file size: " + str(first))
        first.rename(pending)
    size = pending.stat().st_size
    if not boundary <= size <= total:
        sys.exit("Invalid partial assembly: " + str(pending) +
                 ". Move it aside before retrying.")
    if second.stat().st_size != total - boundary:
        sys.exit("Incorrect file size: " + str(second))
    # An interrupted append restarts only the smaller tail, never the prefix.
    with pending.open("r+b") as dst:
        dst.truncate(boundary)
        dst.seek(boundary)
        if shutil.disk_usage(out.parent).free < total - boundary + (1 << 30):
            sys.exit("Not enough disk space to join Q4; keep the parts and retry.")
        print("Joining Q4 download parts", flush=True)
        with second.open("rb") as src:
            shutil.copyfileobj(src, dst, 16 << 20)
        dst.flush()
        os.fsync(dst.fileno())
    verify(pending)
    pending.rename(out)
    second.unlink()
PY
}

download_ds41_mxfp4() {
    mx_out="$OUT_DIR/$MODEL_FILE"
    if [ -e "$mx_out" ]; then
        verify_download "$MODEL_FILE" "$mx_out"
        echo "Already downloaded: $mx_out"
        return
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        echo "Merging the MXFP4 shards requires Python 3." >&2
        exit 1
    fi
    if [ ! -f "$ROOT/gguf-tools/merge_deepseek41_shards.py" ]; then
        echo "Missing gguf-tools/merge_deepseek41_shards.py; use a complete checkout." >&2
        exit 1
    fi
    mkdir -p "$OUT_DIR"
    artifact_identity "$MODEL_FILE"
    mx_bytes=$expected_bytes
    mx_sha=$expected_sha
    set -- "$mx_out.assembling" "$mx_bytes"
    for shard in $MODEL_FILES; do
        artifact_identity "$shard"
        set -- "$@" "$OUT_DIR/$shard" "$expected_bytes"
    done
    # Check peak storage before downloading hundreds of GB. Retain the input
    # shards and account for a resumable output; HF partial caches are extra.
    python3 - "$OUT_DIR" "$@" <<'PY'
from pathlib import Path
import shutil
import sys

needed = 1 << 30
for name, size in zip(sys.argv[2::2], sys.argv[3::2]):
    path = Path(name)
    needed += max(0, int(size) - (path.stat().st_size if path.exists() else 0))
if shutil.disk_usage(sys.argv[1]).free < needed:
    sys.exit("Not enough disk space for MXFP4 shards and merged GGUF: "
             f"need {needed / (1 << 30):.1f} GiB free. Existing files were kept.")
PY
    set --
    for shard in $MODEL_FILES; do
        download_one_hf "$shard"
        set -- "$@" "$OUT_DIR/$shard"
    done
    python3 "$ROOT/gguf-tools/merge_deepseek41_shards.py" \
        --output "$mx_out" --expected-bytes "$mx_bytes" --sha256 "$mx_sha" "$@"
}

if [ "$MODEL" = "ds41f-mxfp4" ]; then
    download_ds41_mxfp4
elif [ "$MODEL" = "ds41f-q4" ]; then
    download_ds41_q4
elif [ -n "$MODEL_FILES" ]; then
    for file in $MODEL_FILES; do
        download_one "$file"
    done
else
    download_one "$MODEL_FILE"
fi

if [ "$MODEL" = "ds4f-dspark" ]; then
    echo
    echo "DSpark support downloaded. Enable it explicitly:"
    echo "  ./ds4 --dspark -m ./ds4flash.gguf --mtp-model $OUT_DIR/$DS4F_DSPARK_FILE"
elif [ "$MODEL" = "ds4f-vision-dspark" ]; then
    echo
    echo "Vision Experimental DSpark support downloaded. Use it only with the matching checkpoint:"
    echo "  ./ds4 --dspark -m ./ds4flash.gguf --mtp-model $OUT_DIR/$DS4F_VISION_DSPARK_FILE"
elif [ "$MODEL" = "pro-q4-layers00-30" ] || [ "$MODEL" = "pro-q4-layers31-output" ] || [ "$MODEL" = "pro-q4-split" ]; then
    echo
    echo "Downloaded PRO Q4 distributed split file(s). Use them with --layers,"
    echo "for example coordinator layers 0:30 and worker layers 31:output."
elif [ "$LINK_MODEL" -eq 1 ]; then
    cd "$ROOT"
    ln -sfn "$OUT_DIR/$MODEL_FILE" ds4flash.gguf
    echo "Linked ./ds4flash.gguf -> $OUT_DIR/$MODEL_FILE"
fi

echo
echo "Done."
if [ "$MODEL" = qwen38-q2 ] || [ "$MODEL" = qwen38-iq2 ]; then
    echo "Run with an 8K starting context:"
    echo "  ./ds4 --ctx 8192 --prefill-chunk 1024"
    echo "Add --mtp to enable speculation."
elif [ "$MODEL" = qwen38-q4k ]; then
    echo "Run ./ds4. Add --mtp to enable speculation."
fi
if [ "$MODEL" = qwen38-vision ]; then
    echo
    echo "Qwen3.8 vision encoder downloaded. Pass it with --vision, for example:"
    printf '  ./ds4 --vision "%s/%s"\n' "$OUT_DIR" "$QWEN38_VISION_FILE"
fi
case "$MODEL" in
    mistral5-nano-*)
        echo "Run ./ds4 --ctx 8192 to start. Add --mtp to try speculative decoding."
        ;;
    mistral5-flash-*)
        echo "On a 128 GB machine, start with SSD streaming and an 8K context."
        echo "  ./ds4 --ssd-streaming --ssd-streaming-cache-experts 60GB --ctx 8192"
        ;;
esac
