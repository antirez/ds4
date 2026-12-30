#!/bin/sh
set -e

GLM53_REPO="antirez/glm-5.3-flash-gguf"
GLM53_FULL_REPO="antirez/glm-5.3-gguf"
QWEN4_35B_REPO="antirez/qwen4-35b-a3b-gguf"
M5_NANO_REPO="antirez/mistral-5-nano-gguf"
M5_FLASH_REPO="antirez/mistral-5-flash-gguf"
REPO="antirez/deepseek-v4-gguf"
DS41_REPO="antirez/deepseek-v4.1-flash-gguf"
DS41_TQ2_FILE="DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf"
DS41_Q2_FILE="DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf"
DS41_MXFP4_BASE="DeepSeek-V4.1-Flash-1214-MXFP4-experts"
DS41_VISION_FILE="DeepSeek-V4.1-Flash-1214-Vision.gguf"
DS41_VISION_1017_FILE="DeepSeek-V4.1-Flash-1017-Vision.gguf"
DS41_VISION_ORIGINAL_FILE="DeepSeek-V4.1-Flash-Vision.gguf"
DS4F_Q2_FILE="DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf"
DS4F_Q4_FILE="DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731.gguf"
DS4F_MXFP4_FILE="DeepSeek-V4-Flash-MXFP4Experts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-mxfp4-0731.gguf"
DS4F_Q2_Q4_FILE="DeepSeek-V4-Flash-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-fixed-0731.gguf"
DS4F_DSPARK_FILE="DeepSeek-V4-Flash-DSpark-support-0731.gguf"
DS4F_VISION_Q2_FILE="DeepSeek-V4-Flash-Vision-Exp-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8.gguf"
DS4F_VISION_Q2_Q4_FILE="DeepSeek-V4-Flash-Vision-Exp-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8.gguf"
DS4F_VISION_MXFP4_FILE="DeepSeek-V4-Flash-Vision-Exp-MXFP4Experts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out.gguf"
DS4F_VISION_ENCODER_FILE="DeepSeek-V4-Flash-Vision-Encoder.gguf"
DS4F_VISION_DSPARK_FILE="DeepSeek-V4-Flash-Vision-Exp-DSpark-support.gguf"
GLM53_FULL_Q2_FILE="GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf"
GLM53_Q2_FILE="GLM-5.3-Flash-Q2.gguf"
GLM53_Q4_FILE="GLM-5.3-Flash-Q4_K.gguf"
GLM53_FP8_FILE="GLM-5.3-Flash-FP8.gguf"
GLM53_VISION_FILE="GLM-5.3-Flash-Vision-Encoder.gguf"
QWEN4_35B_Q4_FILE="Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
QWEN4_35B_BF16_FILE="Qwen4-35B-A3B-BF16.gguf"

M5_NANO_BEST_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf"
M5_NANO_BALANCED_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf"
M5_NANO_COMPACT_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf"
M5_NANO_TQ2_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-TQ2-TQ2_5-block.gguf"
M5_NANO_SMALLEST_FILE="NemoChonk-Nano-95B-A7B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf"
M5_FLASH_BEST_FILE="NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf"
M5_FLASH_BALANCED_FILE="NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf"
M5_FLASH_TQ2_FILE="NemoChonk-Flash-422B-A24B-Preview-Q8_0-TQ2-TQ2_5-layer.gguf"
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
        mistral5-nano-tq2)
            MODEL_FILE=$M5_NANO_TQ2_FILE
            size=33.76
            advice="Recommended at this size. The new two-bit experts
       scored better than smallest in the same space. Update DwarfStar first."
            ;;
        mistral5-nano-smallest)
            MODEL_FILE=$M5_NANO_SMALLEST_FILE
            size=33.76
            advice="The older IQ2_XXS and Q2_K file. Use it if you
       need to run an older version of DwarfStar."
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
        mistral5-flash-tq2)
            MODEL_FILE=$M5_FLASH_TQ2_FILE
            size=133.75
            advice="Recommended at this size. Saves another 14 GiB
       over balanced and improved on smallest in our tests. Update DwarfStar first."
            ;;
        mistral5-flash-smallest)
            MODEL_FILE=$M5_FLASH_SMALLEST_FILE
            size=133.75
            advice="The older IQ2_XXS and Q2_K file. Use it if you
       need to run an older version of DwarfStar."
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
    for tier in best balanced compact tq2 smallest; do
        mistral5_choice "mistral5-nano-$tier"
    done
    echo
    echo "  Flash 422B (24B active)"
    echo "  Even the smallest Flash needs --ssd-streaming on a 128 GB machine."
    for tier in best balanced tq2 smallest; do
        mistral5_choice "mistral5-flash-$tier"
    done
    echo
    echo "  See docs/MISTRAL5.md for the quality and speed measurements."
}

usage() {
    cat <<EOF
DwarfStar GGUF downloader

Usage:
  ./download_model.sh MODEL [--token TOKEN]
  ./download_model.sh mistral5        Show the Mistral choices without downloading

DeepSeek V4 Flash

  ./download_model.sh ds4f-q2
       2-bit routed experts, about 81 GB on disk.
       Recommended model for 96 and 128 GB RAM machines.

  ./download_model.sh ds4f-q2-q4
       Mixed Flash quant: mostly q2 routed experts, with the last 6 layers
       using q4 routed experts. About 98 GB on disk. Good for higher
       quality inference for 128 GB MacBooks. Works on DGX Spark but loading
       may struggle compared to ds4f-q2.

  ./download_model.sh ds4f-q4
       4-bit routed experts, about 153 GB on disk.
       Recommended model for machines with 256 GB RAM or more.

  ./download_model.sh ds4f-mxfp4
       Native DeepSeek V4 Flash MXFP4 routed experts, about 156 GB on disk.
       Supported by Metal and CUDA; Blackwell uses FP4 tensor cores for batched
       expert work, while CUDA decode keeps Q8 activations.

  ./download_model.sh ds4f-dspark
       Optional DSpark speculative decoding support GGUF for Flash 0731, about
       6 GB. Enable it with --dspark and --mtp-model when running ds4 or ds4-server.

  ./download_model.sh ds4f-vision-q2
       DeepSeek V4 Flash Vision Experimental with 2-bit routed experts, about
       81 GiB, plus its vision encoder. Recommended for 96 and 128 GB Macs.

  ./download_model.sh ds4f-vision-q2-q4
       Mixed Vision Experimental quant with routed experts in layers 37-42 at
       Q4_K and the others at 2 bits, about 91 GiB, plus its vision encoder.

  ./download_model.sh ds4f-vision-mxfp4
       Native MXFP4 Vision Experimental model, about 145 GiB, plus its vision
       encoder. Intended for CUDA or two 128 GB Macs using tensor parallelism.

  ./download_model.sh ds4f-vision-encoder
       Standalone Vision Experimental encoder, about 0.9 GiB. Use this when
       the matching language GGUF is already present.

  ./download_model.sh ds4f-vision-dspark
       Matching DSpark speculative decoding support for Vision Experimental,
       about 5.6 GiB. It is not compatible with the 0731 language checkpoint.

DeepSeek V4.1 Flash 1214

  ./download_model.sh ds41f-tq2
       Recommended on one machine or two Macs. Lower perplexity than
       ds41f-q2 at the same size. Update DwarfStar before using it.
       Each two-bit file takes 341 GiB, including 189 GiB of Engram tables
       that stay on disk. On a single 128 GB machine use --ssd-streaming.

  ./download_model.sh ds41f-q2
       The original IQ2_XXS and Q2_K file. Choose this for tensor parallel
       inference on two Sparks or if you need an older DwarfStar build.

  ./download_model.sh ds41f-mxfp4
       DeepSeek V4.1 Flash 1214 MXFP4 routed experts, about 467 GiB on disk.
       Downloads and verifies all nine GGUF shards, then restores the original
       page-aligned GGUF for DwarfStar. Retains the shards: allow about 935 GiB
       of disk space for shards plus output. Downloads and merging can resume.

  ./download_model.sh ds41f-vision
       Matching vision encoder for all three 1214 files, about 0.9 GiB.
       Pass it with --vision FILE on Metal. Leaves ./ds4flash.gguf alone.

  Already have an older language file? It needs its own encoder.
  Use ds41f-vision-1017 for 1017, ds41f-vision-original for the first release.

GLM 5.3

  ./download_model.sh glm53-full-q2
       Full GLM 5.3 routed IQ2_XXS/Q2_K GGUF, about 197 GiB on disk.
       Intended for 256 GB machines or SSD streaming on smaller systems.

  ./download_model.sh glm53-q2
       GLM 5.3 Flash imatrix Q2 GGUF, about 90 GiB on disk. Intended for
       resident inference on 128 GB Macs.

  ./download_model.sh glm53-q4
       GLM 5.3 Flash Q4_K GGUF, about 178 GiB on disk. Intended for two-Mac
       tensor parallelism or single-Mac SSD streaming.

  ./download_model.sh glm53-fp8
       Text-only GLM 5.3 Flash native FP8 GGUF, about 305 GiB on disk. It
       preserves the released weights without requantization. DwarfStar
       inference support for this paired FP8-code/scale format is pending.

  ./download_model.sh glm53-vision
       GLM 5.3 Flash vision encoder, about 1.1 GB on disk. Load it separately
       with --vision; this target does not update ./ds4flash.gguf.

Qwen4

  ./download_model.sh qwen4-35b-q4k
       Qwen4-35B-A3B with Q4_K routed experts, 61.70 GiB. Includes the BF16
       vision encoder, MTP and the n-gram table, which can stay on SSD.

  ./download_model.sh qwen4-35b-bf16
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

For speculative decoding on Qwen4 and Mistral 5, use the built-in MTP weights:
  ./ds4 --mtp

After downloading DSpark support, enable it explicitly:
  ./ds4 --dspark --mtp-model <download directory>/$DS4F_DSPARK_FILE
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
DOWNLOADER=hf

case "$MODEL" in
    ds4f-q2) DOWNLOADER=curl; MODEL_FILE=$DS4F_Q2_FILE ;;
    ds4f-q2-q4) DOWNLOADER=curl; MODEL_FILE=$DS4F_Q2_Q4_FILE ;;
    ds4f-q4) DOWNLOADER=curl; MODEL_FILE=$DS4F_Q4_FILE ;;
    ds4f-mxfp4) MODEL_FILE=$DS4F_MXFP4_FILE ;;
    ds4f-dspark) DOWNLOADER=curl; MODEL_FILE=$DS4F_DSPARK_FILE; LINK_MODEL=0 ;;
    ds4f-vision-q2)
        MODEL_FILE=$DS4F_VISION_Q2_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        ;;
    ds4f-vision-q2-q4)
        MODEL_FILE=$DS4F_VISION_Q2_Q4_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        ;;
    ds4f-vision-mxfp4)
        MODEL_FILE=$DS4F_VISION_MXFP4_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        ;;
    ds4f-vision-encoder)
        MODEL_FILE=$DS4F_VISION_ENCODER_FILE
        LINK_MODEL=0
        ;;
    ds4f-vision-dspark)
        MODEL_FILE=$DS4F_VISION_DSPARK_FILE
        LINK_MODEL=0
        ;;
    ds41f-tq2) REPO=$DS41_REPO; MODEL_FILE=$DS41_TQ2_FILE ;;
    ds41f-q2) REPO=$DS41_REPO; MODEL_FILE=$DS41_Q2_FILE ;;
    ds41f-mxfp4)
        REPO=$DS41_REPO
        MODEL_FILE="$DS41_MXFP4_BASE.gguf"
        for part in 00001 00002 00003 00004 00005 00006 00007 00008 00009; do
            MODEL_FILES="$MODEL_FILES $DS41_MXFP4_BASE-${part}-of-00009.gguf"
        done
        ;;
    ds41f-vision|ds41f-vision-1017|ds41f-vision-original)
        REPO=$DS41_REPO
        case "$MODEL" in
            ds41f-vision)          MODEL_FILE=$DS41_VISION_FILE ;;
            ds41f-vision-1017)     MODEL_FILE=$DS41_VISION_1017_FILE ;;
            ds41f-vision-original) MODEL_FILE=$DS41_VISION_ORIGINAL_FILE ;;
        esac
        LINK_MODEL=0
        ;;
    glm53-full-q2)
        REPO=$GLM53_FULL_REPO
        MODEL_FILE=$GLM53_FULL_Q2_FILE
        ;;
    glm53-q2)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_Q2_FILE
        ;;
    glm53-q4)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_Q4_FILE
        ;;
    glm53-fp8)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_FP8_FILE
        LINK_MODEL=0
        ;;
    glm53-vision)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_VISION_FILE
        LINK_MODEL=0
        ;;
    qwen4-35b-q4k)
        REPO=$QWEN4_35B_REPO
        MODEL_FILE=$QWEN4_35B_Q4_FILE
        ;;
    qwen4-35b-bf16)
        REPO=$QWEN4_35B_REPO
        MODEL_FILE=$QWEN4_35B_BF16_FILE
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

artifact_identity() {
    case "$1" in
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
        "$M5_NANO_TQ2_FILE")
            expected_bytes=36251665792
            expected_sha=f7a93bd187730be9dc06eb809030b7d6fa70901f02431083f95b95ebf1770101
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
        "$M5_FLASH_TQ2_FILE")
            expected_bytes=143609595264
            expected_sha=95aef41ac83616e5e6bc51611539b3a4a114448b9f9ac4dbfef3e16db35a45c2
            ;;
        "$M5_FLASH_SMALLEST_FILE")
            expected_bytes=143609595264
            expected_sha=82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6
            ;;
        "$DS41_TQ2_FILE")
            expected_bytes=365713686528
            expected_sha=a8ce7e7d6ab056009e96484cee428f2c68c8d871e47a31b7bbba447aff1947b4
            ;;
        "$DS41_Q2_FILE")
            expected_bytes=365713686528
            expected_sha=72090daaef7e4337a7a2800cb9cc5a4293feadac97215a7bae8746ee4bc474c9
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
    out="$OUT_DIR/$file"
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
        echo "Downloading $MODEL requires hf, the Hugging Face command-line tool." >&2
        echo "Install it, then repeat the download command:" >&2
        echo "  python3 -m pip install -U huggingface_hub hf_xet" >&2
        exit 1
    fi

    echo "Downloading $file"
    echo "from https://huggingface.co/$REPO"
    echo "using $HF_CMD download"
    echo "If the download stops, run the same command again to resume it."

    if [ -n "$TOKEN" ]; then
        HF_TOKEN="$TOKEN" "$HF_CMD" download "$REPO" "$file" --repo-type model --local-dir "$OUT_DIR"
    else
        "$HF_CMD" download "$REPO" "$file" --repo-type model --local-dir "$OUT_DIR"
    fi

    if [ ! -s "$out" ]; then
        echo "Hugging Face download finished but expected file is missing: $out" >&2
        exit 1
    fi
    verify_download "$file" "$out"
}

download_one() {
    file=$1
    out="$OUT_DIR/$file"
    part="$out.part"
    aria2_part="$out.aria2"
    url="https://huggingface.co/$REPO/resolve/main/$file"

    if [ "$DOWNLOADER" = hf ]; then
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

    if [ -n "$TOKEN" ]; then
        printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" | \
            curl -fL --proto '=https' --proto-redir '=https' --progress-meter -C - -K - -o "$part" "$url"
    else
        curl -fL --proto '=https' --proto-redir '=https' --progress-meter -C - -o "$part" "$url"
    fi

    mv "$part" "$out"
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
elif [ "$LINK_MODEL" -eq 1 ]; then
    cd "$ROOT"
    ln -sfn "$OUT_DIR/$MODEL_FILE" ds4flash.gguf
    echo "Linked ./ds4flash.gguf -> $OUT_DIR/$MODEL_FILE"
fi

echo
echo "Done."
case "$MODEL" in
    ds41f-tq2)
        echo "On a single 128 GB machine, start with ./ds4 --ssd-streaming --ctx 32768"
        echo "For two Macs, see docs/DISTRIBUTED.md."
        ;;
    mistral5-nano-*)
        echo "Run ./ds4 --ctx 8192 to start. Add --mtp to try speculative decoding."
        ;;
    mistral5-flash-*)
        echo "On a 128 GB machine, start with SSD streaming and an 8K context."
        echo "  ./ds4 --ssd-streaming --ssd-streaming-cache-experts 60GB --ctx 8192"
        ;;
esac
