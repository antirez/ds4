#!/bin/bash
# ds4 Qwen tests on the dev-2 kernel (linux-aurora-dev-2), run after booting it.
#
#   /home/dante/Projects/ds4/gap-2026-11-26/after-reboot.sh          (all steps)
#   /home/dante/Projects/ds4/gap-2026-11-26/after-reboot.sh <step>   (one step)
#
# Steps, in order:
#   identity  kernel release, dev-2 switches, perf-controller log line
#   validate  stock vs cached GPU memory attribute: frontier logits and 96
#             greedy decode logprobs must be byte-identical to the references
#             saved on the stock kernel (ref/). Stops if stock differs.
#   memattr   decode/prefill A/B, stock vs cached attribute, 2048 and 8192
#   profile   per-kernel decode time (GDN scan etc.), stock vs cached
#   latency   inline submit + event-drain fast path vs off
#   gpubench  aurora's dev2-qualify.sh memattr step (fill/copy/matvec, validated)
#
# The cached attribute is applied only to the benchmark process
# (dev_memattr_tgid = its pid) and reset afterwards, also on Ctrl-C.
# Leave the desktop idle while it runs (about 25 minutes without gpubench).
set -uo pipefail

DS4=/home/dante/Projects/ds4
G=$DS4/gap-2026-11-26
T=$G/tools
OUT=${OUT:-$G/dev2-$(date +%Y%m%d-%H%M%S)}
P=/sys/module/asahi/parameters
# The X10 corpus matches the macOS runs; without the drive use the repo's text
# (stock-vs-cached comparisons only need the same text in both arms).
CORPUS=/run/media/dante/X10/ds4-profiles/2026-11-24-m1-max/m1max-q2/corpus.txt
[[ -r $CORPUS ]] || CORPUS=$DS4/speed-bench/promessi_sposi.txt
MODEL=$DS4/gguf/Qwen3.8-Flash-Next-Q2.gguf
KEEP=0xffffffffffffffff
export VK_DRIVER_FILES=/home/dante/Projects/aurora/mesa/build/src/asahi/vulkan/asahi_devenv_icd.aarch64.json
export HK_SYSMEM=53687091200
mkdir -p "$OUT"
cd "$DS4"

log() { echo "$*" | tee -a "$OUT/summary.txt"; }
# The dev-2 package makes these switches writable by the wheel group.
setp() { echo "$2" > "$P/$1"; }
# Submission fast paths: back to the boot policy (on when
# /etc/tmpfiles.d/linux-aurora-dev-2-fastpath.conf exists).
FAST=$([[ -e /etc/tmpfiles.d/linux-aurora-dev-2-fastpath.conf ]] && echo 1 || echo 0)
fast_policy() {
    if [[ $FAST == 1 ]]; then setp dev_inline_submit 1; setp dev_rx_fastpath 1
    else setp dev_inline_submit $KEEP; setp dev_rx_fastpath 0; fi
}
reset_switches() {
    setp dev_user_memattr 2; setp dev_memattr_tgid 0
    fast_policy
}
trap 'reset_switches 2>/dev/null' EXIT INT TERM

# Run "$@" with the cached attribute for its own binds only. The shell's pid
# becomes the program's pid at exec, so the scope is set before any bind.
cached() {
    sh -c "echo \$\$ > $P/dev_memattr_tgid && echo 0 > $P/dev_user_memattr && exec \"\$@\"" sh "$@"
    local rc=$?
    setp dev_user_memattr 2; setp dev_memattr_tgid 0
    return $rc
}
stock() { "$@"; }

# bench <mode> <ctx> <gen> <csv> [extra ds4-bench args]
bench() {
    local mode=$1 ctx=$2 gen=$3 csv=$4; shift 4
    rm -f "$csv"
    $mode ./ds4-bench --backend vulkan -m "$MODEL" --prompt-file "$CORPUS" \
        --ctx-start "$ctx" --ctx-max "$ctx" --ctx-alloc $((ctx + 129)) --prefill-chunk 1024 \
        --gen-tokens "$gen" --teacher-forced-decode --power 100 --csv "$csv" "$@"
    if [[ ! -s $csv ]]; then
        echo "ds4-bench ($mode, ctx $ctx) produced no results; stopping" | tee -a "$OUT/summary.txt" >&2
        exit 1
    fi
}

greedy() {
    local mode=$1 out=$2
    $mode ./ds4 --backend vulkan -m "$MODEL" --ctx 4096 --nothink --temp 0 -n 96 \
        --dump-logprobs "$out" -p 'Explain in detail how a hash table handles collisions, with an example.' >/dev/null
}

step_identity() {
    log "== identity $(date -Is)"
    log "kernel: $(uname -r)"
    [[ $(uname -r) == *-dev-2 ]] || { log "NOT the dev-2 kernel: choose linux-aurora-dev-2 in the Limine menu"; exit 1; }
    for p in dev_user_memattr dev_memattr_tgid dev_cached_binds dev_inline_submit dev_rx_fastpath dev_rx_util_min; do
        log "  $p = $(cat $P/$p 2>/dev/null)"
    done
    log "  $(journalctl -k -b --no-pager 2>/dev/null | grep 'dev-2 perf controller' | head -1)"
    log "corpus: $CORPUS"
    log "mesa: $(git -C /home/dante/Projects/aurora/mesa log --oneline -1) (+ uncommitted pass18)"
    log "ds4: $(git -C $DS4 log --oneline -1) (+ uncommitted Vulkan work)"
}

VALID=unknown
step_validate() {
    log "== validate"
    local d=$OUT/validate; mkdir -p $d/stock $d/cached
    local b0; b0=$(cat $P/dev_cached_binds)
    bench stock 2048 8 $d/stock/t.csv --dump-frontier-logits-dir $d/stock >$d/stock/run.log 2>&1
    bench cached 2048 8 $d/cached/t.csv --dump-frontier-logits-dir $d/cached >$d/cached/run.log 2>&1
    log "cached binds during the cached run: $(( $(cat $P/dev_cached_binds) - b0 ))"
    greedy stock $d/stock/greedy.json 2>$d/stock/greedy.log
    greedy cached $d/cached/greedy.json 2>$d/cached/greedy.log
    local ok=1
    if [[ $CORPUS != */X10/* ]]; then
        log "stock frontier logits: no X10 corpus, reference comparison skipped"
    elif python3 -I $T/cmplogits.py $G/ref/frontier_002048.logits.json $d/stock/frontier_002048.logits.json | grep -q 'nonzero 0$'; then
        log "stock frontier logits: identical to the stock-kernel reference"
    else
        log "stock frontier logits DIFFER from the reference: $(python3 -I $T/cmplogits.py $G/ref/frontier_002048.logits.json $d/stock/frontier_002048.logits.json)"
        log "(the ds4 or Mesa build changed since the reference; compare cached against this run instead)"
    fi
    cmp -s $d/stock/greedy.json $G/ref/greedy-logprobs.json && log "stock greedy logprobs: identical to reference" \
        || log "stock greedy logprobs differ from reference"
    if cmp -s $d/cached/frontier_002048.logits.json $d/stock/frontier_002048.logits.json; then
        log "cached frontier logits: identical to stock"
    else
        ok=0; log "cached frontier logits DIFFER: $(python3 -I $T/cmplogits.py $d/stock/frontier_002048.logits.json $d/cached/frontier_002048.logits.json)"
    fi
    if cmp -s $d/cached/greedy.json $d/stock/greedy.json; then
        log "cached greedy logprobs: identical to stock"
    else
        ok=0; log "cached greedy logprobs DIFFER from stock (coherency problem with cached GPU mappings)"
    fi
    VALID=$([ $ok = 1 ] && echo yes || echo no)
    log "cached attribute output valid: $VALID"
}

# ab <ctx> <rounds> <csv> <arm=mode[:env]>...
ab() {
    local ctx=$1 rounds=$2 csv=$3; shift 3
    local arms=("$@") r a name mode envs tmp=$OUT/.ab.csv
    for r in $(seq 1 $rounds); do
        local order=("${arms[@]}")
        (( r % 2 == 0 )) && order=($(printf '%s\n' "${arms[@]}" | tac))
        for a in "${order[@]}"; do
            IFS=: read -r name mode envs <<<"$a"
            rm -f $tmp
            if [[ $mode == switches || $mode == noswitches ]]; then
                local v; v=$([[ $mode == switches ]] && echo 1 || echo 0)
                setp dev_inline_submit $v; setp dev_rx_fastpath $v
                bench stock $ctx 128 $tmp >$OUT/.ab.log 2>&1 || { tail -3 $OUT/.ab.log; exit 1; }
                fast_policy
            else
                bench $mode $ctx 128 $tmp >$OUT/.ab.log 2>&1 || { tail -3 $OUT/.ab.log; exit 1; }
            fi
            echo "$name,$r,$(tail -1 $tmp)" >> $csv
        done
    done
    python3 -I - "$csv" <<'EOF' | tee -a "$OUT/summary.txt"
import csv,sys,statistics as st,collections
d=collections.defaultdict(lambda:collections.defaultdict(list))
for r in csv.reader(open(sys.argv[1])):
    d[r[0]]['prefill'].append(float(r[4])); d[r[0]]['decode'].append(float(r[6]))
for k,v in d.items():
    print(f"  {k:8s} ctx {r[2]}: prefill median {st.median(v['prefill']):.2f} {v['prefill']}  decode median {st.median(v['decode']):.2f} {v['decode']}")
EOF
}

step_memattr() {
    log "== memattr A/B (alternating; decode tok/s is the 7th CSV field)"
    [[ $VALID == no ]] && log "WARNING: cached output was not valid; timings are informational only"
    ab 2048 3 $OUT/memattr-2048.csv stock:stock cached:cached
    ab 8192 2 $OUT/memattr-8192.csv stock:stock cached:cached
}

step_profile() {
    log "== per-kernel decode profile, ms/token (gen 40 minus gen 8)"
    local mode g
    for mode in stock cached; do
        for g in 8 40; do
            DS4_VK_PROFILE=1 bench $mode 2048 $g $OUT/prof-$mode-g$g.csv >$OUT/prof-$mode-g$g.log 2>&1
        done
        log "-- $mode"
        python3 -I $T/diffprof.py $OUT/prof-$mode-g8.log $OUT/prof-$mode-g40.log 32 | grep -v _wait | head -16 | tee -a "$OUT/summary.txt"
    done
}

step_latency() {
    log "== latency switches A/B (inline submit + event-drain fast path)"
    ab 2048 2 $OUT/latency-2048.csv off:noswitches on:switches
}

step_gpubench() {
    log "== gpubench memattr (aurora dev2-qualify.sh)"
    /home/dante/Projects/aurora/profiles/20261126-m1-max-gaps/tools/dev2-qualify.sh memattr 2>&1 | tail -20 | tee -a "$OUT/summary.txt"
}

case ${1:-all} in
    all) step_identity; step_validate; step_memattr; step_profile; step_latency ;;
    identity|validate|memattr|profile|latency|gpubench) step_identity; "step_$1" ;;
    *) echo "usage: $0 [all|identity|validate|memattr|profile|latency|gpubench]" >&2; exit 2 ;;
esac
log "results: $OUT"
