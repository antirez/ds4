#include "cut.h"
#include "ds4_help.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <stdlib.h>
#include <stdint.h>
extern int holds_engine_lock(void);
__attribute__((used)) int (*const memguard_required)(void)=holds_engine_lock;
const char ds4_adopted_cache_gib[] = "38.225";
static const char *const ds4_defaults[][2] = {
    {"LLMS_DS4_EXPERT_CACHE_GIB", ds4_adopted_cache_gib},
    {"DS4_METAL_DISABLE_QUEUE_KEEPALIVE", "0"},
    {"DS4_METAL_DISABLE_STREAMING_PREFILL_CACHE_SEED", "1"},
    {"DS4_METAL_DISABLE_V41_BATCH_TOPK", "1"},
    {"DS4_METAL_DISABLE_V41_WIDE_CHUNK", "1"},
    {"DS4_METAL_STREAMING_EXPERT_PREAD_THREADS", "16"},
    {"LLMS_DS4_A2R_BASE0", "1"},
    {"LLMS_DS4_ADD6", "1"},
    {"LLMS_DS4_ANE_DENSE", "1"},
    {"LLMS_DS4_ANE_DENSE_ANY", "32"},
    {"LLMS_DS4_ANE_DENSE_AOEARLY", "1"},
    {"LLMS_DS4_ANE_DENSE_DIR", "pack"},
    {"LLMS_DS4_ANE_DENSE_EARLY", "1"},
    {"LLMS_DS4_ANE_DENSE_HANDOFF", "post"},
    {"LLMS_DS4_ANE_DENSE_KEEPWARM_PROCS", "0,3,6,9,12,14,15,18"},
    {"LLMS_DS4_ANE_DENSE_LAYERS", "20"},
    {"LLMS_DS4_ANE_DENSE_MULTI", "1"},
    {"LLMS_DS4_ANE_DENSE_QB_MODEL", "pack"},
    {"LLMS_DS4_ANE_DENSE_WARM", "1"},
    {"LLMS_DS4_ANE_DENSE_WIRED", "1"},
    {"LLMS_DS4_ANE_NOCOMPILE", "1"},
    {"LLMS_DS4_ANE_OAB_KEEPWARM_PROCS", "0,2,4,5,7,9,10,13,15,17,18"},
    {"LLMS_DS4_ANE_OAB_LAYERS", "19"},
    {"LLMS_DS4_ANE_OAB_MULTI", "1"},
    {"LLMS_DS4_ANE_OAB_MULTI_MODEL", "pack"},
    {"LLMS_DS4_ANE_OAB_WIRED", "0"},
    {"LLMS_DS4_ANE_PAIROAB", "1"},
    {"LLMS_DS4_ANE_POST_WAIT_MS", "60000"},
    {"LLMS_DS4_ANE_PRELOAD", "1"},
    {"LLMS_DS4_ANE_SHEXP", "1"},
    {"LLMS_DS4_ANE_SHEXP_DIR", "pack"},
    {"LLMS_DS4_ANE_SHEXP_HANDOFF", "cpu"},
    {"LLMS_DS4_ANE_SHEXP_KA", "0"},
    {"LLMS_DS4_ANE_SHEXP_LAYERS", "20"},
    {"LLMS_DS4_ANE_SHEXP_ROUND", "128lpm24"},
    {"LLMS_DS4_ANE_SHEXP_UNWIRED", "1"},
    {"LLMS_DS4_ANE_SHEXP_WDPROG", "1"},
    {"LLMS_DS4_ANE_T12_BG", "1"},
    {"LLMS_DS4_ANE_T2", "32"},
    {"LLMS_DS4_AOG_KSA", "1"},
    {"LLMS_DS4_AO_OB_KS", "4"},
    {"LLMS_DS4_AO_RB5", "1"},
    {"LLMS_DS4_AO_RSG", "8"},
    {"LLMS_DS4_AO_SPLIT_A", "576"},
    {"LLMS_DS4_ATT2", "4"},
    {"LLMS_DS4_ATT2_BYROWS", "16:8:5:4"},
    {"LLMS_DS4_ATT2_H16", "2"},
    {"LLMS_DS4_ATT2_H32", "1"},
    {"LLMS_DS4_ATT2_PV2", "1"},
    {"LLMS_DS4_ATT2_ROWSCALE", "1"},
    {"LLMS_DS4_BATCH_MVEXT", "1"},
    {"LLMS_DS4_BATCH_PREFETCH", "6"},
    {"LLMS_DS4_BATCH_PREFETCH_MAX", "64"},
    {"LLMS_DS4_BATCH_SPLIT", "listdedup4"},
    {"LLMS_DS4_BS64_GDD", "3"},
    {"LLMS_DS4_BS64_NPL", "6"},
    {"LLMS_DS4_BS64_NPL_PF", "4"},
    {"LLMS_DS4_BS64_RB", "1"},
    {"LLMS_DS4_BS64_XPAR", "1"},
    {"LLMS_DS4_BS_NOPREHALF", "1"},
    {"LLMS_DS4_CB_LAZYABORT", "1"},
    {"LLMS_DS4_CED_SP", "br:128"},
    {"LLMS_DS4_COLD_REFILL", "1"},
    {"LLMS_DS4_COMP_ROWS", "1"},
    {"LLMS_DS4_COROUTE", "0.2lpm1.5"},
    {"LLMS_DS4_COROUTE_CAP", "32"},
    {"LLMS_DS4_COROUTE_CAP_MASS", "1"},
    {"LLMS_DS4_COROUTE_CAP_QUAD", "2"},
    {"LLMS_DS4_DECODE_AGING_CLOCK", "1"},
    {"LLMS_DS4_DECODE_COROUTE", "0"},
    {"LLMS_DS4_DECODE_ROUTE_BAND", "12-19:1.5"},
    {"LLMS_DS4_DECODE_ROUTE_CUM", "0"},
    {"LLMS_DS4_DECODE_ROUTE_HT", "0"},
    {"LLMS_DS4_DECODE_ROUTE_LATE", "37:1.5"},
    {"LLMS_DS4_DECODE_ROUTE_TOPK", "0"},
    {"LLMS_DS4_DECODE_ROUTE_TOPK_LATE", "0:0"},
    {"LLMS_DS4_DECODE_ROUTE_UNION", "0"},
    {"LLMS_DS4_DEC_COLD", "3,1"},
    {"LLMS_DS4_DOORBELL", "1"},
    {"LLMS_DS4_DOWN_COLZ", "1"},
    {"LLMS_DS4_DOWN_COLZ2", "1"},
    {"LLMS_DS4_DOWN_G32_GROUP", "1"},
    {"LLMS_DS4_DOWN_G32_NPL", "6"},
    {"LLMS_DS4_DOWN_T8", "3"},
    {"LLMS_DS4_DOWN_T8W", "1"},
    {"LLMS_DS4_DSP41", "pack"},
    {"LLMS_DS4_DSP41_ADAPT", "0.40"},
    {"LLMS_DS4_DSP41_BANK", "pack"},
    {"LLMS_DS4_DSP41_BGATE", "0"},
    {"LLMS_DS4_DSP41_BLOCK", "3"},
    {"LLMS_DS4_DSP41_RING", "64"},
    {"LLMS_DS4_DSP41_SHORT", "pack"},
    {"LLMS_DS4_DSPB_BATCH", "1"},
    {"LLMS_DS4_DSPB_FULLMK", "0"},
    {"LLMS_DS4_DSPB_SHORTHEAD", "2"},
    {"LLMS_DS4_DSP_BANK_LEAN", "1"},
    {"LLMS_DS4_DSP_BANK_SHM", "1"},
    {"LLMS_DS4_DSP_BS64", "pack"},
    {"LLMS_DS4_DSP_G32D", "pack"},
    {"LLMS_DS4_DSP_HCF", "1"},
    {"LLMS_DS4_DSP_PREENC", "0"},
    {"LLMS_DS4_DSP_SHORT_Q2S", "1"},
    {"LLMS_DS4_DSP_SS", "1"},
    {"LLMS_DS4_DSP_TOPK", "2"},
    {"LLMS_DS4_ED", "8"},
    {"LLMS_DS4_EDF_NAP", "0.5"},
    {"LLMS_DS4_EDF_NAP_READER", "1"},
    {"LLMS_DS4_EDF_NAP_ZONE", "0.5"},
    {"LLMS_DS4_EDF_WFE", "1"},
    {"LLMS_DS4_ED_FLAG", "1"},
    {"LLMS_DS4_ED_LA", "1"},
    {"LLMS_DS4_ED_LA_AHEAD", "2"},
    {"LLMS_DS4_ED_LA_CPU_SPLIT", "1"},
    {"LLMS_DS4_ED_LA_I8", "1"},
    {"LLMS_DS4_ELA_PROTECT", "1"},
    {"LLMS_DS4_ELA_PSTAR", "0.6"},
    {"LLMS_DS4_ELA_SHIFT", "2"},
    {"LLMS_DS4_EMBD_CPU", "1"},
    {"LLMS_DS4_ENGRAM_MM", "1"},
    {"LLMS_DS4_ENG_PAR", "1"},
    {"LLMS_DS4_EROWD_GD", "1"},
    {"LLMS_DS4_EVICT_LAYER_W", "13-19:2"},
    {"LLMS_DS4_EXPERT_NOCACHE", "1"},
    {"LLMS_DS4_F16K2_NR", "4"},
    {"LLMS_DS4_F32_ROWS", "1"},
    {"LLMS_DS4_FIXSET_AGE", "0"},
    {"LLMS_DS4_FIXSET_FIT", "0.3"},
    {"LLMS_DS4_FIXSET_GUARD", "0.95"},
    {"LLMS_DS4_G32D_FOLD", "1"},
    {"LLMS_DS4_G32D_TG8", "1"},
    {"LLMS_DS4_G32D_XJ", "1"},
    {"LLMS_DS4_G32D_XJ4", "1"},
    {"LLMS_DS4_GD_DRAIN", "1"},
    {"LLMS_DS4_GRAMMAR_CHAIN", "1"},
    {"LLMS_DS4_GRAMMAR_DEPTH", "1"},
    {"LLMS_DS4_GTOPK", "0"},
    {"LLMS_DS4_GUARDS", "1"},
    {"LLMS_DS4_HCQ_ONEPASS", "1"},
    {"LLMS_DS4_HC_FUSE1", "3"},
    {"LLMS_DS4_HEAD_RS", "0"},
    {"LLMS_DS4_HOTNESS_DECAY", "8"},
    {"LLMS_DS4_HX_NORM", "1"},
    {"LLMS_DS4_HX_PRODUCER", "1"},
    {"LLMS_DS4_HX_TAIL", "1"},
    {"LLMS_DS4_INDEX_ALL", "2"},
    {"LLMS_DS4_INDEX_TOPK", "512"},
    {"LLMS_DS4_K2F4_AO", "1"},
    {"LLMS_DS4_K3DUAL", "1"},
    {"LLMS_DS4_K3HC", "1"},
    {"LLMS_DS4_K3X", "1"},
    {"LLMS_DS4_K4X", "1"},
    {"LLMS_DS4_KEEPBUSY", "0"},
    {"LLMS_DS4_KVTAIL_LAST", "1"},
    {"LLMS_DS4_KV_FP4", "0"},
    {"LLMS_DS4_KV_HALF", "1"},
    {"LLMS_DS4_LAG", "0"},
    {"LLMS_DS4_LATCRIT", "2"},
    {"LLMS_DS4_LOAD_DIRECT", "1"},
    {"LLMS_DS4_MAINWFE", "1"},
    {"LLMS_DS4_MAINWFE_PF", "1"},
    {"LLMS_DS4_MQA7", "1"},
    {"LLMS_DS4_MQA_ATTN", "1"},
    {"LLMS_DS4_NO_CARRY", "0"},
    {"LLMS_DS4_NPL45", "2"},
    {"LLMS_DS4_PAD_TIGHT", "1"},
    {"LLMS_DS4_PFU_LOADS", "48"},
    {"LLMS_DS4_PFU_PRECISE", "1"},
    {"LLMS_DS4_PLAG_DROP", "2"},
    {"LLMS_DS4_PLAG_RENORM", "2"},
    {"LLMS_DS4_PLAIN_MV_LEAN", "1"},
    {"LLMS_DS4_PREAD_ALIGNED", "1"},
    {"LLMS_DS4_PREAD_CHUNK", "1048576"},
    {"LLMS_DS4_PREFILL_CAP", "256"},
    {"LLMS_DS4_PREFILL_ROUTE_BONUS", "1.5*40"},
    {"LLMS_DS4_PREFILL_ROUTE_COH", "1"},
    {"LLMS_DS4_PWNORM", "1"},
    {"LLMS_DS4_Q2S", "pack"},
    {"LLMS_DS4_Q4G", "1"},
    {"LLMS_DS4_Q4G_C32", "1"},
    {"LLMS_DS4_Q4G_KSA", "1"},
    {"LLMS_DS4_Q4G_KSP", "1"},
    {"LLMS_DS4_Q4G_KSPLIT_BY_SHAPE", "5120:1280=8;5120:512=16;5120:32=32;2304:5120=4;8192:5120=4"},
    {"LLMS_DS4_Q4G_KSPLIT_DEFAULT", "4"},
    {"LLMS_DS4_Q4G_KSRB5", "1"},
    {"LLMS_DS4_Q4G_PF", "1"},
    {"LLMS_DS4_Q4G_PF2", "1"},
    {"LLMS_DS4_Q4G_PF3", "2"},
    {"LLMS_DS4_Q4G_RB", "5"},
    {"LLMS_DS4_Q4G_XT", "1"},
    {"LLMS_DS4_Q4L", "pack/dense_q4l_fq4both_q4s8e.idx"},
    {"LLMS_DS4_Q4L_DSP", "pack"},
    {"LLMS_DS4_Q4L_K2DUAL", "1"},
    {"LLMS_DS4_Q4L_KGX", "1"},
    {"LLMS_DS4_Q4L_KGX8", "1"},
    {"LLMS_DS4_Q4L_NR0", "8"},
    {"LLMS_DS4_Q4L_NR0_K34", "1"},
    {"LLMS_DS4_Q4L_RSG", "4"},
    {"LLMS_DS4_Q4S8", "1"},
    {"LLMS_DS4_QKA_IDLE", "1"},
    {"LLMS_DS4_QUEUE_LAYERS", "1"},
    {"LLMS_DS4_R0PF", "0"},
    {"LLMS_DS4_R0PF_DEC", "16"},
    {"LLMS_DS4_RAGGED_AO", "1"},
    {"LLMS_DS4_RAGGED_Q", "1"},
    {"LLMS_DS4_RAGQ_S1_RSG", "1:8"},
    {"LLMS_DS4_RAGQ_S2_RSG", "8"},
    {"LLMS_DS4_RB_ASYNC", "skip"},
    {"LLMS_DS4_REDU12", "1"},
    {"LLMS_DS4_RESCUE_GATE", "0.35:5"},
    {"LLMS_DS4_RINGPRE", "1"},
    {"LLMS_DS4_ROPE_TAB", "1"},
    {"LLMS_DS4_ROUTER41", "1"},
    {"LLMS_DS4_ROUTER41_ROWS", "1"},
    {"LLMS_DS4_ROUTER_MX8", "1"},
    {"LLMS_DS4_ROUTER_MX8K", "1"},
    {"LLMS_DS4_ROUTE_FILL", "1"},
    {"LLMS_DS4_ROUTE_WNORM", "1"},
    {"LLMS_DS4_ROUTING", "bonus"},
    {"LLMS_DS4_ROWS256", "256"},
    {"LLMS_DS4_ROWS_T4", "2"},
    {"LLMS_DS4_SERVE_FAST", "1"},
    {"LLMS_DS4_SHARE_SCRATCH", "1"},
    {"LLMS_DS4_SHM_CACHE", "1"},
    {"LLMS_DS4_SHM_KEEP_BUILDS", "1"},
    {"LLMS_DS4_SHORT_PREFILL", "1000000"},
    {"LLMS_DS4_SHORT_PREFILL_MAXPOS", "0"},
    {"LLMS_DS4_SLAB_ONLY", "1"},
    {"LLMS_DS4_SP_BATON", "0"},
    {"LLMS_DS4_SP_COLD", "2,20"},
    {"LLMS_DS4_SP_PUB256", "1"},
    {"LLMS_DS4_SP_ROWS", "256"},
    {"LLMS_DS4_SP_TAIL", "0"},
    {"LLMS_DS4_SP_VROWS", "4"},
    {"LLMS_DS4_SUB_DROP", "1"},
    {"LLMS_DS4_T4PF", "1"},
    {"LLMS_DS4_TK_IDXORD", "1"},
    {"LLMS_DS4_V41_ROWS_ATTN", "1"},
    {"LLMS_DS4_VPIPE", "2"},
    {"LLMS_DS4_VPIPE_FIRST", "1"},
    {"LLMS_DS4_IX_ONCE", "1"},
};
__attribute__((constructor)) static void llms_adopted_defaults(void) {
    const char *off = getenv("LLMS_DS4_NO_ADOPTED");
    if (off && *off && *off != '0') return;
    for (size_t i=0; i<sizeof ds4_defaults/sizeof ds4_defaults[0]; ++i)
        setenv(ds4_defaults[i][0],ds4_defaults[i][1],0);
}
void llms_adopted_engine_defaults(ds4_engine_options *e) {
    if (e && !getenv("LLMS_DS4_1214_FIT")) ds4_apply_pack(e);
    const char *off = getenv("LLMS_DS4_NO_ADOPTED"), *gib = getenv("LLMS_DS4_EXPERT_CACHE_GIB");
    if ((off && *off && *off != '0') || !e || !gib || !*gib) return;
    e->ssd_streaming = true;
    const double g = atof(gib); const unsigned long long b = DS4_TRIPLE_BYTES;
    if (!e->ssd_streaming_cache_bytes && g > 0.0 && b > 0ull) {
        extern void ds4m1_auto_slots(uint64_t);
        if (!e->ssd_streaming_cache_experts)
            e->ssd_streaming_cache_experts = (uint32_t)((g * 1073741824.0) / (double)b);
        else if (!getenv("LLMS_DS4_1214_ORDER")) return;
        ds4m1_auto_slots(b);
    }
}

#include <limits.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
static char root[PATH_MAX];
__attribute__((constructor)) static void ds4m1_resolve_repo_paths(void) {
    const char *ar = getenv("DS4_ASSET_ROOT");
    if (ar && *ar) { if (!realpath(ar, root)) return; }
    else {
#if defined(__APPLE__)
        char exe[PATH_MAX]; uint32_t n = sizeof exe;
        if (_NSGetExecutablePath(exe, &n) || !realpath(exe, root)) return;
#else
        return;
#endif
        char *sl = strrchr(root, '/'); if (!sl) return; *sl = 0;
    }
    char lanes[PATH_MAX];
    if(snprintf(lanes,sizeof lanes,"%s/lanes.txt",root)<(int)sizeof lanes)
        setenv("LLMS_DS4_PSO_MAXT",lanes,0);
}

#include "pack_options.inc"

const char ds4_packed_source[65]=DS4_PACKED_SOURCE;

static bool pack_override(const char *names, const char *key) {
    const size_t n=strlen(key);
    while (names && *names) {
        const size_t k=strcspn(names,",");
        if (k==n && !memcmp(names,key,n)) return true;
        names+=k;
        if (*names) ++names;
    }
    return false;
}
int ds4_apply_pack(ds4_engine_options *e) {
    if (!e || !e->model_path) return 0;
    const char *arg=e->model_path;
    char loc[PATH_MAX], dir[PATH_MAX], val[PATH_MAX];
    static char target[PATH_MAX];
    if (!strcmp(arg,"ds4flash.gguf")) {
        arg=getenv("DEEPSEEK_MODEL_DIR");
        if (!arg || !*arg) {
            if (snprintf(loc,sizeof loc,"%s/../models/deepseek_1214",root)>=(int)sizeof loc) return 0;
            if (access(loc,F_OK) && snprintf(loc,sizeof loc,"%s/../../models/deepseek_1214",root)>=(int)sizeof loc) return 0;
            arg=loc;
        }
    }
    const bool named=arg==e->model_path;
    if (realpath(arg,dir)) {
        char *slash=strrchr(dir,'/');
        if (slash && !strcmp(slash+1,DS4_1214_FILE)) *slash=0;
        if (snprintf(target,sizeof target,"%s/%s",dir,DS4_1214_FILE)>=(int)sizeof target) *target=0;
    }
    if (access(target,R_OK)) {
        if (named) return 0;
        fprintf(stderr,"The model is not in %s. 'make deepseek-setup' in the repository fetches it; if it lies elsewhere, DEEPSEEK_MODEL_DIR names the directory.\n",arg);
        exit(1);
    }
    e->model_path=target;
    e->ssd_streaming=true;
    const char *inherited=getenv("LLMS_DS4_1214_FIT");
    if(inherited && *inherited && !strncmp(dir,inherited,strlen(dir)) &&
       !strcmp(inherited+strlen(dir),"/FIRwide"))return 1;

    setenv("LLMS_DS4_SHM_CACHE","1",0);
    setenv("LLMS_DS4_SHM_KEEP_BUILDS","1",0);
    for (size_t i=0;i<sizeof pack_options/sizeof *pack_options;i++) {
        const char *key=pack_options[i].name;
        const char *v=pack_options[i].value;
        if (!v) continue;
        { const char *mine=getenv("LLMS_DS4_KEEP_ENV"); if (pack_override(mine,key) && getenv(key)) continue; }
        if (v[0]=='@') {
            int n=snprintf(val,sizeof val,"%s%s",dir,v+1);
            if (n<0 || n>=(int)sizeof val) { perror("1214 pack path");exit(2); }
            v=val;
        }
        if (!strcmp(key,"LLMS_DS4_DSP41_SHORT") && access(v,R_OK)) {
            perror(v); exit(2);
        }
        setenv(key,v,1);
    }
    return 1;
}

