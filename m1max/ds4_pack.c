#include "ds4.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int ds4_apply_pack(ds4_engine_options *e);
#if defined(__APPLE__)
extern int holds_engine_lock(void);
__attribute__((used)) int (*const memguard_required)(void) = holds_engine_lock;
#endif

#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <sys/time.h>
#include <pthread.h>
#include <mach-o/dyld.h>
#include <stdatomic.h>
#include <dlfcn.h>
#define LLMS_PROF_CAP (1u << 18)
#define LLMS_PROF_DEPTH 16
#define LLMS_PROF_THREADS 64
static uint64_t llms_prof_pc[LLMS_PROF_CAP][LLMS_PROF_DEPTH]; static uint8_t llms_prof_thread[LLMS_PROF_CAP]; static atomic_uint llms_prof_n;
static pthread_t llms_prof_tid[LLMS_PROF_THREADS]; static char llms_prof_tname[LLMS_PROF_THREADS][32]; static atomic_uint llms_prof_nthreads; static const char *llms_prof_path;
static int llms_prof_ok_ptr(uint64_t p) { return p && !(p & 7u) && p > 0x100000000ull && p < 0x0000800000000000ull; }
static void llms_prof_handler(int sig, siginfo_t *si, void *ucv) {
    (void)sig; (void)si; const unsigned k = atomic_fetch_add_explicit(&llms_prof_n, 1u, memory_order_relaxed); if (k >= LLMS_PROF_CAP) return;
    ucontext_t *uc = (ucontext_t *)ucv; uint64_t pc = 0, fp = 0, lr = 0;
#if defined(__arm64__) || defined(__aarch64__)
    if (uc && uc->uc_mcontext) { pc = (uint64_t)__darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss); fp = (uint64_t)__darwin_arm_thread_state64_get_fp(uc->uc_mcontext->__ss); lr = (uint64_t)__darwin_arm_thread_state64_get_lr(uc->uc_mcontext->__ss); }
#endif
    const pthread_t me = pthread_self(); const uint64_t hi = (uint64_t)pthread_get_stackaddr_np(me), lo = hi - (uint64_t)pthread_get_stacksize_np(me);
    uint64_t *out = llms_prof_pc[k]; out[0] = pc; out[1] = lr; int d = 2;
    while (d < LLMS_PROF_DEPTH && llms_prof_ok_ptr(fp) && fp >= lo && fp + 16u <= hi) { const uint64_t *f = (const uint64_t *)fp; out[d++] = f[1]; const uint64_t nfp = f[0]; if (nfp <= fp) break; fp = nfp; }
    while (d < LLMS_PROF_DEPTH) out[d++] = 0;
    unsigned n = atomic_load_explicit(&llms_prof_nthreads, memory_order_acquire), t = 0;
    for (; t < n && t < LLMS_PROF_THREADS; t++) if (llms_prof_tid[t] == me) break;
    if (t >= n && n < LLMS_PROF_THREADS) { t = atomic_fetch_add_explicit(&llms_prof_nthreads, 1u, memory_order_acq_rel); if (t < LLMS_PROF_THREADS) { llms_prof_tid[t] = me; pthread_getname_np(me, llms_prof_tname[t], sizeof llms_prof_tname[t]); } else t = LLMS_PROF_THREADS - 1; }
    llms_prof_thread[k] = (uint8_t)(t < LLMS_PROF_THREADS ? t : LLMS_PROF_THREADS - 1);
}
static int llms_prof_cmp(const void *a, const void *b) { const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static void llms_prof_write(void) {
    struct itimerval off = {{0, 0}, {0, 0}}; setitimer(ITIMER_PROF, &off, NULL);
    FILE *f = fopen(llms_prof_path, "wb"); if (!f) return;
    unsigned n = atomic_load(&llms_prof_n); if (n > LLMS_PROF_CAP) n = LLMS_PROF_CAP; unsigned nt = atomic_load(&llms_prof_nthreads); if (nt > LLMS_PROF_THREADS) nt = LLMS_PROF_THREADS;
    const uint64_t slide = (uint64_t)_dyld_get_image_vmaddr_slide(0); const uint32_t hdr[4] = { 0x3352504Cu, n, nt, LLMS_PROF_DEPTH };
    fwrite(hdr, sizeof hdr, 1, f); fwrite(&slide, sizeof slide, 1, f);
    for (unsigned t = 0; t < nt; t++) { char nm[32] = {0}; memcpy(nm, llms_prof_tname[t], sizeof nm); fwrite(nm, 1, sizeof nm, f); }
    fwrite(llms_prof_thread, 1, n, f); fwrite(llms_prof_pc, sizeof llms_prof_pc[0], n, f);
    uint64_t *u = (uint64_t *)malloc((size_t)n * LLMS_PROF_DEPTH * sizeof(uint64_t)); size_t m = 0;
    if (u) { for (unsigned k = 0; k < n; k++) for (int d = 0; d < LLMS_PROF_DEPTH; d++) if (llms_prof_pc[k][d]) u[m++] = llms_prof_pc[k][d] | (d ? 0ull : 0x8000000000000000ull);
             qsort(u, m, sizeof *u, llms_prof_cmp); size_t w = 0; for (size_t i = 0; i < m; i++) if (!w || u[i] != u[w - 1]) u[w++] = u[i]; m = w; }
    const uint32_t cnt = (uint32_t)m; fwrite(&cnt, 4, 1, f);
    for (size_t i = 0; i < m; i++) {
        const int leaf = (u[i] >> 63) != 0; const uint64_t addr = u[i] & 0x7fffffffffffffffull, q = leaf ? addr : addr - 1u;
        Dl_info di; memset(&di, 0, sizeof di); const char *img = "", *sym = ""; uint32_t off = 0;
        if (dladdr((const void *)q, &di)) { if (di.dli_fname) { img = strrchr(di.dli_fname, '/'); img = img ? img + 1 : di.dli_fname; } if (di.dli_sname) { sym = di.dli_sname; off = (uint32_t)(q - (uint64_t)di.dli_saddr); } }
        const uint16_t li = (uint16_t)strnlen(img, 200), ls = (uint16_t)strnlen(sym, 400);
        fwrite(&u[i], 8, 1, f); fwrite(&li, 2, 1, f); fwrite(img, 1, li, f); fwrite(&ls, 2, 1, f); fwrite(sym, 1, ls, f); fwrite(&off, 4, 1, f);
    }
    free(u); fclose(f);
}
__attribute__((constructor)) static void llms_prof_init(void) {
    const char *p = getenv("LLMS_DS4_PROF"); if (!p || !*p) return;
    llms_prof_path = strdup(p);
    { const pthread_t me = pthread_self(); llms_prof_tid[0] = me; snprintf(llms_prof_tname[0], sizeof llms_prof_tname[0], "main"); atomic_store(&llms_prof_nthreads, 1u); }
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = llms_prof_handler; sa.sa_flags = SA_SIGINFO | SA_RESTART; sigemptyset(&sa.sa_mask); sigaction(SIGPROF, &sa, NULL);
    struct itimerval it = {{0, 1000}, {0, 1000}}; setitimer(ITIMER_PROF, &it, NULL);
    atexit(llms_prof_write);
}
#include <dlfcn.h>
static void llms_prof_wr(const char *b) { size_t n = strlen(b); while (n) { ssize_t w = write(2, b, n); if (w <= 0) break; b += w; n -= (size_t)w; } }
static void llms_prof_crash(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = (ucontext_t *)ucv; uint64_t pc = 0, lr = 0, fp = 0; char b[512], nm[64] = {0};
#if defined(__arm64__) || defined(__aarch64__)
    if (uc && uc->uc_mcontext) { pc = (uint64_t)__darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss); lr = (uint64_t)__darwin_arm_thread_state64_get_lr(uc->uc_mcontext->__ss); fp = (uint64_t)__darwin_arm_thread_state64_get_fp(uc->uc_mcontext->__ss); }
#endif
    pthread_getname_np(pthread_self(), nm, sizeof nm);
    snprintf(b, sizeof b, "llms prof crash: signal %d code %d addr %p thread '%s' pc 0x%llx lr 0x%llx fp 0x%llx slide 0x%llx\n", sig, si ? si->si_code : 0, si ? si->si_addr : NULL, nm,
             (unsigned long long)pc, (unsigned long long)lr, (unsigned long long)fp, (unsigned long long)_dyld_get_image_vmaddr_slide(0)); llms_prof_wr(b);
    uint64_t fr[26]; int nf = 0; fr[nf++] = pc; fr[nf++] = lr;
    for (int d = 0; d < 24 && llms_prof_ok_ptr(fp); d++) { const uint64_t *f = (const uint64_t *)fp; fr[nf++] = f[1]; const uint64_t nfp = f[0]; if (nfp <= fp) break; fp = nfp; }
    for (int i = 0; i < nf; i++) {
        Dl_info di; memset(&di, 0, sizeof di); const char *img = "?", *sym = "?"; uint64_t off = 0;
        if (fr[i] && dladdr((const void *)fr[i], &di)) { if (di.dli_fname) { img = strrchr(di.dli_fname, '/'); img = img ? img + 1 : di.dli_fname; } if (di.dli_sname) { sym = di.dli_sname; off = fr[i] - (uint64_t)di.dli_saddr; } }
        snprintf(b, sizeof b, "llms prof crash:   #%02d 0x%llx %s %s+%llu\n", i, (unsigned long long)fr[i], img, sym, (unsigned long long)off); llms_prof_wr(b);
    }
}
__attribute__((constructor)) static void llms_prof_crash_init(void) {
    const char *p = getenv("LLMS_DS4_PROF"); if (!p || !*p) return;
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = llms_prof_crash; sa.sa_flags = SA_SIGINFO | SA_RESETHAND; sigemptyset(&sa.sa_mask);
    const int sigs[5] = { SIGTRAP, SIGSEGV, SIGBUS, SIGILL, SIGABRT }; for (int i = 0; i < 5; i++) sigaction(sigs[i], &sa, NULL);
    char b[160]; snprintf(b, sizeof b, "llms: prof crash reporter on (main image slide 0x%llx)\n", (unsigned long long)_dyld_get_image_vmaddr_slide(0)); llms_prof_wr(b);
}

#include <stdlib.h>
#include <string.h>
#include "ds4.h"
#include <stdio.h>
#include <stdint.h>
#include <dlfcn.h>
extern char **environ;
#define LLMS_EA_N 4096
static char *llms_ea_name[LLMS_EA_N]; static char *llms_ea_val[LLMS_EA_N]; static uint32_t llms_ea_vgen[LLMS_EA_N];
static uint32_t llms_ea_gen = 1; static volatile int llms_ea_lk;
static uint32_t llms_ea_h(const char *s) { uint32_t h = 2166136261u; while (*s) h = (h ^ (uint8_t)*s++) * 16777619u; return h; }
static char *llms_ea_scan(const char *name) {
    const size_t n = strlen(name);
    if (environ) for (char **e = environ; *e; e++) if (!strncmp(*e, name, n) && (*e)[n] == '=') return *e + n + 1;
    return NULL;
}
int setenv(const char *name, const char *value, int overwrite) {
    static int (*real)(const char *, const char *, int); if (!real) real = (int (*)(const char *, const char *, int))dlsym(RTLD_NEXT, "setenv");
    const int r = real(name, value, overwrite); __atomic_add_fetch(&llms_ea_gen, 1, __ATOMIC_SEQ_CST); return r;
}
char *getenv(const char *name) {
    if (!name) return NULL;
    if (strncmp(name, "LLMS_", 5) && strncmp(name, "DS4_", 4)) return llms_ea_scan(name);
    const uint32_t g = __atomic_load_n(&llms_ea_gen, __ATOMIC_ACQUIRE), h0 = llms_ea_h(name) & (LLMS_EA_N - 1);
    for (uint32_t k = 0, h = h0; k < LLMS_EA_N; k++, h = (h + 1) & (LLMS_EA_N - 1)) {
        const char *nm = __atomic_load_n(&llms_ea_name[h], __ATOMIC_ACQUIRE);
        if (!nm) break;
        if (!strcmp(nm, name)) {
            if (__atomic_load_n(&llms_ea_vgen[h], __ATOMIC_ACQUIRE) == g) return __atomic_load_n(&llms_ea_val[h], __ATOMIC_RELAXED);
            break;
        }
    }
    char *v = llms_ea_scan(name);
    while (__atomic_exchange_n(&llms_ea_lk, 1, __ATOMIC_ACQUIRE)) { }
    for (uint32_t k = 0, h = h0; k < LLMS_EA_N; k++, h = (h + 1) & (LLMS_EA_N - 1)) {
        if (!llms_ea_name[h]) { llms_ea_val[h] = v; __atomic_store_n(&llms_ea_vgen[h], g, __ATOMIC_RELEASE); __atomic_store_n(&llms_ea_name[h], strdup(name), __ATOMIC_RELEASE); break; }
        if (!strcmp(llms_ea_name[h], name)) { __atomic_store_n(&llms_ea_val[h], v, __ATOMIC_RELAXED); __atomic_store_n(&llms_ea_vgen[h], g, __ATOMIC_RELEASE); break; }
    }
    __atomic_store_n(&llms_ea_lk, 0, __ATOMIC_RELEASE);
    return v;
}

const char ds4_adopted_cache_gib[] = "38.225";
static const char *const ds4_defaults[][2] = {
    {"LLMS_DS4_EXPERT_CACHE_GIB", ds4_adopted_cache_gib},
    {"DS4_METAL_ARGSORT_SOURCE", "@repo/metal/argsort.metal"},
    {"DS4_METAL_DENSE_SOURCE", "@repo/metal/dense.metal"},
    {"DS4_METAL_DISABLE_QUEUE_KEEPALIVE", "0"},
    {"DS4_METAL_DISABLE_STREAMING_PREFILL_CACHE_SEED", "1"},
    {"DS4_METAL_DISABLE_V41_BATCH_TOPK", "1"},
    {"DS4_METAL_DISABLE_V41_WIDE_CHUNK", "1"},
    {"DS4_METAL_DSV41_SOURCE", "@repo/metal/dsv41.metal"},
    {"DS4_METAL_DSV4_HC_SOURCE", "@repo/metal/dsv4_hc.metal"},
    {"DS4_METAL_DSV4_MISC_SOURCE", "@repo/metal/dsv4_misc.metal"},
    {"DS4_METAL_MOE_SOURCE", "@repo/metal/moe.metal"},
    {"DS4_METAL_NORM_SOURCE", "@repo/metal/norm.metal"},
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
    {"LLMS_DS4_DOWN_G32", "pack/g32_down_fw20.bin"},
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
    {"LLMS_DS4_EXPERT_CACHE_SLOT_BYTES", "10010624"},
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
    {"LLMS_DS4_GATEUP_BS64", "pack/bs64_gateup_fw20.bin"},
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
    {"LLMS_DS4_PSO_MAXT", "@repo/metal/threads.txt"},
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
__attribute__((constructor(102))) static void llms_maxdec_profile(void) {
    const char *md = getenv("LLMS_DS4_MAXDEC"); if (!md || !*md || *md == '0') return;
    setenv("LLMS_DS4_CED_SP", "suffix", 0); setenv("LLMS_DS4_APPEND_ROUTE_POLICY", "0", 0);
}
__attribute__((constructor)) static void llms_adopted_defaults(void) {
    const char *off = getenv("LLMS_DS4_NO_ADOPTED");
    if (off && *off && *off != '0') return;
    for (size_t i=0; i<sizeof ds4_defaults/sizeof ds4_defaults[0]; ++i)
        setenv(ds4_defaults[i][0],ds4_defaults[i][1],0);
}
void llms_adopted_engine_defaults(ds4_engine_options *e) {
    if (e && !getenv("LLMS_DS4_1214_BANK")) ds4_apply_pack(e);
    const char *off = getenv("LLMS_DS4_NO_ADOPTED"), *old = getenv("LLMS_DS4_ADOPTED_SSD_CACHE"), *gib = getenv("LLMS_DS4_EXPERT_CACHE_GIB"), *sb = getenv("LLMS_DS4_EXPERT_CACHE_SLOT_BYTES");
    if (old && *old) { fprintf(stderr, "llms: REFUSING TO RUN -- LLMS_DS4_ADOPTED_SSD_CACHE (a slot COUNT) is retired: the expert cache is a BYTE budget, LLMS_DS4_EXPERT_CACHE_GIB "
                                   "(the slot count is derived from it). (exit 78)\n"); _exit(78); }
    if ((off && *off && *off != '0') || !e || !gib || !*gib || !sb || !*sb) return;
    e->ssd_streaming = true;
    const double g = atof(gib); const unsigned long long b = strtoull(sb, NULL, 10);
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
    for (int changed = 1; changed; ) {
        changed = 0;
        for (char **e = environ; e && *e; e++) {
            const char *eq = strchr(*e, '='); if (!eq || strncmp(eq + 1, "@repo/", 6)) continue;
            char name[256], val[PATH_MAX]; const size_t nl = (size_t)(eq - *e); if (nl >= sizeof name) continue;
            memcpy(name, *e, nl); name[nl] = 0; snprintf(val, sizeof val, "%s/%s", root, eq + 7);
            setenv(name, val, 1); changed = 1; break;
        }
    }
}

#include "pack_options.inc"
typedef char packed_digest_length[(sizeof DS4_PACKED_SOURCE == 65) ? 1 : -1];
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
    const char *bank=getenv("LLMS_DS4_1214_BANK"); if (bank) return *bank!=0;
    const char *arg=e->model_path;
    char loc[PATH_MAX], dir[PATH_MAX], val[PATH_MAX];
    static char target[PATH_MAX];
    if (!strcmp(arg,"ds4flash.gguf") && access(arg,F_OK) && *root) {
        if (snprintf(loc,sizeof loc,"%s/../models/deepseek_1214",root)>=(int)sizeof loc) return 0;
            if (access(loc,F_OK) && snprintf(loc,sizeof loc,"%s/../../models/deepseek_1214",root)>=(int)sizeof loc) return 0;
        arg=loc;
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

#include <dirent.h>
const char *ds4_pack_vision_file(void) {
    static char file[PATH_MAX];
    char dir[PATH_MAX];
    const char *fit = getenv("LLMS_DS4_1214_FIT");
    if (*file) return file;
    if (!fit || !*fit || snprintf(dir, sizeof dir, "%s/../vision", fit) >= (int)sizeof dir) return NULL;
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) {
        const size_t n = strlen(e->d_name);
        if (n > 5 && e->d_name[0] != '.' && !strcmp(e->d_name + n - 5, ".gguf") && !*file &&
            snprintf(file, sizeof file, "%s/%s", dir, e->d_name) >= (int)sizeof file) *file = 0;
    }
    if (d) closedir(d);
    char magic[4] = {0};
    FILE *f = *file ? fopen(file, "rb") : NULL;
    const int whole = f && fread(magic, 1, 4, f) == 4 && !memcmp(magic, "GGUF", 4) && !fseeko(f, 0, SEEK_END) && ftello(f) > 500000000;
    if (f) fclose(f);
    if (!whole) *file = 0;
    return *file ? file : NULL;
}

extern int ds4_keep_experts;
void ds4_pack_defaults(ds4_engine_options *e) {
    static bool done;
    llms_adopted_engine_defaults(e);
    if (done) return;
    done = true;
    if (!e->vision_path || !e->vision_path[0]) e->vision_path = ds4_pack_vision_file();
    ds4_keep_experts = e->keep_experts;
    if (!e->wait_for_every_expert) return;
    static const char *const every[][2] = {
        {"LLMS_DS4_ROUTING", "exact"}, {"LLMS_DS4_DECODE_ROUTE", "0"}, {"LLMS_DS4_DECODE_ROUTE_LATE", "0"},
        {"LLMS_DS4_PREFILL_ROUTE", "0"}, {"LLMS_DS4_APPEND_ROUTE_POLICY", "0"}, {"LLMS_DS4_TEAM", "6"},
        {"LLMS_DS4_TILE_TEAM", "6"}, {"LLMS_DS4_READ_PAID", "0"}, {"LLMS_DS4_PROMPT_PRICE", "0"},
        {"LLMS_DS4_UPPER_PRICE", "0"}, {"LLMS_DS4_BEHIND", "0"},
    };
    for (size_t i = 0; i < sizeof every / sizeof *every; i++) setenv(every[i][0], every[i][1], 1);
}
