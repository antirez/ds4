/*
 * Vulkan backend for DwarfStar on Linux/Apple Silicon, built for the Aurora
 * stack: the linux-aurora kernel and the Borealis Mesa Vulkan driver.
 *
 * Implements the shared GPU API used by the standard ds4 engine. Qwen Q2
 * inference uses GPU kernels and coherent unified-memory slabs; weight
 * formats without a shader use CPU reference operations.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <vulkan/vulkan.h>

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "ds4_vulkan.h"
#include "ds4_qwen_refit.h"
#include "vulkan/iq2_tables.h"

#define DS4_VK_ALIGN 256u
#define DS4_VK_SLAB_MIN (64ull << 20)
/* Row batch for split-key attention partials (1.5 MiB per Qwen3.8 row). */
#define DS4_VK_ATTN_PART_ROWS 64u
#define DS4_VK_PROFILE_DISPATCHES 2048u
#define DS4_VK_RING 4u
#define DS4_VK_UPLOAD_CHUNK (8u << 20)
#define DS4_VK_UPLOAD_READERS 8u
#define DS4_VK_STREAM_READERS 8u
#define DS4_VK_STREAM_WAVE 32u

typedef struct VkRange {
    uint64_t offset;
    uint64_t size;
    struct VkRange *next;
} VkRange;

typedef struct VkSlab {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceAddress address;
    uint8_t *map;
    uint64_t size;
    VkRange *free_list;
    struct VkSlab *next;
} VkSlab;

struct ds4_gpu_tensor {
    VkSlab *slab;
    uint64_t offset;
    uint64_t size;
    uint64_t alloc_size;
    VkDeviceAddress address;
    int owns;
};

typedef struct { uint64_t offset, size, packed; } VkModelSpan;

typedef struct {
    VkModelSpan *spans;
    uint32_t span_count;
    void *host;
    VkDeviceAddress address;
    uint64_t size;
    VkSlab *slab;
} VkModelMap;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkPhysicalDeviceVulkan12Features f12;
    VkPhysicalDeviceVulkan13Features f13;
    VkPhysicalDevice16BitStorageFeatures f16s;
    VkPhysicalDeviceSubgroupProperties subgroup;
    VkPhysicalDeviceFeatures core;
    uint32_t max_shared_mem;
    int coop_mat_f16;
    int coop_mat_f32;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool command_pool;
    VkFence fences[DS4_VK_RING];
    VkCommandBuffer cmdbufs[DS4_VK_RING];
    int inflight[DS4_VK_RING];
    uint64_t ring_epoch[DS4_VK_RING];
    uint64_t submit_epoch;
    uint64_t completed_epoch;
    uint32_t ring_idx;
    VkCommandBuffer commands;
    VkPipeline bound_pipeline;
    int recording;
    uint32_t command_count;
    uint32_t power_batch_limit;
    double power_busy_start_sec;
    double power_last_end_sec;
    double power_debt_sec;
    VkDeviceAddress dirty_lo[32];
    VkDeviceAddress dirty_hi[32];
    uint32_t n_dirty;
    VkDeviceAddress read_lo[32];
    VkDeviceAddress read_hi[32];
    uint32_t n_read;
    int dirty_all;
    int dirty_transfer;
    VkQueryPool profile_pool;
    uint32_t profile_count, timestamp_bits;
    uint32_t profile_pipelines[DS4_VK_PROFILE_DISPATCHES];
    double profile_wait_ms;
    uint64_t profile_submits;
} VkCtx;

static VkCtx g_vk;
static int g_initialized;
static VkSlab *g_slabs;
static VkModelMap *g_model_maps;
static uint32_t g_model_map_count;
static const void *g_model_map_host;
static VkDeviceAddress g_model_map_addr;
static uint64_t g_model_map_size;
static int g_model_map_flat;
static int g_decode_fusions_cached = -1;
static ds4_gpu_tensor *g_iq2_tables;
static ds4_gpu_tensor *g_rope_gpu;
static ds4_gpu_tensor *g_attn_partial;
static ds4_gpu_tensor *g_indexer_scores;
static ds4_gpu_tensor *g_moe_work;
static int g_model_fd = -1;
static int g_commands_active;
static int g_power_percent = 100;
static float *g_rope_freq;
static uint32_t g_rope_pairs;
static float g_rope_mscale = 1.0f;
static void expert_cache_cleanup(void);
static void vk_cleanup_pipelines(void);
static int vk_submit_pending(void);

int ds4_vulkan_set_power(int percent) {
    if (percent < 1 || percent > 100) return 1;
    if (!vk_submit_pending()) return 1;
    g_power_percent = percent;
    g_vk.power_batch_limit = 64u;
    g_vk.power_busy_start_sec = 0.0;
    g_vk.power_last_end_sec = 0.0;
    g_vk.power_debt_sec = 0.0;
    return 0;
}
static VkDeviceAddress model_address(const void *map, uint64_t size, uint64_t offset, uint64_t bytes);
static void vk_repack_evict_map(const void *map);
static void vk_repack_clear_all(void);

static void vk_die(const char *what, VkResult r) {
    fprintf(stderr, "ds4 vulkan: %s failed: %d\n", what, (int)r);
    exit(1);
}

#define VK_CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) vk_die(#x, r_); } while (0)

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

static uint32_t find_memory_type(uint32_t bits, VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred) {
    for (uint32_t i = 0; i < g_vk.mem_props.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = g_vk.mem_props.memoryTypes[i].propertyFlags;
        if ((f & required) != required) continue;
        if ((f & preferred) == preferred) return i;
    }
    for (uint32_t i = 0; i < g_vk.mem_props.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        if ((g_vk.mem_props.memoryTypes[i].propertyFlags & required) == required)
            return i;
    }
    return UINT32_MAX;
}

static int vk_read_sysfs_u64(const char *path, uint64_t *out) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    char buf[64];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    char *end = NULL;
    unsigned long long v = strtoull(buf, &end, 10);
    if (end == buf) return 0;
    *out = (uint64_t)v;
    return 1;
}

static int vk_read_mem_available(uint64_t *out) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    int ok = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long kib = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
            *out = (uint64_t)kib * 1024ull;
            ok = 1;
            break;
        }
    }
    fclose(f);
    return ok;
}

/* On heterogeneous ARM64 / Apple Silicon systems (e.g. M1 Max with 2 Icestorm
 * E-cores and 8 Firestorm P-cores), Linux EAS places low-duty-cycle GPU submit
 * threads onto E-cores. On dev-2, dev_inline_submit runs synchronously on the
 * submitting thread while dev_rx_fastpath already runs completions on P-cores.
 * Pinning the host thread to P-cores (intersected with any caller taskset)
 * cuts stage + encode + inline-submit latency by >2x. */
static void vk_pin_performance_cores(void) {
    const char *env = getenv("DS4_VK_NO_PCORE_PIN");
    if (env && env[0] && strcmp(env, "0") != 0) return;
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
    uint64_t cap[CPU_SETSIZE];
    uint64_t max_cap = 0, min_cap = UINT64_MAX;
    int n_found = 0;
    for (int i = 0; i < CPU_SETSIZE; i++) {
        cap[i] = 0;
        if (!CPU_ISSET(i, &cur)) continue;
        char p1[128], p2[128];
        snprintf(p1, sizeof(p1), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        snprintf(p2, sizeof(p2), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        uint64_t v = 0;
        if (!vk_read_sysfs_u64(p1, &v) && !vk_read_sysfs_u64(p2, &v)) continue;
        cap[i] = v;
        if (v > max_cap) max_cap = v;
        if (v < min_cap) min_cap = v;
        n_found++;
    }
    if (n_found < 2 || max_cap == 0 || min_cap == max_cap) return;
    cpu_set_t pcores;
    CPU_ZERO(&pcores);
    int n_pcores = 0;
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (cap[i] == max_cap) {
            CPU_SET(i, &pcores);
            n_pcores++;
        }
    }
    if (n_pcores > 0) (void)sched_setaffinity(0, sizeof(pcores), &pcores);
}

/* The last failed allocation, for callers whose stderr is hidden (the agent
 * TUI). Cleared when taken. */
static char g_alloc_error[320];

int ds4_vulkan_take_alloc_error(char *buf, size_t len) {
    const int had = g_alloc_error[0] != '\0';
    if (had && buf && len) snprintf(buf, len, "%s", g_alloc_error);
    g_alloc_error[0] = '\0';
    return had;
}

static VkSlab *slab_create(uint64_t want) {
    uint64_t size = align_up(want ? want : DS4_VK_SLAB_MIN, 4096);
    VkSlab *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(g_vk.device, &bci, NULL, &s->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_vk.device, s->buffer, &req);
    uint32_t mt = find_memory_type(req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        fprintf(stderr, "ds4 vulkan: no host-visible coherent memory type\n");
        exit(1);
    }
    uint64_t used = 0;
    for (VkSlab *p = g_slabs; p; p = p->next) used += p->size;
    for (uint32_t i = 0; i < g_model_map_count; i++) used += g_model_maps[i].slab->size;
    uint64_t heap = g_vk.mem_props.memoryHeaps[g_vk.mem_props.memoryTypes[mt].heapIndex].size;
    if (req.size > heap || used > heap - req.size) {
        snprintf(g_alloc_error, sizeof(g_alloc_error),
                 "%.2f GiB allocation exceeds the %.2f GiB GPU heap (%.2f GiB in use); "
                 "lower --ctx or --prefill-chunk",
                 req.size / 1073741824.0, heap / 1073741824.0, used / 1073741824.0);
        fprintf(stderr, "ds4 vulkan: %s\n", g_alloc_error);
        vkDestroyBuffer(g_vk.device, s->buffer, NULL);
        free(s);
        return NULL;
    }
    VkMemoryAllocateFlagsInfo af = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &af,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    VkResult alloc_r = vkAllocateMemory(g_vk.device, &ai, NULL, &s->memory);
    if (alloc_r == VK_ERROR_OUT_OF_DEVICE_MEMORY || alloc_r == VK_ERROR_OUT_OF_HOST_MEMORY) {
        uint64_t avail = 0;
        if (vk_read_mem_available(&avail)) {
            snprintf(g_alloc_error, sizeof(g_alloc_error),
                     "%.2f GiB allocation failed (out of memory; %.2f GiB in use, "
                     "%.2f GiB GPU heap, %.2f GiB system RAM available); free memory, use --ssd-streaming, "
                     "or lower --ctx / --prefill-chunk",
                     req.size / 1073741824.0, used / 1073741824.0,
                     heap / 1073741824.0, avail / 1073741824.0);
        } else {
            snprintf(g_alloc_error, sizeof(g_alloc_error),
                     "%.2f GiB allocation failed (out of memory; %.2f GiB in use, "
                     "%.2f GiB GPU heap); free memory, use --ssd-streaming, or lower --ctx / --prefill-chunk",
                     req.size / 1073741824.0, used / 1073741824.0, heap / 1073741824.0);
        }
        fprintf(stderr, "ds4 vulkan: %s\n", g_alloc_error);
        vkDestroyBuffer(g_vk.device, s->buffer, NULL);
        free(s);
        return NULL;
    }
    if (alloc_r != VK_SUCCESS) vk_die("vkAllocateMemory(g_vk.device, &ai, NULL, &s->memory)", alloc_r);
    VK_CHECK(vkBindBufferMemory(g_vk.device, s->buffer, s->memory, 0));
    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = s->buffer,
    };
    s->address = vkGetBufferDeviceAddress(g_vk.device, &bdai);
    s->size = size;
    VK_CHECK(vkMapMemory(g_vk.device, s->memory, 0, VK_WHOLE_SIZE, 0, (void **)&s->map));
    VkRange *r = calloc(1, sizeof(*r));
    if (!r) exit(1);
    r->offset = 0;
    r->size = size;
    s->free_list = r;
    s->next = g_slabs;
    g_slabs = s;
    return s;
}

static void slab_destroy(VkSlab *s) {
    vkUnmapMemory(g_vk.device, s->memory);
    vkDestroyBuffer(g_vk.device, s->buffer, NULL);
    vkFreeMemory(g_vk.device, s->memory, NULL);
    while (s->free_list) {
        VkRange *next = s->free_list->next;
        free(s->free_list);
        s->free_list = next;
    }
    free(s);
}

static uint64_t slab_alloc(VkSlab *s, uint64_t size) {
    uint64_t need = align_up(size, DS4_VK_ALIGN);
    VkRange *best = NULL, *best_prev = NULL;
    VkRange *prev = NULL;
    for (VkRange *r = s->free_list; r; prev = r, r = r->next) {
        uint64_t off = align_up(r->offset, DS4_VK_ALIGN);
        uint64_t pad = off - r->offset;
        if (r->size < pad + need) continue;
        if (!best || r->size < best->size) {
            best = r;
            best_prev = prev;
        }
    }
    if (!best) return UINT64_MAX;
    uint64_t off = align_up(best->offset, DS4_VK_ALIGN);
    uint64_t pad = off - best->offset;
    if (pad) {
        VkRange *head = calloc(1, sizeof(*head));
        head->offset = best->offset;
        head->size = pad;
        head->next = best;
        if (best_prev) best_prev->next = head; else s->free_list = head;
        best_prev = head;
    }
    uint64_t alloc = need;
    if (best->size == pad + alloc) {
        if (best_prev) best_prev->next = best->next; else s->free_list = best->next;
        free(best);
    } else {
        best->offset += pad + alloc;
        best->size -= pad + alloc;
    }
    return off;
}

static void slab_free(VkSlab *s, uint64_t offset, uint64_t size) {
    uint64_t alloc = align_up(size, DS4_VK_ALIGN);
    VkRange *r = calloc(1, sizeof(*r));
    if (!r) return;
    r->offset = offset;
    r->size = alloc;
    VkRange *prev = NULL, *cur = s->free_list;
    while (cur && cur->offset < offset) { prev = cur; cur = cur->next; }
    r->next = cur;
    if (prev) prev->next = r; else s->free_list = r;
    if (cur && r->offset + r->size == cur->offset) {
        r->size += cur->size;
        r->next = cur->next;
        free(cur);
    }
    if (prev && prev->offset + prev->size == r->offset) {
        prev->size += r->size;
        prev->next = r->next;
        free(r);
    }
}

static VkSlab *slab_for(uint64_t size) {
    uint64_t need = align_up(size, DS4_VK_ALIGN);
    for (VkSlab *s = g_slabs; s; s = s->next) {
        for (VkRange *r = s->free_list; r; r = r->next) {
            uint64_t off = align_up(r->offset, DS4_VK_ALIGN);
            if (r->size >= off - r->offset + need) return s;
        }
    }
    /* A larger session workspace can replace smaller allocations. Return
     * wholly unused slabs to the heap before growing, so resizing does not
     * strand the limited space left after loading resident model weights. */
    VkSlab **link = &g_slabs;
    while (*link) {
        VkSlab *s = *link;
        if (s->free_list && !s->free_list->next &&
            s->free_list->offset == 0 && s->free_list->size == s->size) {
            *link = s->next;
            slab_destroy(s);
        } else link = &s->next;
    }
    return slab_create(need > DS4_VK_SLAB_MIN ? need : DS4_VK_SLAB_MIN);
}

static int vulkan_init(void) {
    if (g_initialized) return 1;
    /* Prefer the Borealis driver from the aurora-dev-mesa package. Borealis
     * sizes its heap from the kernel's GPU memory admission limit. */
    if (access("/sys/module/asahi", F_OK) == 0 || access("/sys/module/aurora", F_OK) == 0) {
        const char *icd = "/opt/aurora-dev/mesa/share/vulkan/icd.d/asahi_icd.aarch64.json";
        if (!getenv("VK_DRIVER_FILES") && !getenv("VK_ICD_FILENAMES") &&
            !getenv("VK_ADD_DRIVER_FILES") && access(icd, R_OK) == 0)
            setenv("VK_DRIVER_FILES", icd, 0);
        vk_pin_performance_cores();
    }
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ds4",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VK_CHECK(vkCreateInstance(&ici, NULL, &g_vk.instance));

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(g_vk.instance, &count, NULL));
    if (!count) return 0;
    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    if (!devices) return 0;
    VK_CHECK(vkEnumeratePhysicalDevices(g_vk.instance, &count, devices));
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i], &p);
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) { chosen = devices[i]; break; }
    }
    if (chosen == VK_NULL_HANDLE) chosen = devices[0];
    free(devices);
    g_vk.physical = chosen;
    g_vk.subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &g_vk.subgroup,
    };
    vkGetPhysicalDeviceProperties2(chosen, &properties);
    g_vk.props = properties.properties;
    g_vk.max_shared_mem = g_vk.props.limits.maxComputeSharedMemorySize;
    {
        const char *smem_env = getenv("DS4_VK_MAX_SMEM");
        if (smem_env && smem_env[0]) {
            long long req = atoll(smem_env);
            if (req >= 4096 && (uint64_t)req < (uint64_t)g_vk.max_shared_mem)
                g_vk.max_shared_mem = (uint32_t)req;
        }
    }
    vkGetPhysicalDeviceMemoryProperties(chosen, &g_vk.mem_props);

    uint32_t ext_count = 0;
    int has_coop_ext = 0;
    int has_global_prio_khr = 0;
    int has_global_prio_ext = 0;
    if (vkEnumerateDeviceExtensionProperties(chosen, NULL, &ext_count, NULL) == VK_SUCCESS && ext_count) {
        VkExtensionProperties *exts = calloc(ext_count, sizeof(*exts));
        if (exts && vkEnumerateDeviceExtensionProperties(chosen, NULL, &ext_count, exts) == VK_SUCCESS) {
            for (uint32_t i = 0; i < ext_count; i++) {
                if (!strcmp(exts[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
                    has_coop_ext = 1;
                else if (!strcmp(exts[i].extensionName, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME))
                    has_global_prio_khr = 1;
                else if (!strcmp(exts[i].extensionName, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME))
                    has_global_prio_ext = 1;
            }
        }
        free(exts);
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    };
    g_vk.f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    g_vk.f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    g_vk.f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    g_vk.f12.pNext = &g_vk.f13;
    g_vk.f13.pNext = &g_vk.f16s;
    if (has_coop_ext) g_vk.f16s.pNext = &coop_feat;
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &g_vk.f12,
    };
    vkGetPhysicalDeviceFeatures2(chosen, &f2);
    g_vk.core = f2.features;
    if (!g_vk.f12.bufferDeviceAddress || !g_vk.core.shaderInt64 ||
        !g_vk.f12.shaderFloat16 || !g_vk.f12.shaderInt8 ||
        !g_vk.core.shaderInt16 || !g_vk.f12.storageBuffer8BitAccess ||
        !g_vk.f16s.storageBuffer16BitAccess || !g_vk.f13.maintenance4) {
        fprintf(stderr, "ds4 vulkan: required features missing\n");
        return 0;
    }

    int use_coop = has_coop_ext && coop_feat.cooperativeMatrix && !getenv("DS4_VK_NO_COOP_MAT");
    if (use_coop) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get_cm =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(g_vk.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t cm_count = 0;
        if (get_cm && get_cm(chosen, &cm_count, NULL) == VK_SUCCESS && cm_count) {
            VkCooperativeMatrixPropertiesKHR *cm = calloc(cm_count, sizeof(*cm));
            if (cm) {
                for (uint32_t i = 0; i < cm_count; i++)
                    cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (get_cm(chosen, &cm_count, cm) == VK_SUCCESS) {
                    for (uint32_t i = 0; i < cm_count; i++) {
                        if (cm[i].MSize == 8 && cm[i].NSize == 8 && cm[i].KSize == 8 &&
                            cm[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                            cm[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                            cm[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            if (cm[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cm[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                                g_vk.coop_mat_f16 = 1;
                            if (cm[i].AType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                cm[i].BType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                g_vk.coop_mat_f32 = 1;
                        }
                    }
                }
                free(cm);
            }
        }
    }
    if (!g_vk.coop_mat_f16 && !g_vk.coop_mat_f32) {
        use_coop = 0;
        g_vk.f16s.pNext = NULL;
    }
    const char *dev_exts[2];
    uint32_t dev_ext_count = 0;
    if (use_coop) dev_exts[dev_ext_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

    VkQueueGlobalPriorityKHR req_gprio = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
    int want_gprio = has_global_prio_khr || has_global_prio_ext;
    const char *prio_env = getenv("DS4_VK_PRIORITY");
    if (prio_env && prio_env[0]) {
        if (!strcmp(prio_env, "low")) req_gprio = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
        else if (!strcmp(prio_env, "medium")) req_gprio = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
        else if (!strcmp(prio_env, "high")) req_gprio = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
        else if (!strcmp(prio_env, "default") || !strcmp(prio_env, "none")) want_gprio = 0;
    }
    if (want_gprio) {
        dev_exts[dev_ext_count++] = has_global_prio_khr
            ? VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME
            : VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
    }

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qcount, NULL);
    VkQueueFamilyProperties *qf = calloc(qcount, sizeof(*qf));
    if (!qf) return 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qcount, qf);
    int qfam = -1;
    for (uint32_t i = 0; i < qcount; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfam = (int)i;
            g_vk.timestamp_bits = qf[i].timestampValidBits;
            break;
        }
    }
    free(qf);
    if (qfam < 0) return 0;
    g_vk.queue_family = (uint32_t)qfam;

    float prio = 1.0f;
    VkDeviceQueueGlobalPriorityCreateInfoKHR gprio_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
        .globalPriority = req_gprio,
    };
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .pNext = want_gprio ? &gprio_ci : NULL,
        .queueFamilyIndex = g_vk.queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = dev_ext_count,
        .ppEnabledExtensionNames = dev_ext_count ? dev_exts : NULL,
    };
    VkResult dev_res = vkCreateDevice(chosen, &dci, NULL, &g_vk.device);
    if (dev_res != VK_SUCCESS && want_gprio) {
        qci.pNext = NULL;
        dci.enabledExtensionCount = use_coop ? 1u : 0u;
        dci.ppEnabledExtensionNames = use_coop ? dev_exts : NULL;
        dev_res = vkCreateDevice(chosen, &dci, NULL, &g_vk.device);
    }
    VK_CHECK(dev_res);
    vkGetDeviceQueue(g_vk.device, g_vk.queue_family, 0, &g_vk.queue);
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g_vk.queue_family,
    };
    VK_CHECK(vkCreateCommandPool(g_vk.device, &cpci, NULL, &g_vk.command_pool));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (uint32_t i = 0; i < DS4_VK_RING; i++)
        VK_CHECK(vkCreateFence(g_vk.device, &fci, NULL, &g_vk.fences[i]));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_vk.command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = DS4_VK_RING,
    };
    VK_CHECK(vkAllocateCommandBuffers(g_vk.device, &cbai, g_vk.cmdbufs));
    g_vk.commands = g_vk.cmdbufs[0];
    g_vk.power_batch_limit = 64u;
    if (getenv("DS4_VK_PROFILE") && g_vk.timestamp_bits &&
        g_vk.props.limits.timestampComputeAndGraphics) {
        VkQueryPoolCreateInfo qi={.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2*DS4_VK_PROFILE_DISPATCHES};
        VK_CHECK(vkCreateQueryPool(g_vk.device,&qi,NULL,&g_vk.profile_pool));
    }
    g_initialized = 1;
    return 1;
}

static bool vk_smem_ok(uint32_t bytes) {
    return g_vk.max_shared_mem >= bytes;
}

int ds4_gpu_init(void) {
    return vulkan_init();
}

void ds4_gpu_cleanup(void) {
    if (!g_initialized) return;
    vk_submit_pending();
    vkDeviceWaitIdle(g_vk.device);
    if (g_vk.profile_pool)
        fprintf(stderr,"ds4 vulkan profile: submissions %llu, fence wait %.3f ms\n",
            (unsigned long long)g_vk.profile_submits,g_vk.profile_wait_ms);
    vk_cleanup_pipelines();
    ds4_gpu_tensor_free(g_iq2_tables);
    g_iq2_tables = NULL;
    ds4_gpu_tensor_free(g_rope_gpu); g_rope_gpu = NULL;
    expert_cache_cleanup();
    ds4_gpu_tensor_free(g_attn_partial); g_attn_partial = NULL;
    ds4_gpu_tensor_free(g_indexer_scores); g_indexer_scores = NULL;
    ds4_gpu_tensor_free(g_moe_work); g_moe_work = NULL;
    for (VkSlab *s = g_slabs; s;) {
        VkSlab *next = s->next;
        vkUnmapMemory(g_vk.device, s->memory);
        vkDestroyBuffer(g_vk.device, s->buffer, NULL);
        vkFreeMemory(g_vk.device, s->memory, NULL);
        VkRange *r = s->free_list;
        while (r) { VkRange *rn = r->next; free(r); r = rn; }
        free(s);
        s = next;
    }
    for (uint32_t i = 0; i < g_model_map_count; i++) {
        VkSlab *s = g_model_maps[i].slab;
        if (!s) continue;
        vkUnmapMemory(g_vk.device, s->memory);
        vkDestroyBuffer(g_vk.device, s->buffer, NULL);
        vkFreeMemory(g_vk.device, s->memory, NULL);
        VkRange *r = s->free_list;
        while (r) { VkRange *rn = r->next; free(r); r = rn; }
        free(s);
        free(g_model_maps[i].spans);
    }
    free(g_model_maps);
    g_model_maps = NULL;
    g_model_map_count = 0;
    vk_repack_clear_all();
    g_model_map_host = NULL;
    g_model_map_addr = 0;
    g_model_map_size = 0;
    g_model_map_flat = 0;
    g_decode_fusions_cached = -1;
    g_model_fd = -1;
    g_commands_active = 0;
    g_power_percent = 100;
    free(g_rope_freq); g_rope_freq = NULL; g_rope_pairs = 0; g_rope_mscale = 1.0f;
    g_slabs = NULL;
    for (uint32_t i = 0; i < DS4_VK_RING; i++)
        if (g_vk.fences[i] != VK_NULL_HANDLE) vkDestroyFence(g_vk.device, g_vk.fences[i], NULL);
    if (g_vk.profile_pool) vkDestroyQueryPool(g_vk.device,g_vk.profile_pool,NULL);
    vkDestroyCommandPool(g_vk.device, g_vk.command_pool, NULL);
    vkDestroyDevice(g_vk.device, NULL);
    vkDestroyInstance(g_vk.instance, NULL);
    memset(&g_vk, 0, sizeof(g_vk));
    g_initialized = 0;
}

void *ds4_gpu_model_map_alloc(uint64_t bytes) {
    if (!vulkan_init()) return NULL;
    VkSlab *s = slab_create(bytes);
    if (!s) return NULL;
    /* Dedicated model memory: remove it from the general tensor allocator. */
    if (g_slabs == s) g_slabs = s->next;
    s->next = NULL;
    VkModelMap *m = realloc(g_model_maps, (g_model_map_count + 1) * sizeof(*m));
    if (!m) { slab_destroy(s); return NULL; }
    g_model_maps = m;
    g_model_maps[g_model_map_count++] = (VkModelMap){
        .host = s->map,
        .address = s->address,
        .size = s->size,
        .slab = s,
    };
    return s->map;
}

void ds4_gpu_model_map_free(void *map) {
    for (uint32_t i = 0; i < g_model_map_count; i++) {
        if (g_model_maps[i].host != map && g_model_maps[i].slab->map != map) continue;
        vk_submit_pending();
        vk_repack_evict_map(g_model_maps[i].host);
        if (g_model_map_addr == g_model_maps[i].address) {
            g_model_map_host = NULL; g_model_map_addr = 0; g_model_map_size = 0; g_model_map_flat = 0;
        }
        free(g_model_maps[i].spans);
        slab_destroy(g_model_maps[i].slab);
        g_model_maps[i] = g_model_maps[--g_model_map_count];
        return;
    }
}

int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size) {
    if (!vulkan_init()) return 0;
    for (uint32_t i = 0; i < g_model_map_count; i++) {
        VkModelMap *m = &g_model_maps[i];
        if (model_map == m->host && model_size <= m->size) {
            g_model_map_host = model_map;
            g_model_map_addr = m->address;
            g_model_map_size = model_size;
            g_model_map_flat = (m->span_count == 0);
            return 1;
        }
    }
    return ds4_gpu_set_model_map_range(model_map, model_size, 0, model_size, 0);
}

int ds4_gpu_set_model_fd(int fd) { g_model_fd = fd; return fd >= 0; }
int ds4_gpu_set_model_fd_for_map(int fd, const void *map) {
    (void)map;
    return ds4_gpu_set_model_fd(fd);
}

static int model_read(int fd, uint8_t *dst, uint64_t offset, uint64_t bytes) {
    const size_t chunk = 16u << 20;
    while (bytes) {
        size_t n = bytes < chunk ? (size_t)bytes : chunk;
        ssize_t got = pread(fd, dst, n, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            fprintf(stderr, "ds4 vulkan: model read at %" PRIu64 " failed: %s\n",
                    offset, got < 0 ? strerror(errno) : "EOF");
            return 0;
        }
        (void)posix_fadvise(fd, (off_t)offset, got, POSIX_FADV_DONTNEED);
        offset += (uint64_t)got;
        dst += got;
        bytes -= (uint64_t)got;
    }
    return 1;
}

/* Assign nearby file reads to a few workers so a cold SSD has several
 * requests in flight. Each worker writes directly to its final GPU address.
 * The same queue handles the flat resident map and packed static tensors. */
typedef struct {
    int fd;
    uint8_t *dst;
    const VkModelSpan *spans;
    uint32_t count, next_span;
    uint64_t consumed;
    pthread_mutex_t lock;
    bool failed;
} VkModelUpload;

static void *model_upload_worker(void *arg) {
    VkModelUpload *upload = arg;
    pthread_mutex_lock(&upload->lock);
    while (!upload->failed && upload->next_span < upload->count) {
        const VkModelSpan *span = &upload->spans[upload->next_span];
        uint64_t pos = upload->consumed;
        uint64_t offset = span->offset + pos;
        /* End interior reads on aligned file offsets so DONTNEED can release
         * the full pages even when a tensor begins mid-page. */
        uint64_t n = DS4_VK_UPLOAD_CHUNK - offset % DS4_VK_UPLOAD_CHUNK;
        if (n > span->size - pos) n = span->size - pos;
        upload->consumed += n;
        if (upload->consumed == span->size) {
            upload->next_span++;
            upload->consumed = 0;
        }
        pthread_mutex_unlock(&upload->lock);
        int ok = model_read(upload->fd, upload->dst + span->packed + pos, offset, n);
        pthread_mutex_lock(&upload->lock);
        if (!ok) upload->failed = true;
    }
    pthread_mutex_unlock(&upload->lock);
    return NULL;
}

static int model_upload(uint8_t *dst, const void *map, const VkModelSpan *spans, uint32_t count) {
    if (g_model_fd < 0) {
        for (uint32_t i = 0; i < count; i++)
            memcpy(dst + spans[i].packed, (const uint8_t *)map + spans[i].offset, spans[i].size);
        return 1;
    }
    VkModelUpload upload = {.fd = g_model_fd, .dst = dst, .spans = spans, .count = count};
    if (pthread_mutex_init(&upload.lock, NULL)) return 0;
    /* The caller also drains the queue, including when thread creation fails. */
    pthread_t threads[DS4_VK_UPLOAD_READERS - 1];
    size_t started = 0;
    uint64_t bytes = spans[count - 1].packed + spans[count - 1].size;
    while (started + 1 < DS4_VK_UPLOAD_READERS && (started + 1) * DS4_VK_UPLOAD_CHUNK < bytes) {
        if (pthread_create(&threads[started], NULL, model_upload_worker, &upload)) break;
        started++;
    }
    model_upload_worker(&upload);
    for (size_t i = 0; i < started; i++) pthread_join(threads[i], NULL);
    pthread_mutex_destroy(&upload.lock);
    return !upload.failed;
}

int ds4_gpu_set_model_map_range(const void *map, uint64_t size, uint64_t offset,
                                uint64_t bytes, uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!map || !bytes || offset > size || bytes > size - offset || !vulkan_init()) return 0;
    for (uint32_t i = 0; i < g_model_map_count; i++) {
        if (g_model_maps[i].host == map && size <= g_model_maps[i].size) {
            g_model_map_host = map; g_model_map_size = size;
            g_model_map_addr = g_model_maps[i].address;
            g_model_map_flat = (g_model_maps[i].span_count == 0);
            return 1;
        }
    }
    uint8_t *dst = ds4_gpu_model_map_alloc(size);
    if (!dst) return 0;
    /* Retain file offsets as the ABI. Stream into coherent device memory in
     * bounded chunks, evicting file-cache pages to avoid a second weight copy.
     * The engine already excludes the disk-only n-gram tail from size. */
    fprintf(stderr, "ds4 vulkan: loading %.2f GiB resident weights\n", bytes / 1073741824.0);
    const VkModelSpan span = {.offset = offset, .size = bytes};
    if (!model_upload(dst + offset, map, &span, 1)) {
        ds4_gpu_model_map_free(dst);
        return 0;
    }
    VkModelMap *m = &g_model_maps[g_model_map_count - 1];
    m->host = (void *)map;
    g_model_map_host = map; g_model_map_size = size; g_model_map_addr = m->address;
    g_model_map_flat = (m->span_count == 0);
    return 1;
}

int ds4_gpu_set_aux_model_map_range(const void *map, uint64_t size, uint64_t offset, uint64_t bytes) {
    const void *primary = g_model_map_host;
    uint64_t primary_size = g_model_map_size;
    VkDeviceAddress primary_addr = g_model_map_addr;
    int primary_flat = g_model_map_flat;
    int ok = ds4_gpu_set_model_map_range(map, size, offset, bytes, 0);
    g_model_map_host = primary; g_model_map_size = primary_size;
    g_model_map_addr = primary_addr; g_model_map_flat = primary_flat;
    return ok;
}

typedef struct {
    char name[64];
    VkPipeline pipeline;
    VkPipelineLayout layout;
    double profile_ms;
    uint64_t profile_calls;
} VkPipeEntry;

static VkPipeEntry g_pipes[512];
static int g_pipe_count;
static int g_shader_warned;

typedef struct {
    const char *name;
    uint32_t s0, s1, s2;
    uint8_t has_spec;
    VkPipeEntry *entry;
} VkPipeFastSlot;
static VkPipeFastSlot g_pipe_cache[1024];

static void vk_cleanup_pipelines(void) {
    for (int i = 0; i < g_pipe_count; i++) {
        if (g_pipes[i].profile_calls)
            fprintf(stderr,"ds4 vulkan profile: %-24s %9.3f ms / %llu dispatches\n",
                g_pipes[i].name,g_pipes[i].profile_ms,(unsigned long long)g_pipes[i].profile_calls);
        vkDestroyPipeline(g_vk.device, g_pipes[i].pipeline, NULL);
        vkDestroyPipelineLayout(g_vk.device, g_pipes[i].layout, NULL);
    }
    memset(g_pipes, 0, sizeof(g_pipes));
    memset(g_pipe_cache, 0, sizeof(g_pipe_cache));
    g_pipe_count = 0;
    g_shader_warned = 0;
}

static uint8_t *vk_read_spv(const char *path, size_t *size_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0 || n % 4) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *data = malloc((size_t)n);
    if (!data) { fclose(f); return NULL; }
    if (fread(data, 1, (size_t)n, f) != (size_t)n) {
        free(data);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *size_out = (size_t)n;
    return data;
}

static VkPipeEntry *vk_get_pipeline(const char *name, uint32_t push_size, const uint32_t *specialization) {
    uint32_t s0 = specialization ? specialization[0] : 0u;
    uint32_t s1 = specialization ? specialization[1] : 0u;
    uint32_t s2 = specialization ? specialization[2] : 0u;
    uint8_t hs = specialization ? 1u : 0u;
    uintptr_t h = ((uintptr_t)name >> 3) ^ ((uintptr_t)s0 * 2654435761u) ^ ((uintptr_t)s1 * 40503u) ^ ((uintptr_t)s2 * 17u) ^ hs;
    h ^= h >> 10;
    VkPipeFastSlot *slot = &g_pipe_cache[h & 1023u];
    if (slot->entry && slot->name == name && slot->has_spec == hs &&
        slot->s0 == s0 && slot->s1 == s1 && slot->s2 == s2)
        return slot->entry;
    char key[64];
    if (specialization) snprintf(key,sizeof(key),"%s_%u_%u_%u",name,s0,s1,s2);
    else snprintf(key,sizeof(key),"%s",name);
    for (int i = 0; i < g_pipe_count; i++) {
        if (!strcmp(g_pipes[i].name, key)) {
            slot->name = name; slot->s0 = s0; slot->s1 = s1; slot->s2 = s2;
            slot->has_spec = hs; slot->entry = &g_pipes[i];
            return &g_pipes[i];
        }
    }
    if (g_pipe_count >= (int)(sizeof(g_pipes) / sizeof(g_pipes[0]))) return VK_NULL_HANDLE;
    char path[PATH_MAX], executable[PATH_MAX];
    size_t sz = 0;
    uint8_t *code = NULL;
    const char *directory = getenv("DS4_VK_SHADER_DIR");
    if (directory && directory[0]) {
        snprintf(path, sizeof(path), "%s/%s.spv", directory, name);
        code = vk_read_spv(path, &sz);
    } else {
        /* Follow the executable, including tests/ binaries, so agent chdir
         * and service working directories do not change shader discovery. */
        ssize_t n = readlink("/proc/self/exe", executable, sizeof(executable)-1);
        if (n > 0) {
            executable[n] = 0;
            char *slash = strrchr(executable, '/');
            if (slash) *slash = 0;
            for (int parent = 0; parent < 2 && !code; parent++) {
                int len = snprintf(path, sizeof(path), "%s/%svulkan/%s.spv",
                                   executable, parent ? "../" : "", name);
                if (len > 0 && (size_t)len < sizeof(path)) code = vk_read_spv(path, &sz);
            }
        }
        if (!code) {
            snprintf(path, sizeof(path), "vulkan/%s.spv", name);
            code = vk_read_spv(path, &sz);
        }
    }
    if (!code) {
        if (!g_shader_warned++) {
            fprintf(stderr,
                    "ds4 vulkan: %s missing; GPU pipeline unavailable\n",
                    path);
        }
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sz,
        .pCode = (const uint32_t *)code,
    };
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g_vk.device, &smci, NULL, &module) != VK_SUCCESS) {
        free(code);
        return VK_NULL_HANDLE;
    }
    free(code);
    VkPushConstantRange range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_size,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(g_vk.device, &plci, NULL, &layout) != VK_SUCCESS) {
        vkDestroyShaderModule(g_vk.device, module, NULL);
        return VK_NULL_HANDLE;
    }
    const VkSpecializationMapEntry entries[]={{0,0,4},{1,4,4},{2,8,4}};
    const VkSpecializationInfo spec={.mapEntryCount=3,.pMapEntries=entries,
        .dataSize=12,.pData=specialization};
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
            .pSpecializationInfo = specialization ? &spec : NULL,
        },
        .layout = layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(g_vk.device, VK_NULL_HANDLE, 1, &cpci,
                                          NULL, &pipeline);
    vkDestroyShaderModule(g_vk.device, module, NULL);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(g_vk.device, layout, NULL);
        return VK_NULL_HANDLE;
    }
    VkPipeEntry *e = &g_pipes[g_pipe_count++];
    snprintf(e->name, sizeof(e->name), "%s", key);
    e->pipeline = pipeline;
    e->layout = layout;
    slot->name = name; slot->s0 = s0; slot->s1 = s1; slot->s2 = s2;
    slot->has_spec = hs; slot->entry = e;
    if (getenv("DS4_VK_TRACE"))
        fprintf(stderr, "ds4 vulkan: GPU pipeline %s\n", key);
    return e;
}

static void vk_wait_slot(uint32_t idx) {
    if (!g_vk.inflight[idx]) return;
    VK_CHECK(vkWaitForFences(g_vk.device, 1, &g_vk.fences[idx], VK_TRUE, UINT64_MAX));
    VK_CHECK(vkResetCommandBuffer(g_vk.cmdbufs[idx], 0));
    g_vk.inflight[idx] = 0;
    if (g_vk.ring_epoch[idx] > g_vk.completed_epoch)
        g_vk.completed_epoch = g_vk.ring_epoch[idx];
}

static void vk_wait_all_inflight(void) {
    for (uint32_t i = 0; i < DS4_VK_RING; i++) vk_wait_slot(i);
}

/* Keep one command buffer per ordered batch. Host access and owned-buffer
 * release drain all in-flight batches; flush submits asynchronously. */
static int vk_begin_pending(void) {
    if (g_vk.recording) return 1;
    uint32_t idx = g_vk.ring_idx;
    vk_wait_slot(idx);
    g_vk.commands = g_vk.cmdbufs[idx];
    g_vk.bound_pipeline = VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkBeginCommandBuffer(g_vk.commands,&bi)!=VK_SUCCESS) return 0;
    if (g_vk.profile_pool)
        vkCmdResetQueryPool(g_vk.commands,g_vk.profile_pool,0,2*DS4_VK_PROFILE_DISPATCHES);
    g_vk.recording=1;
    return 1;
}

static void vk_compute_barrier(bool host_access, bool need_transfer, bool need_indirect) {
    const bool xfer_src = g_vk.dirty_transfer != 0;
    const bool pure_cs = !host_access && !need_transfer && !need_indirect && !xfer_src;
    if (pure_cs) {
        VkMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(g_vk.commands,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &barrier, 0, NULL, 0, NULL);
    } else {
        VkPipelineStageFlags src = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkAccessFlags src_acc = VK_ACCESS_SHADER_WRITE_BIT;
        if (xfer_src) {
            src |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            src_acc |= VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        VkPipelineStageFlags dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkAccessFlags dst_acc = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        if (need_transfer) {
            dst |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            dst_acc |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        if (need_indirect) {
            dst |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
            dst_acc |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        }
        if (host_access) {
            dst |= VK_PIPELINE_STAGE_HOST_BIT;
            dst_acc |= VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
        }
        VkMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = src_acc,
            .dstAccessMask = dst_acc,
        };
        vkCmdPipelineBarrier(g_vk.commands, src, dst, 0, 1, &barrier, 0, NULL, 0, NULL);
    }
    g_vk.n_dirty = 0;
    g_vk.n_read = 0;
    g_vk.dirty_all = 0;
    g_vk.dirty_transfer = 0;
}

static int vk_range_overlaps_dirty(VkDeviceAddress lo, VkDeviceAddress hi) {
    for (uint32_t i = 0; i < g_vk.n_dirty; i++) {
        if (lo < g_vk.dirty_hi[i] && g_vk.dirty_lo[i] < hi) return 1;
    }
    return 0;
}

static int vk_range_overlaps_read(VkDeviceAddress lo, VkDeviceAddress hi) {
    for (uint32_t i = 0; i < g_vk.n_read; i++) {
        if (lo < g_vk.read_hi[i] && g_vk.read_lo[i] < hi) return 1;
    }
    return 0;
}

static void vk_barrier_for_rw(const ds4_gpu_tensor *const *reads, uint32_t nr,
                              const ds4_gpu_tensor *const *writes, uint32_t nw,
                              bool need_transfer, bool need_indirect) {
    int need = (g_vk.dirty_all || g_vk.n_dirty + nw > 32u || g_vk.n_read + nr > 32u) ? 1 : 0;
    for (uint32_t i = 0; !need && i < nr; i++) {
        if (reads[i] && vk_range_overlaps_dirty(reads[i]->address, reads[i]->address + reads[i]->size))
            need = 1;
    }
    for (uint32_t i = 0; !need && i < nw; i++) {
        if (writes[i] && (vk_range_overlaps_dirty(writes[i]->address, writes[i]->address + writes[i]->size) ||
                          vk_range_overlaps_read(writes[i]->address, writes[i]->address + writes[i]->size)))
            need = 1;
    }
    if (need) vk_compute_barrier(false, need_transfer, need_indirect);
    for (uint32_t i = 0; i < nr; i++) {
        if (reads[i] && g_vk.n_read < 32u) {
            g_vk.read_lo[g_vk.n_read] = reads[i]->address;
            g_vk.read_hi[g_vk.n_read] = reads[i]->address + reads[i]->size;
            g_vk.n_read++;
        }
    }
    for (uint32_t i = 0; i < nw; i++) {
        if (writes[i] && g_vk.n_dirty < 32u) {
            g_vk.dirty_lo[g_vk.n_dirty] = writes[i]->address;
            g_vk.dirty_hi[g_vk.n_dirty] = writes[i]->address + writes[i]->size;
            g_vk.n_dirty++;
        }
    }
}

static double vk_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void vk_power_account_completed(uint32_t batch_cmds, double fallback_start_sec) {
    if (g_power_percent >= 100) return;
    double finish_sec = vk_now_sec();
    double busy_start = g_vk.power_busy_start_sec > 0.0 ? g_vk.power_busy_start_sec : fallback_start_sec;
    g_vk.power_busy_start_sec = 0.0;
    if (busy_start <= 0.0 || finish_sec < busy_start) {
        g_vk.power_last_end_sec = finish_sec;
        return;
    }
    double work = finish_sec - busy_start;
    double gap = (g_vk.power_last_end_sec > 0.0 && busy_start > g_vk.power_last_end_sec)
                     ? (busy_start - g_vk.power_last_end_sec)
                     : 0.0;
    if (batch_cmds > 0u) {
        /* Adapt slice size toward ~11-20 ms GPU bursts so prefill yields
         * smoothly to the compositor while decode minimizes mid-token fence
         * stalls. Only shrink when a slice actually hit the batch limit so
         * end-of-token flushes do not spuriously halve the limit. */
        uint32_t lim = g_vk.power_batch_limit ? g_vk.power_batch_limit : 64u;
        if (work < 0.003 && batch_cmds >= lim && lim < 1024u) lim = lim * 4u > 1024u ? 1024u : lim * 4u;
        else if (work < 0.011 && batch_cmds >= lim && lim < 1024u) lim = lim * 2u > 1024u ? 1024u : lim * 2u;
        else if (work > 0.020 && batch_cmds >= lim && lim > 4u) lim /= 2u;
        g_vk.power_batch_limit = lim;
    }
    /* Duty-cycle cap: credit natural GPU-idle gaps (CPU encode, sampling,
     * n-gram/SSD I/O) up to one 60 Hz frame against required idle time so
     * non-GPU-bound phases are not unnecessarily slowed, while sustained GPU
     * bursts stay strictly capped at g_power_percent. */
    const double max_credit = 0.016;
    double need = work * (double)(100 - g_power_percent) / (double)g_power_percent;
    g_vk.power_debt_sec -= gap;
    if (g_vk.power_debt_sec < -max_credit) g_vk.power_debt_sec = -max_credit;
    g_vk.power_debt_sec += need;
    if (g_vk.power_debt_sec > 0.00025) {
        double idle = g_vk.power_debt_sec;
        struct timespec delay = {
            .tv_sec = (time_t)idle,
            .tv_nsec = (long)((idle - (double)(time_t)idle) * 1e9)
        };
        nanosleep(&delay, NULL);
        double after = vk_now_sec();
        g_vk.power_debt_sec -= (after - finish_sec);
        if (g_vk.power_debt_sec < -max_credit) g_vk.power_debt_sec = -max_credit;
        finish_sec = after;
    }
    g_vk.power_last_end_sec = finish_sec;
}

static int vk_submit_async(void) {
    if (!g_vk.recording) return 1;
    if (g_vk.profile_pool) return vk_submit_pending();
    if (g_power_percent < 100 && g_vk.completed_epoch < g_vk.submit_epoch)
        return vk_submit_pending();
    uint32_t idx = g_vk.ring_idx;
    /* Later batches consume these writes on the same queue; any host read
     * drains through vk_submit_pending() with an explicit host barrier. */
    vk_compute_barrier(false, g_vk.dirty_transfer != 0, false);
    VK_CHECK(vkEndCommandBuffer(g_vk.commands));
    VK_CHECK(vkResetFences(g_vk.device, 1, &g_vk.fences[idx]));
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&g_vk.commands};
    if (g_power_percent < 100 && g_vk.power_busy_start_sec <= 0.0)
        g_vk.power_busy_start_sec = vk_now_sec();
    VK_CHECK(vkQueueSubmit(g_vk.queue, 1, &si, g_vk.fences[idx]));
    g_vk.ring_epoch[idx] = ++g_vk.submit_epoch;
    g_vk.inflight[idx] = 1;
    g_vk.ring_idx = (idx + 1u) % DS4_VK_RING;
    g_vk.bound_pipeline = VK_NULL_HANDLE;
    g_vk.recording = 0;
    g_vk.command_count = 0;
    return 1;
}

static int vk_submit_pending(void) {
    if (!g_vk.recording) {
        if (g_vk.completed_epoch < g_vk.submit_epoch) {
            vk_wait_all_inflight();
            vk_power_account_completed(0u, 0.0);
        }
        return 1;
    }
    uint32_t idx = g_vk.ring_idx;
    uint32_t batch_cmds = g_vk.command_count;
    VkMemoryBarrier host={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT};
    vkCmdPipelineBarrier(g_vk.commands,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,0,1,&host,0,NULL,0,NULL);
    VK_CHECK(vkEndCommandBuffer(g_vk.commands));
    VK_CHECK(vkResetFences(g_vk.device,1,&g_vk.fences[idx]));
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&g_vk.commands};
    double start_sec = 0.0;
    if (g_power_percent < 100 || g_vk.profile_pool) {
        start_sec = vk_now_sec();
        if (g_power_percent < 100 && g_vk.power_busy_start_sec <= 0.0)
            g_vk.power_busy_start_sec = start_sec;
    }
    VK_CHECK(vkQueueSubmit(g_vk.queue,1,&si,g_vk.fences[idx]));
    g_vk.ring_epoch[idx] = ++g_vk.submit_epoch;
    g_vk.inflight[idx] = 1;
    vk_wait_all_inflight();
    if (g_vk.profile_pool) {
        double finish_sec = vk_now_sec();
        g_vk.profile_wait_ms += (finish_sec - start_sec) * 1e3;
        g_vk.profile_submits++;
    }
    if (g_vk.profile_count) {
        uint64_t ticks[2*DS4_VK_PROFILE_DISPATCHES];
        VK_CHECK(vkGetQueryPoolResults(g_vk.device,g_vk.profile_pool,0,2*g_vk.profile_count,
            sizeof(ticks),ticks,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT));
        uint64_t mask=g_vk.timestamp_bits==64?UINT64_MAX:(UINT64_C(1)<<g_vk.timestamp_bits)-1;
        for (uint32_t i=0;i<g_vk.profile_count;i++) {
            VkPipeEntry *p=&g_pipes[g_vk.profile_pipelines[i]];
            p->profile_ms+=((ticks[2*i+1]-ticks[2*i])&mask)*g_vk.props.limits.timestampPeriod*1e-6;
            p->profile_calls++;
        }
        g_vk.profile_count=0;
    }
    g_vk.ring_idx = (idx + 1u) % DS4_VK_RING;
    g_vk.bound_pipeline = VK_NULL_HANDLE;
    g_vk.recording=0;
    g_vk.command_count=0;
    g_vk.n_dirty=0;
    g_vk.n_read=0;
    g_vk.dirty_all=0;
    g_vk.dirty_transfer=0;
    if (g_power_percent < 100) vk_power_account_completed(batch_cmds, start_sec);
    return 1;
}

static int vk_finish_command(void) {
    ++g_vk.command_count;
    uint32_t lim = g_vk.power_batch_limit ? g_vk.power_batch_limit : 64u;
    /* Do not build an entire forward pass before yielding when throttled.
     * Keep the unrestricted batching path unchanged at --power 100. */
    return (g_commands_active && (g_power_percent == 100 || g_vk.command_count < lim)) ||
           vk_submit_pending();
}

static int vk_dispatch_core(const char *name,const void *push,uint32_t push_size,uint32_t gx,uint32_t gy,uint32_t gz,
                            const ds4_gpu_tensor *indirect,const uint32_t *specialization,
                            const ds4_gpu_tensor *const *reads,uint32_t nr,
                            const ds4_gpu_tensor *const *writes,uint32_t nw,int no_barrier) {
    if (!g_initialized || !gx || !gy || !gz || push_size>g_vk.props.limits.maxPushConstantsSize ||
        gx>g_vk.props.limits.maxComputeWorkGroupCount[0] || gy>g_vk.props.limits.maxComputeWorkGroupCount[1] ||
        gz>g_vk.props.limits.maxComputeWorkGroupCount[2]) return 0;
    VkPipeEntry *pipe=vk_get_pipeline(name,push_size,specialization);
    if (g_vk.profile_count==DS4_VK_PROFILE_DISPATCHES && !vk_submit_pending()) return 0;
    if (!pipe || !vk_begin_pending()) return 0;
    VkPipelineLayout layout=pipe->layout;
    uint32_t pipeline_index=(uint32_t)(pipe-g_pipes);
    if (!no_barrier) {
        const bool need_ind = indirect != NULL;
        if (reads || writes) vk_barrier_for_rw(reads,nr,writes,nw,false,need_ind);
        else { if (g_vk.dirty_all || g_vk.n_dirty || g_vk.n_read) vk_compute_barrier(false,false,need_ind); g_vk.dirty_all = 1; }
    }
    if (pipe->pipeline != g_vk.bound_pipeline) {
        vkCmdBindPipeline(g_vk.commands,VK_PIPELINE_BIND_POINT_COMPUTE,pipe->pipeline);
        g_vk.bound_pipeline = pipe->pipeline;
    }
    vkCmdPushConstants(g_vk.commands,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,push_size,push);
    if (g_vk.profile_pool)
        vkCmdWriteTimestamp(g_vk.commands,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,g_vk.profile_pool,2*g_vk.profile_count);
    if (indirect) vkCmdDispatchIndirect(g_vk.commands,indirect->slab->buffer,indirect->offset);
    else vkCmdDispatch(g_vk.commands,gx,gy,gz);
    if (g_vk.profile_pool) {
        vkCmdWriteTimestamp(g_vk.commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,g_vk.profile_pool,2*g_vk.profile_count+1);
        g_vk.profile_pipelines[g_vk.profile_count++]=pipeline_index;
    }
    return vk_finish_command();
}

static int vk_dispatch_rw(const char *name,const void *push,uint32_t push_size,uint32_t gx,uint32_t gy,uint32_t gz,
                          const ds4_gpu_tensor *indirect,const uint32_t *specialization,
                          const ds4_gpu_tensor *const *reads,uint32_t nr,
                          const ds4_gpu_tensor *const *writes,uint32_t nw) {
    return vk_dispatch_core(name,push,push_size,gx,gy,gz,indirect,specialization,reads,nr,writes,nw,0);
}

static int vk_dispatch_impl(const char *name,const void *push,uint32_t push_size,uint32_t gx,uint32_t gy,uint32_t gz,
                            const ds4_gpu_tensor *indirect,const uint32_t *specialization) {
    return vk_dispatch_rw(name,push,push_size,gx,gy,gz,indirect,specialization,NULL,0,NULL,0);
}

static int vk_dispatch(const char *name,const void *push,uint32_t push_size,uint32_t gx,uint32_t gy,uint32_t gz) {
    return vk_dispatch_impl(name,push,push_size,gx,gy,gz,NULL,NULL);
}

static int vk_fill(ds4_gpu_tensor *t,uint32_t pattern,uint64_t bytes) {
    if (!t || bytes>t->size || (t->offset&3) || (bytes&3)) return 0;
    if (!bytes) return 1;
    if (!vk_begin_pending()) return 0;
    const ds4_gpu_tensor *wr[] = { t };
    vk_barrier_for_rw(NULL, 0, wr, 1, true, false);
    vkCmdFillBuffer(g_vk.commands,t->slab->buffer,t->offset,bytes,pattern);
    g_vk.dirty_transfer = 1;
    return vk_finish_command();
}

typedef struct {
    VkDeviceAddress w;
    VkDeviceAddress x;
    VkDeviceAddress y;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t row_bytes;
    uint32_t pad;
} VkQ8Push;

static int vk_q8_matvec(const ds4_gpu_tensor *out, const void *model_map,
                        uint64_t model_size, uint64_t weight_offset,
                        uint32_t in_dim, uint32_t out_dim,
                        const ds4_gpu_tensor *x, uint32_t n_tok) {
    if (g_vk.subgroup.subgroupSize != 32 ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        !(g_vk.subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        !n_tok || n_tok > 5 || !out || !x || !in_dim || !out_dim ||
        (in_dim % 32u) != 0 || (x->address & 15u)) return 0;
    uint64_t rowb = (uint64_t)(in_dim / 32u) * 34u;
    if (out->size < (uint64_t)n_tok * out_dim * 4 ||
        x->size < (uint64_t)n_tok * in_dim * 4) return 0;
    if (weight_offset > model_size || rowb * out_dim > model_size - weight_offset)
        return 0;
    VkDeviceAddress waddr = model_address(model_map,model_size,weight_offset,rowb*out_dim);
    if (!waddr) return 0;
    struct { VkDeviceAddress w, x, y; uint32_t cols, rows, row_bytes, type, tokens; } pc = {
        waddr, x->address, out->address, in_dim, out_dim, (uint32_t)rowb, 8u, n_tok
    };
    uint32_t t_batch = (n_tok >= 2u && n_tok <= 5u) ? n_tok : 1u;
    uint32_t coop = out_dim <= 640u ? 1u : 0u;
    uint32_t nr_sg = coop ? 2u : (out_dim >= 2048u ? 4u : 2u);
    uint32_t nr = coop ? nr_sg : (4u * nr_sg);
    uint32_t rb = (out_dim + nr - 1u) / nr;
    const uint32_t spec[] = { 8u, nr_sg, coop | (t_batch << 1u) };
    const ds4_gpu_tensor *rd[] = { x };
    const ds4_gpu_tensor *wr[] = { out };
    return vk_dispatch_rw("dense_mv_fast", &pc, sizeof(pc),
                          rb < 65535u ? rb : 65535u,
                          (rb + 65534u) / 65535u, t_batch > 1u ? 1u : n_tok, NULL, spec, rd, 1, wr, 1);
}

static int tensor_bounds(const ds4_gpu_tensor *t, uint64_t offset, uint64_t bytes) {
    return t && offset <= t->size && bytes <= t->size - offset;
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    if (!vulkan_init() || bytes == 0) return NULL;
    VkSlab *s = slab_for(bytes);
    if (!s) return NULL;
    uint64_t off = slab_alloc(s, bytes);
    if (off == UINT64_MAX) return NULL;
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    if (!t) { slab_free(s, off, bytes); return NULL; }
    t->slab = s;
    t->offset = off;
    t->size = bytes;
    t->alloc_size = align_up(bytes, DS4_VK_ALIGN);
    t->address = s->address + off;
    t->owns = 1;
    return t;
}

ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!base || offset > base->size || bytes > base->size - offset) return NULL;
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->slab = base->slab;
    t->offset = base->offset + offset;
    t->size = bytes;
    t->alloc_size = 0;
    t->address = base->address + offset;
    t->owns = 0;
    return t;
}

void ds4_gpu_tensor_free(ds4_gpu_tensor *t) {
    if (!t) return;
    if (t->owns && t->slab) { vk_submit_pending(); slab_free(t->slab, t->offset, t->alloc_size); }
    free(t);
}

int ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor_bounds(t, offset, bytes) || !vk_submit_pending()) return 0;
    memcpy(t->slab->map + t->offset + offset, data, bytes);
    return 1;
}

int ds4_vulkan_tensor_write_unsync(ds4_gpu_tensor *t, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor_bounds(t, offset, bytes)) return 0;
    memcpy(t->slab->map + t->offset + offset, data, bytes);
    return 1;
}

int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t offset, void *data, uint64_t bytes) {
    if (!tensor_bounds(t, offset, bytes) || !vk_submit_pending()) return 0;
    memcpy(data, t->slab->map + t->offset + offset, bytes);
    return 1;
}

int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *t,float value,uint64_t count) {
    if (!t || count>t->size/4) return 0;
    uint32_t bits;memcpy(&bits,&value,4);
    return vk_fill(t,bits,count*4);
}

int ds4_gpu_begin_commands(void) {
    if (!vulkan_init()) return 0;
    g_commands_active = 1;
    return 1;
}

int ds4_gpu_end_commands(void) {
    g_commands_active = 0;
    return ds4_gpu_synchronize();
}

int ds4_gpu_commands_active(void) { return g_commands_active; }
int ds4_gpu_flush_commands(void) { return g_initialized ? vk_submit_async() : 0; }
int ds4_gpu_flush_encoder(void) { return 1; }
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *t) { return t ? t->size : 0; }
void *ds4_gpu_tensor_contents(ds4_gpu_tensor *t) { vk_submit_pending(); return t ? t->slab->map + t->offset : NULL; }
ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes) { return ds4_gpu_tensor_alloc(bytes); }
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst,uint64_t doff,const ds4_gpu_tensor *src,uint64_t soff,uint64_t bytes) {
    if (!tensor_bounds(dst,doff,bytes) || !tensor_bounds(src,soff,bytes)) return 0;
    if (!bytes) return 1;
    uint64_t d=dst->offset+doff,s=src->offset+soff;
    if (dst->slab==src->slab && d==s) return 1;
    if (((d|s|bytes)&3) || (dst->slab==src->slab && d<s+bytes && s<d+bytes)) {
        if (!vk_submit_pending()) return 0;
        memmove(dst->slab->map+d,src->slab->map+s,bytes);return 1;
    }
    if (!vk_begin_pending()) return 0;
    const ds4_gpu_tensor *rd[] = { src };
    const ds4_gpu_tensor *wr[] = { dst };
    vk_barrier_for_rw(rd, 1, wr, 1, true, false);
    VkBufferCopy copy={.srcOffset=s,.dstOffset=d,.size=bytes};
    vkCmdCopyBuffer(g_vk.commands,src->slab->buffer,dst->slab->buffer,1,&copy);
    g_vk.dirty_transfer = 1;
    return vk_finish_command();
}
uint64_t ds4_gpu_recommended_working_set_size(void) {
    if (!vulkan_init()) return 0;
    return g_vk.mem_props.memoryHeaps[0].size;
}
void ds4_gpu_print_memory_report(const char *label) {
    uint64_t bytes = 0;
    for (VkSlab *s = g_slabs; s; s = s->next) bytes += s->size;
    for (uint32_t i = 0; i < g_model_map_count; i++) bytes += g_model_maps[i].slab->size;
    fprintf(stderr, "ds4 vulkan: %s: %.2f GiB allocated\n", label, bytes / 1073741824.0);
}

int ds4_gpu_synchronize(void) {
    if (!g_initialized) return 0;
    return vk_submit_pending();
}

typedef struct {
    VkDeviceAddress out_data,a,b,c,d,e,f,g;
    uint32_t mode,rows,dim,hc,slots,stride,count;
    float scale,eps,limit;
} VkUtilPush;

int ds4_gpu_qwen4_argmax_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *scratch,
                                const ds4_gpu_tensor *logits, uint32_t n_vocab) {
    if (!n_vocab || n_vocab>INT32_MAX || !tensor_bounds(out_idx,0,4) || !tensor_bounds(logits,0,(uint64_t)n_vocab*4)) return 0;
    uint32_t groups = (n_vocab + 4095u) / 4096u;
    if (groups > 1u && scratch && tensor_bounds(scratch, 0, (uint64_t)groups * 8u)) {
        VkUtilPush p1={.out_data=scratch->address,.a=logits->address,.mode=7,.count=n_vocab};
        const uint32_t sp1[3]={7u,0u,0u};
        const ds4_gpu_tensor *rd1[] = { logits }, *wr1[] = { scratch };
        if (!vk_dispatch_rw("qwen_util",&p1,sizeof(p1),groups,1,1,NULL,sp1,rd1,1,wr1,1)) return 0;
        VkUtilPush p2={.out_data=out_idx->address,.a=scratch->address,.mode=8,.count=groups};
        const uint32_t sp2[3]={8u,0u,0u};
        const ds4_gpu_tensor *rd2[] = { scratch }, *wr2[] = { out_idx };
        return vk_dispatch_rw("qwen_util",&p2,sizeof(p2),1,1,1,NULL,sp2,rd2,1,wr2,1);
    }
    VkUtilPush pc={.out_data=out_idx->address,.a=logits->address,.mode=5,.count=n_vocab};
    const uint32_t sp[3]={5u,0u,0u};
    const ds4_gpu_tensor *rd[] = { logits }, *wr[] = { out_idx };
    return vk_dispatch_rw("qwen_util",&pc,sizeof(pc),1,1,1,NULL,sp,rd,1,wr,1);
}

/* -------------------------------------------------------------------------
 * Model weight lookup and CPU reference operations.
 *
 * The reference operations run on the CPU against Vulkan-visible memory. They
 * serve weight formats that have no shader.
 * ---------------------------------------------------------------------- */

static float vk_f16_to_f32(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, sizeof(f));
    return (float)f;
}

/* File offsets remain the public ABI; SSD maps pack only static tensors. */
static int model_location(const void *map, uint64_t size, uint64_t offset,
        uint64_t bytes, VkModelMap **found, uint64_t *packed) {
    if (!map || offset>size || bytes>size-offset) return 0;
    for (uint32_t i=0;i<g_model_map_count;i++) {
        VkModelMap *m=&g_model_maps[i];
        if (m->host!=map || size>m->size) continue;
        if (!m->span_count) { *found=m; *packed=offset; return 1; }
        for (uint32_t j=0;j<m->span_count;j++) {
            const VkModelSpan *r=&m->spans[j];
            if (offset>=r->offset && offset-r->offset<=r->size && bytes<=r->size-(offset-r->offset)) {
                *found=m; *packed=r->packed+offset-r->offset; return 1;
            }
        }
    }
    return 0;
}
static const uint8_t *model_bytes(const void *map, uint64_t size, uint64_t offset, uint64_t bytes) {
    if (map == g_model_map_host && g_model_map_flat && size <= g_model_map_size &&
        offset <= size && bytes <= size - offset) {
        for (uint32_t i = 0; i < g_model_map_count; i++) {
            if (g_model_maps[i].host == map) return g_model_maps[i].slab->map + offset;
        }
    }
    VkModelMap *m; uint64_t packed;
    return model_location(map,size,offset,bytes,&m,&packed)?m->slab->map+packed:NULL;
}

const void *ds4_vulkan_model_host_ptr(const void *map, uint64_t size,
                                      uint64_t offset, uint64_t bytes) {
    return model_bytes(map, size, offset, bytes);
}

static float *tensor_host(ds4_gpu_tensor *t) {
    vk_submit_pending();
    return t ? (float *)(t->slab->map + t->offset) : NULL;
}

static const float *tensor_host_const(const ds4_gpu_tensor *t) {
    vk_submit_pending();
    return t ? (const float *)(t->slab->map + t->offset) : NULL;
}

static uint64_t type_row_bytes(uint32_t type, uint32_t n) {
    switch (type) {
    case 0: return (uint64_t)n * 4;
    case 1: case 30: return (uint64_t)n * 2;
    case 2: return n % 32 ? 0 : (uint64_t)(n / 32) * 18;
    case 8: return n % 32 ? 0 : (uint64_t)(n / 32) * 34;
    case 10: return n % 256 ? 0 : (uint64_t)(n / 256) * 84;
    case 12: return n % 256 ? 0 : (uint64_t)(n / 256) * 144;
    case 16: return n % 256 ? 0 : (uint64_t)(n / 256) * 66;
    case 39: return n % 32 ? 0 : (uint64_t)(n / 32) * 17;
    default: return 0;
    }
}

static double weight_elem(uint32_t type, const uint8_t *row, uint32_t index) {
    switch (type) {
    case 0:
        return ((const float *)row)[index];
    case 1:
        return vk_f16_to_f32(((const uint16_t *)row)[index]);
    case 30: {
        uint16_t h = ((const uint16_t *)row)[index];
        uint32_t u = (uint32_t)h << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        return f;
    }
    case 2: {
        uint32_t b = index / 32u, j = index % 32u;
        const uint8_t *blk = row + (uint64_t)b * 18u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        uint8_t byte = blk[2 + (j & 15u)];
        uint32_t q = j < 16u ? (byte & 0xfu) : (byte >> 4);
        return (double)vk_f16_to_f32(dh) * ((double)q - 8.0);
    }
    case 8: {
        uint32_t b = index / 32u, j = index % 32u;
        const uint8_t *blk = row + (uint64_t)b * 34u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        int8_t q = (int8_t)blk[2 + j];
        return (double)vk_f16_to_f32(dh) * (double)q;
    }
    case 10: {
        uint32_t b = index / 256u, e = index % 256u;
        uint32_t g = e / 16u, l = e % 16u;
        const uint8_t *blk = row + (uint64_t)b * 84u;
        uint16_t dh, mh;
        memcpy(&dh, blk + 80, 2);
        memcpy(&mh, blk + 82, 2);
        uint32_t sc = blk[g] & 0xfu, mn = blk[g] >> 4;
        uint32_t q_base = 32u * (g / 8u) + 16u * (g & 1u);
        uint32_t shift = ((g / 2u) & 3u) * 2u;
        uint8_t byte = blk[16u + q_base + l];
        uint32_t q = (byte >> shift) & 0x3u;
        return (double)vk_f16_to_f32(dh) * (double)sc * (double)q -
               (double)vk_f16_to_f32(mh) * (double)mn;
    }
    case 12: {
        uint32_t b = index / 256u, e = index % 256u;
        uint32_t g = e / 32u, j = e % 32u;
        const uint8_t *blk = row + (uint64_t)b * 144u;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        const uint8_t *sc = blk + 4;
        uint32_t scale, mn;
        if (g < 4) {
            scale = sc[g] & 63u;
            mn = sc[g + 4] & 63u;
        } else {
            scale = (sc[g + 4] & 0xfu) | (((sc[g - 4] >> 6) & 3u) << 4);
            mn = ((sc[g + 4] >> 4) & 0xfu) | (((sc[g] >> 6) & 3u) << 4);
        }
        const uint8_t *qs = blk + 16;
        uint8_t byte = qs[(g >> 1) * 32u + j];
        uint32_t q = (g & 1u) ? (byte >> 4) : (byte & 0xfu);
        return (double)vk_f16_to_f32(dh) * (double)scale * (double)q -
               (double)vk_f16_to_f32(mh) * (double)mn;
    }
    case 16: {
        uint32_t b = index / 256u, e = index % 256u;
        uint32_t ib = e / 32u, j = (e % 32u) / 8u, i = e % 8u;
        const uint8_t *blk = row + (uint64_t)b * 66u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const uint8_t *q = blk + 2 + ib * 8u;
        uint32_t aux_g = (uint32_t)q[0] | ((uint32_t)q[1] << 8) |
                         ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
        uint32_t aux_s = (uint32_t)q[4] | ((uint32_t)q[5] << 8) |
                         ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 24);
        uint32_t grid_idx = (aux_g >> (8u * j)) & 0xffu;
        uint32_t signs = ds4_iq2_ksigns[(aux_s >> (7u * j)) & 127u];
        uint64_t grid = ds4_iq2_grid[grid_idx];
        uint32_t gb = (uint32_t)((grid >> (8u * i)) & 0xffu);
        double dl = (double)vk_f16_to_f32(dh) *
                    (0.5 + (double)(aux_s >> 28)) * 0.25;
        return dl * (double)gb * (((signs >> i) & 1u) ? -1.0 : 1.0);
    }
    case 39: {
        static const double mxfp4_values[16] = {
            0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6
        };
        uint32_t b = index / 32u, e = index % 32u;
        const uint8_t *blk = row + (uint64_t)b * 17u;
        uint32_t eb = blk[0];
        double scale = ldexp(1.0, (int)eb - 127);
        uint8_t byte = blk[1 + (e & 15u)];
        uint32_t nib = e < 16u ? (byte & 0xfu) : (byte >> 4);
        return scale * mxfp4_values[nib];
    }
    default:
        return 0.0;
    }
}

static double weight_dot(uint32_t type, const uint8_t *row, uint32_t start,
                         uint32_t n, const float *x) {
    double acc = 0.0;
    if (type == 8) {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = start + i;
            uint32_t b = idx / 32u, j = idx % 32u;
            const uint8_t *blk = row + (uint64_t)b * 34u;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            acc += (double)vk_f16_to_f32(dh) * (double)(int8_t)blk[2 + j] * (double)x[i];
        }
        return acc;
    }
    for (uint32_t i = 0; i < n; i++)
        acc += weight_elem(type, row, start + i) * (double)x[i];
    return acc;
}

static int vk_matmul_impl(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                            uint64_t weight_offset, uint32_t type, uint32_t in_dim,
                            uint32_t out_dim, const ds4_gpu_tensor *x, uint32_t n_tok,
                            int exact_fp32) {
    if (!out || !x || !in_dim || !out_dim || !n_tok) return 0;
    if (out->size < (uint64_t)n_tok * out_dim * 4) return 0;
    if (x->size < (uint64_t)n_tok * in_dim * 4) return 0;
    uint64_t rowb = type_row_bytes(type, in_dim);
    if (!rowb) return 0;
    if (type == 0 || type == 1 || type == 2 || type == 8 || type == 30) {
        VkDeviceAddress addr = model_address(model_map,model_size,weight_offset,rowb*out_dim);
        if (!addr) return 0;
        struct { VkDeviceAddress w, x, y; uint32_t cols, rows, row_bytes, type, tokens; } pc = {
            addr, x->address, out->address, in_dim, out_dim, (uint32_t)rowb, type, n_tok
        };
        if (rowb > UINT32_MAX || n_tok > g_vk.props.limits.maxComputeWorkGroupCount[2]) return 0;
        const uint32_t spec[] = { type, 0u, 0u };
        const ds4_gpu_tensor *rd[] = { x };
        const ds4_gpu_tensor *wr[] = { out };
        if (n_tok >= 8u && g_vk.subgroup.subgroupSize == 32u) {
            if (exact_fp32 && g_vk.coop_mat_f32 && vk_smem_ok(8448u)) {
                uint32_t rb = (out_dim + 31u) / 32u;
                uint32_t tb = (n_tok + 31u) / 32u;
                if (tb <= g_vk.props.limits.maxComputeWorkGroupCount[2])
                    return vk_dispatch_rw("dense_mm_f32", &pc, sizeof(pc),
                                          rb < 65535u ? rb : 65535u,
                                          (rb + 65534u) / 65535u, tb, NULL, spec, rd, 1, wr, 1);
            } else if (!exact_fp32 && n_tok > 8u && g_vk.coop_mat_f16 && vk_smem_ok(6912u)) {
                uint32_t fast_aligned = ((in_dim & 31u) == 0u && (x->address & 15u) == 0u &&
                    (type == 8u || ((type == 1u || type == 30u) && ((addr | rowb) & 15u) == 0u))) ? 1u : 0u;
                const uint32_t mm_spec[] = { type, fast_aligned, 0u };
                uint32_t rb = (out_dim + 63u) / 64u;
                /* A short prompt and narrow BF16 output leave too few 64-row tiles
                 * to occupy the M1 Max. Keep the same K order in smaller tiles. */
                if (type == 30u && fast_aligned && out_dim <= 640u && n_tok <= 64u) {
                    return vk_dispatch_rw("dense_mm_f16_16", &pc, sizeof(pc),
                                          (n_tok + 15u) / 16u, (out_dim + 15u) / 16u, 1,
                                          NULL, mm_spec, rd, 1, wr, 1);
                }
                int use_t32 = (n_tok <= 32u || out_dim <= 256u || !vk_smem_ok(9216u));
                if (use_t32) {
                    uint32_t tb = (n_tok + 31u) / 32u;
                    if (tb <= g_vk.props.limits.maxComputeWorkGroupCount[0] &&
                        (rb + 65534u) / 65535u <= g_vk.props.limits.maxComputeWorkGroupCount[2])
                        return vk_dispatch_rw("dense_mm_f16_32", &pc, sizeof(pc),
                                              tb, rb < 65535u ? rb : 65535u,
                                              (rb + 65534u) / 65535u, NULL, mm_spec, rd, 1, wr, 1);
                } else {
                    uint32_t tb = (n_tok + 63u) / 64u;
                    if (tb <= g_vk.props.limits.maxComputeWorkGroupCount[0] &&
                        (rb + 65534u) / 65535u <= g_vk.props.limits.maxComputeWorkGroupCount[2])
                        return vk_dispatch_rw("dense_mm_f16", &pc, sizeof(pc),
                                              tb, rb < 65535u ? rb : 65535u,
                                              (rb + 65534u) / 65535u, NULL, mm_spec, rd, 1, wr, 1);
                }
            }
        }
        if (g_vk.subgroup.subgroupSize == 32u &&
            (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
            (g_vk.subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            (x->address & 15u) == 0u && (n_tok == 1u || (in_dim & 3u) == 0u) &&
            ((type != 8u && type != 2u) || (in_dim % 32u) == 0u) &&
            (type != 0u || ((addr | rowb) & 15u) == 0u)) {
            uint32_t t_batch = (n_tok >= 2u && n_tok <= 5u) ? n_tok : 1u;
            uint32_t coop = (out_dim <= 640u && type != 2u) ? 1u : 0u;
            uint32_t nr_sg = coop ? 2u :
                (((type == 8u && out_dim >= 2048u) ||
                  (type == 30u && out_dim >= 4096u)) ? 4u : 2u);
            if (type == 0u && out_dim >= 256u) {
                coop = 0u;
                nr_sg = 1u;
            }
            uint32_t nr = coop ? nr_sg : (4u * nr_sg);
            uint32_t rb = (out_dim + nr - 1u) / nr;
            const uint32_t mv_spec[] = { type, nr_sg, coop | (t_batch << 1u) };
            return vk_dispatch_rw("dense_mv_fast", &pc, sizeof(pc),
                                  rb < 65535u ? rb : 65535u,
                                  (rb + 65534u) / 65535u, t_batch > 1u ? 1u : n_tok, NULL, mv_spec, rd, 1, wr, 1);
        }
        return vk_dispatch_rw("dense", &pc, sizeof(pc), out_dim < 65535u ? out_dim : 65535u,
                              (out_dim + 65534u) / 65535u, (n_tok+7)/8, NULL, NULL, rd, 1, wr, 1);
    }
    const uint8_t *w = model_bytes(model_map, model_size, weight_offset,
                                   rowb * out_dim);
    if (!w) return 0;
    const float *xv = tensor_host_const(x);
    float *ov = tensor_host(out);
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t r = 0; r < out_dim; r++)
            ov[(uint64_t)t * out_dim + r] =
                (float)weight_dot(type, w + (uint64_t)r * rowb, 0, in_dim,
                                  xv + (uint64_t)t * in_dim);
    return 1;
}

static int vk_matmul(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                       uint64_t weight_offset, uint32_t type, uint32_t in_dim,
                       uint32_t out_dim, const ds4_gpu_tensor *x, uint32_t n_tok) {
    return vk_matmul_impl(out, model_map, model_size, weight_offset, type, in_dim,
                          out_dim, x, n_tok, type == 0);
}

int ds4_gpu_matmul_f32_tensor(ds4_gpu_tensor *out, const void *model_map,
                              uint64_t model_size, uint64_t weight_offset,
                              uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    return vk_matmul_impl(out, model_map, model_size, weight_offset, 0,
                          (uint32_t)in_dim, (uint32_t)out_dim, x, (uint32_t)n_tok, 1);
}

int ds4_gpu_matmul_f16_tensor(ds4_gpu_tensor *out, const void *model_map,
                              uint64_t model_size, uint64_t weight_offset,
                              uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    return vk_matmul_impl(out, model_map, model_size, weight_offset, 1,
                          (uint32_t)in_dim, (uint32_t)out_dim, x, (uint32_t)n_tok, 0);
}

int ds4_gpu_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *model_map,
                               uint64_t model_size, uint64_t weight_offset,
                               uint64_t in_dim, uint64_t out_dim,
                               const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    if (vk_q8_matvec(out, model_map, model_size, weight_offset,
                     (uint32_t)in_dim, (uint32_t)out_dim, x, (uint32_t)n_tok))
        return 1;
    return vk_matmul_impl(out, model_map, model_size, weight_offset, 8,
                          (uint32_t)in_dim, (uint32_t)out_dim, x, (uint32_t)n_tok, 0);
}

int ds4_gpu_qwen4_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *model_map,
                                     uint64_t model_size, uint64_t weight_offset,
                                     uint64_t in_dim, uint64_t out_dim,
                                     const ds4_gpu_tensor *x, uint64_t n_tok) {
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size, weight_offset,
                                      in_dim, out_dim, x, n_tok);
}

int ds4_gpu_qwen4_dense_mm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t weight_offset, uint32_t weight_type,
                                  uint32_t n_tokens, uint32_t in_dim,
                                  uint32_t out_rows) {
    if (weight_type == 8u &&
        vk_q8_matvec(out, model_map, model_size, weight_offset, in_dim,
                     out_rows, x, n_tokens))
        return 1;
    return vk_matmul_impl(out, model_map, model_size, weight_offset, weight_type,
                          in_dim, out_rows, x, n_tokens, 1);
}

typedef struct {
    VkDeviceAddress x;
    VkDeviceAddress w[4];
    VkDeviceAddress y[4];
    uint32_t rows[4];
    uint32_t rb[4];
    uint32_t types_packed;
    uint32_t cols, n_out, tokens;
} VkMultiMvPush;

static int vk_multi_mv_dispatch(
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t in_dim,
        uint32_t n_out, ds4_gpu_tensor *const *outs,
        const void *model_map, uint64_t model_size, const uint64_t *offsets,
        const uint32_t *types, const uint32_t *out_rows) {
    if (!n_out || n_out > 4u || n_tokens == 0u || n_tokens > 8u) return 0;
    if (g_vk.subgroup.subgroupSize != 32u ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        !(g_vk.subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        (x->address & 15u) != 0u || (n_tokens > 1u && (in_dim & 3u) != 0u) ||
        x->size < (uint64_t)n_tokens * in_dim * 4) return 0;
    VkMultiMvPush pc = { .x = x->address, .cols = in_dim, .n_out = n_out, .tokens = n_tokens };
    uint64_t total_rg = 0;
    uint32_t all_q8 = 1u, all_bf16 = 1u, all_f32 = 1u;
    for (uint32_t i = 0; i < n_out; i++) {
        if (types[i] != 8u) all_q8 = 0u;
        if (types[i] != 30u) all_bf16 = 0u;
        if (types[i] != 0u) all_f32 = 0u;
    }
    uint32_t t_batch = (n_tokens >= 2u && n_tokens <= 4u) ? n_tokens : 1u;
    uint32_t type_mode = all_q8 ? 1u : (all_bf16 ? 2u : 0u);
    uint32_t nr_sg = (t_batch > 1u)
        ? (all_q8 ? 4u : (all_bf16 ? 2u : 1u))
        : (all_f32 ? 1u : 2u);
    uint32_t nr_wg = 4u * nr_sg;
    for (uint32_t i = 0; i < n_out; i++) {
        uint32_t t = types[i], r = out_rows[i];
        if (!outs[i] || !r || outs[i]->size < (uint64_t)n_tokens * r * 4) return 0;
        if (t != 0u && t != 1u && t != 2u && t != 8u && t != 30u) return 0;
        if ((t == 8u || t == 2u) && (in_dim % 32u) != 0u) return 0;
        uint64_t rb = type_row_bytes(t, in_dim);
        if (!rb || rb > UINT32_MAX) return 0;
        VkDeviceAddress wa = model_address(model_map, model_size, offsets[i], rb * r);
        if (!wa) return 0;
        if (t == 0u && ((wa | rb) & 15u) != 0u) return 0;
        pc.w[i] = wa;
        pc.y[i] = outs[i]->address;
        pc.rows[i] = r;
        pc.rb[i] = (uint32_t)rb;
        pc.types_packed |= (t & 0xffu) << (i * 8u);
        total_rg += (r + nr_wg - 1u) / nr_wg;
    }
    if (!total_rg || total_rg > g_vk.props.limits.maxComputeWorkGroupCount[0] ||
        n_tokens > g_vk.props.limits.maxComputeWorkGroupCount[2]) return 0;
    const uint32_t spec[3] = { type_mode, nr_sg, t_batch };
    const ds4_gpu_tensor *rd[] = { x };
    const ds4_gpu_tensor *wr[6];
    for (uint32_t i = 0; i < n_out; i++) wr[i] = outs[i];
    return vk_dispatch_rw("dense_mv_multi", &pc, sizeof(pc), (uint32_t)total_rg, 1, t_batch > 1u ? 1u : n_tokens, NULL, spec, rd, 1, wr, n_out);
}

int ds4_gpu_qwen4_decode_fusions_enabled(void) {
    if (g_decode_fusions_cached < 0) {
        const char *env = getenv("DS4_QWEN4_DECODE_FUSIONS");
        g_decode_fusions_cached = (env && env[0]) ? (atoi(env) != 0) : 1;
    }
    return g_decode_fusions_cached;
}

int ds4_gpu_qwen4_q8_pair_tensor(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t weight0_offset, uint64_t weight1_offset,
                                 uint64_t in_dim, uint64_t out0_dim,
                                 uint64_t out1_dim, const ds4_gpu_tensor *x,
                                 uint64_t n_tok) {
    if (!in_dim || ((out0_dim | out1_dim) & 1u) || n_tok == 0 || n_tok > 4 ||
        (in_dim & 31u) != 0 || out0_dim == 0 || out1_dim == 0 ||
        in_dim > UINT32_MAX || out0_dim > UINT32_MAX || out1_dim > UINT32_MAX)
        return 0;
    ds4_gpu_tensor *outs[2] = { out0, out1 };
    const uint64_t offs[2] = { weight0_offset, weight1_offset };
    const uint32_t types[2] = { 8u, 8u };
    const uint32_t rows[2] = { (uint32_t)out0_dim, (uint32_t)out1_dim };
    if (vk_multi_mv_dispatch(x, (uint32_t)n_tok, (uint32_t)in_dim, 2u, outs,
                             model_map, model_size, offs, types, rows))
        return 1;
    if (vk_q8_matvec(out0, model_map, model_size, weight0_offset,
                     (uint32_t)in_dim, (uint32_t)out0_dim, x, (uint32_t)n_tok) &&
        vk_q8_matvec(out1, model_map, model_size, weight1_offset,
                     (uint32_t)in_dim, (uint32_t)out1_dim, x, (uint32_t)n_tok))
        return 1;
    if (!vk_matmul(out0, model_map, model_size, weight0_offset, 8,
                     (uint32_t)in_dim, (uint32_t)out0_dim, x, (uint32_t)n_tok))
        return 0;
    return vk_matmul(out1, model_map, model_size, weight1_offset, 8,
                       (uint32_t)in_dim, (uint32_t)out1_dim, x, (uint32_t)n_tok);
}


static double sigmoid_d(double x) {
    return x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
}

static double silu_d(double x) {
    return x * sigmoid_d(x);
}

int ds4_gpu_swiglu_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
                           const ds4_gpu_tensor *up, uint32_t n, float clamp, float weight) {
    if (!n || !tensor_bounds(out,0,(uint64_t)n*4) || !tensor_bounds(gate,0,(uint64_t)n*4) || !tensor_bounds(up,0,(uint64_t)n*4)) return 0;
    VkUtilPush pc={.out_data=out->address,.a=gate->address,.b=up->address,.count=n,.scale=weight,.limit=clamp};
    const uint32_t spec[3]={0u,0u,0u};
    const ds4_gpu_tensor *rd[] = { gate, up }, *wr[] = { out };
    return vk_dispatch_rw("qwen_util",&pc,sizeof(pc),(n+127)/128,1,1,NULL,spec,rd,2,wr,1);
}

typedef struct {
    VkDeviceAddress r,x,inj,gamma,w,lo,out_data;
    uint32_t mode,tokens,embd,hc,ninj,rank,type,row_bytes;
    float eps;
} VkHcPush;

int ds4_gpu_qwen4_hc_lo_act_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *lo,
                                    uint32_t tokens, uint32_t hc, uint32_t rank) {
    uint64_t n=(uint64_t)tokens*rank;
    if (!hc || !n || !tensor_bounds(out,0,n*4) || !tensor_bounds(lo,0,n*4)) return 0;
    VkHcPush pc={.lo=lo->address,.out_data=out->address,.mode=5,.tokens=tokens,.hc=hc,.rank=rank};
    const uint32_t spec[3]={5u,0u,0u};
    const ds4_gpu_tensor *rd[] = { lo }, *wr[] = { out };
    return vk_dispatch_rw("qwen_hc",&pc,sizeof(pc),(n+127)/128,1,1,NULL,spec,rd,1,wr,1);
}

int ds4_gpu_qwen4_batch_mm_q8_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
    const void *map, uint64_t size, uint64_t off, uint32_t tokens, uint32_t cols, uint32_t rows) {
    return vk_matmul_impl(out, map, size, off, 8, cols, rows, x, tokens, 1);
}

int ds4_gpu_matmul_quant_tensor(ds4_gpu_tensor *out, const void *map, uint64_t size,
    uint64_t off, uint32_t type, uint64_t cols, uint64_t rows, const ds4_gpu_tensor *x, uint64_t tokens) {
    if (cols > UINT32_MAX || rows > UINT32_MAX || tokens > UINT32_MAX) return 0;
    return vk_matmul(out, map, size, off, type, cols, rows, x, tokens);
}

int ds4_gpu_qwen4_matmul_q8_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
    uint32_t cols, uint32_t rows, const ds4_gpu_tensor *x) {
    uint64_t rowb = type_row_bytes(8, cols);
    if (!rowb || !tensor_bounds(w, 0, rowb*rows) || !tensor_bounds(x, 0, (uint64_t)cols*4) ||
        !tensor_bounds(out, 0, (uint64_t)rows*4)) return 0;
    if ((x->address & 15u) || g_vk.subgroup.subgroupSize != 32 ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        !(g_vk.subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
        struct { VkDeviceAddress w,x,y; uint32_t cols,rows,row_bytes,type,tokens; } pc = {
            w->address,x->address,out->address,cols,rows,(uint32_t)rowb,8,1};
        return vk_dispatch("dense",&pc,sizeof(pc),rows<65535?rows:65535,(rows+65534)/65535,1);
    }
    VkQ8Push pc = {w->address, x->address, out->address, cols, rows, (uint32_t)rowb, 0};
    if (!pc.w) return 0;
    return vk_dispatch("q8_0_matvec_fast", &pc, sizeof(pc), rows, 1, 1);
}


static int hc_norm_impl(ds4_gpu_tensor *xn, ds4_gpu_tensor *inj_part,
                        const ds4_gpu_tensor *R, const void *model_map,
                        uint64_t model_size, uint64_t gamma_offset,
                        uint64_t inject_offset, uint32_t weight_type,
                        uint32_t T, uint32_t E, uint32_t hc, uint32_t n_inject,
                        float eps) {
    uint64_t dim=(uint64_t)E*hc, rowb=type_row_bytes(weight_type,dim);
    if (!T || !E || !hc || !rowb || rowb>UINT32_MAX || !tensor_bounds(xn,0,(uint64_t)T*dim*4) ||
        !tensor_bounds(R,0,(uint64_t)T*dim*4) ||
        (n_inject && !tensor_bounds(inj_part,0,(uint64_t)T*hc*8*n_inject*4))) return 0;
    VkDeviceAddress gamma=model_address(model_map,model_size,gamma_offset,dim*4);
    VkDeviceAddress inject=n_inject?model_address(model_map,model_size,inject_offset,rowb*n_inject):0;
    if (!gamma || (n_inject && !inject)) return 0;
    uint32_t mode = (n_inject && T > 8u) ? 6u : 0u;
    VkHcPush pc={.r=R->address,.x=xn->address,.inj=inj_part?inj_part->address:0,.gamma=gamma,.w=inject,
        .mode=mode,
        .tokens=T,.embd=E,.hc=hc,.ninj=n_inject,.type=weight_type,.row_bytes=rowb,.eps=eps};
    uint32_t gx = (n_inject && T <= 8u) ? (hc * 8u) : hc;
    const uint32_t spec[3]={mode,0u,n_inject ? weight_type : 99u};
    const ds4_gpu_tensor *rd[] = { R };
    const ds4_gpu_tensor *wr[] = { xn, n_inject ? inj_part : NULL };
    return vk_dispatch_rw("qwen_hc",&pc,sizeof(pc),gx,T,1,NULL,spec,rd,1,wr,n_inject ? 2u : 1u);
}

static int hc_combine_impl(ds4_gpu_tensor *R, const ds4_gpu_tensor *blk,
                           const ds4_gpu_tensor *inj, uint32_t T, uint32_t E,
                           uint32_t hc) {
    uint64_t dim=(uint64_t)E*hc;
    if (!T || !E || !hc || !tensor_bounds(R,0,(uint64_t)T*dim*4) ||
        !tensor_bounds(blk,0,(uint64_t)T*E*4) || !tensor_bounds(inj,0,(uint64_t)T*hc*8*hc*4)) return 0;
    VkHcPush pc={.r=R->address,.inj=inj->address,.lo=blk->address,.mode=3,.tokens=T,.embd=E,.hc=hc};
    const uint32_t spec[3]={3u,0u,0u};
    bool vec4_ok = ((E & 3u) == 0u) && (((R->address | blk->address) & 15u) == 0u);
    uint32_t gx = vec4_ok ? ((E / 4u + 127u) / 128u) : ((dim + 127u) / 128u);
    const ds4_gpu_tensor *rd[] = { R, blk, inj };
    const ds4_gpu_tensor *wr[] = { R };
    return vk_dispatch_rw("qwen_hc",&pc,sizeof(pc),gx,T,1,NULL,spec,rd,3,wr,1);
}

int ds4_gpu_qwen4_hc_norm_tensor(ds4_gpu_tensor *xn, ds4_gpu_tensor *inj_part,
                                 const ds4_gpu_tensor *R, const void *model_map,
                                 uint64_t model_size, uint64_t gamma_offset,
                                 uint64_t inject_offset, uint32_t weight_type,
                                 uint32_t n_tokens, uint32_t n_embd,
                                 uint32_t n_hc, uint32_t n_inject, float eps) {
    return hc_norm_impl(xn, inj_part, R, model_map, model_size, gamma_offset,
                        inject_offset, weight_type, n_tokens, n_embd, n_hc,
                        n_inject, eps);
}

int ds4_gpu_qwen4_hc_combine_tensor(ds4_gpu_tensor *R, const ds4_gpu_tensor *out,
                                    const ds4_gpu_tensor *inj, uint32_t n_tokens,
                                    uint32_t n_embd, uint32_t n_hc) {
    return hc_combine_impl(R, out, inj, n_tokens, n_embd, n_hc);
}

static int tensor_overlap(const ds4_gpu_tensor *a, const ds4_gpu_tensor *b) {
    if (!a || !b) return 1;
    if (a->slab != b->slab) return 0;
    return a->offset < b->offset + b->size && b->offset < a->offset + a->size;
}

int ds4_gpu_qwen4_hc_combine_norm_tensor(
        ds4_gpu_tensor *next_R, const ds4_gpu_tensor *blk,
        const ds4_gpu_tensor *old_inj, ds4_gpu_tensor *xn,
        ds4_gpu_tensor *inj_part, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t gamma_offset,
        uint64_t inject_offset, uint32_t weight_type, uint32_t n_tokens,
        uint32_t n_embd, uint32_t n_hc, uint32_t n_inject, float eps) {
    if (!next_R || !blk || !old_inj || !xn || !inj_part || !R) return 0;
    if (tensor_overlap(next_R, R) || tensor_overlap(inj_part, old_inj)) return 0;
    const uint64_t dim = (uint64_t)n_embd * n_hc;
    const uint64_t rowb = type_row_bytes(weight_type, (uint32_t)dim);
    if (!n_tokens || !n_embd || !n_hc || !rowb || rowb > UINT32_MAX || n_inject > 4u ||
        !tensor_bounds(next_R, 0, (uint64_t)n_tokens * dim * 4) ||
        !tensor_bounds(R, 0, (uint64_t)n_tokens * dim * 4) ||
        !tensor_bounds(blk, 0, (uint64_t)n_tokens * n_embd * 4) ||
        !tensor_bounds(old_inj, 0, (uint64_t)n_tokens * n_hc * 8 * n_hc * 4) ||
        !tensor_bounds(xn, 0, (uint64_t)n_tokens * dim * 4) ||
        (n_inject && !tensor_bounds(inj_part, 0, (uint64_t)n_tokens * n_hc * 8 * n_inject * 4))) return 0;
    VkDeviceAddress gamma = model_address(model_map, model_size, gamma_offset, dim * 4);
    VkDeviceAddress inject = n_inject ? model_address(model_map, model_size, inject_offset, rowb * n_inject) : 0;
    if (!gamma || (n_inject && !inject)) return 0;
    struct {
        VkDeviceAddress next_r, r, blk, old_inj, xn, inj_part, gamma, w_inject;
        uint32_t tokens, embd, hc, ninj, type, row_bytes;
        float eps;
    } pc = {
        next_R->address, R->address, blk->address, old_inj->address,
        xn->address, inj_part->address, gamma, inject,
        n_tokens, n_embd, n_hc, n_inject, weight_type, (uint32_t)rowb, eps
    };
    const ds4_gpu_tensor *rd[] = { R, blk, old_inj };
    const ds4_gpu_tensor *wr[] = { next_R, xn, n_inject ? inj_part : NULL };
    const uint32_t spec[3] = { n_inject ? weight_type : 99u, n_inject, 0u };
    return vk_dispatch_rw("qwen_hc_combine_norm", &pc, sizeof(pc), n_inject ? n_hc * 8u : n_hc, n_tokens, 1,
                          NULL, spec, rd, 3, wr, n_inject ? 3u : 2u);
}

int ds4_gpu_qwen4_hc_gate_mix_tensor(
        ds4_gpu_tensor *mixed, const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc,
        uint32_t n_rank) {
    uint64_t dim=(uint64_t)n_embd*n_hc,rowb=type_row_bytes(weight_type,n_rank);
    if (!n_tokens || !n_embd || !n_hc || !n_rank || !rowb || rowb>UINT32_MAX ||
        !tensor_bounds(mixed,0,(uint64_t)n_tokens*n_embd*4) ||
        !tensor_bounds(xn,0,(uint64_t)n_tokens*dim*4) || !tensor_bounds(lo,0,(uint64_t)n_tokens*n_rank*4)) return 0;
    VkDeviceAddress w=model_address(model_map,model_size,up_offset,rowb*dim);
    if (!w) return 0;
    VkHcPush pc={.x=xn->address,.lo=lo->address,.w=w,.out_data=mixed->address,
        .mode=2,.tokens=n_tokens,.embd=n_embd,.hc=n_hc,.rank=n_rank,.type=weight_type,.row_bytes=rowb};
    const ds4_gpu_tensor *rd[] = { xn, lo }, *wr[] = { mixed };
    if (n_hc == 4u && (weight_type == 1u || weight_type == 30u) && n_rank <= 512u && (n_rank & 31u) == 0u &&
        ((w | rowb) & 7u) == 0u && g_vk.subgroup.subgroupSize == 32u &&
        g_vk.props.limits.maxComputeWorkGroupInvocations >= 256u &&
        g_vk.props.limits.maxComputeWorkGroupSize[0] >= 256u) {
        uint32_t t_batch = (n_tokens >= 2u && n_tokens <= 4u &&
                            (uint64_t)n_tokens * (n_rank >> 2u) <= 320u) ? n_tokens : 1u;
        uint32_t rank_spec = (n_rank == 320u && ((w | rowb) & 15u) == 0u) ? 1u
                           : (n_rank == 256u && ((w | rowb) & 15u) == 0u) ? 2u : 0u;
        const uint32_t mspec[3] = { rank_spec, t_batch, weight_type == 30u ? 1u : 0u };
        return vk_dispatch_rw("qwen_hc_mix", &pc, sizeof(pc), (n_embd + 7u) / 8u, t_batch > 1u ? 1u : n_tokens, 1,
                              NULL, mspec, rd, 2, wr, 1);
    }
    uint32_t nr_d = (n_hc == 4u && n_embd >= 256u) ? 2u : 1u;
    const uint32_t spec[3]={2u,nr_d,weight_type};
    uint32_t gx = (n_embd + 4u * nr_d - 1u) / (4u * nr_d);
    return vk_dispatch_rw("qwen_hc",&pc,sizeof(pc),gx,n_tokens,1,NULL,spec,rd,2,wr,1);
}

/* ---- Qwen gated delta-net ---- */
typedef struct {
    VkDeviceAddress x, state, a, b, out_data, snap, snap2;
    uint32_t mode, tokens, hk, hv, dim, kernel, snap_tok, snap2_tok;
    float eps;
} VkGdnPush;

static VkDeviceAddress model_address(const void *map, uint64_t size, uint64_t offset, uint64_t bytes) {
    if (map == g_model_map_host && g_model_map_flat && size <= g_model_map_size &&
        offset <= size && bytes <= size - offset) {
        return g_model_map_addr + offset;
    }
    VkModelMap *m; uint64_t packed;
    return model_location(map,size,offset,bytes,&m,&packed)?m->address+packed:0;
}

static int vk_gdn_conv(ds4_gpu_tensor *x, ds4_gpu_tensor *state, VkDeviceAddress weight,
    uint32_t tokens, uint32_t channels, uint32_t kernel, int silu,
    ds4_gpu_tensor *snap, uint32_t snap_tok, ds4_gpu_tensor *snap2, uint32_t snap2_tok) {
    uint64_t hist_bytes=(uint64_t)(kernel-1)*channels*4;
    if (!tokens || !channels || kernel<2 || !weight ||
        !tensor_bounds(x,0,(uint64_t)tokens*channels*4) || !tensor_bounds(state,0,hist_bytes) ||
        (snap && !tensor_bounds(snap,0,hist_bytes)) || (snap2 && !tensor_bounds(snap2,0,hist_bytes))) return 0;
    VkGdnPush pc={.x=x->address,.state=state->address,.a=weight,.tokens=tokens,
        .hk=silu,.dim=channels,.kernel=kernel,.snap=snap?snap->address:0,
        .snap2=snap2?snap2->address:0,.snap_tok=snap_tok,.snap2_tok=snap2_tok};
    const ds4_gpu_tensor *rd[] = { x, state };
    const ds4_gpu_tensor *wr[] = { x, state, snap, snap2 };
    return vk_dispatch_rw("qwen_gdn",&pc,sizeof(pc),(channels+127)/128,1,1,NULL,NULL,rd,2,wr,4);
}

int ds4_gpu_qwen4_conv_stream_tensor(ds4_gpu_tensor *x, ds4_gpu_tensor *state,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t weight_offset, uint32_t n_tokens,
                                     uint32_t n_channels, uint32_t conv_kernel,
                                     bool apply_silu) {
    return vk_gdn_conv(x,state,model_address(model_map,model_size,weight_offset,(uint64_t)n_channels*conv_kernel*4),
        n_tokens,n_channels,conv_kernel,apply_silu,NULL,0,NULL,0);
}

int ds4_gpu_qwen4_gdn_prep_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const void *model_map, uint64_t model_size, uint64_t ssm_a_offset,
        uint64_t dt_bias_offset, uint32_t n_tokens, uint32_t n_k_head,
        uint32_t n_v_head, uint32_t head_dim) {
    uint32_t C=(2*n_k_head+n_v_head)*head_dim;
    VkDeviceAddress ssm=model_address(model_map,model_size,ssm_a_offset,(uint64_t)n_v_head*4);
    VkDeviceAddress dt=model_address(model_map,model_size,dt_bias_offset,(uint64_t)n_v_head*4);
    if (!ssm || !dt || !n_tokens || !n_k_head || !n_v_head || !head_dim ||
        !tensor_bounds(qkv,0,(uint64_t)n_tokens*C*4) ||
        !tensor_bounds(a,0,(uint64_t)n_tokens*n_v_head*4) || !tensor_bounds(b,0,(uint64_t)n_tokens*n_v_head*4)) return 0;
    int fast_prep = (head_dim == 128u && (qkv->address & 15u) == 0u &&
                     g_vk.subgroup.subgroupSize == 32u &&
                     (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT));
    uint32_t max_h = n_k_head > n_v_head ? n_k_head : n_v_head;
    VkGdnPush pc={.x=qkv->address,.state=ssm,.a=a->address,.b=b->address,.out_data=dt,
        .mode=fast_prep ? 5u : 1u,.tokens=n_tokens,.hk=n_k_head,.hv=n_v_head,.dim=head_dim};
    const ds4_gpu_tensor *rw[] = { qkv, a, b };
    return vk_dispatch_rw("qwen_gdn",&pc,sizeof(pc),fast_prep ? (max_h + 3u) / 4u : max_h,n_tokens,1,NULL,NULL,rw,3,rw,3);
}

int ds4_gpu_qwen4_gdn_front_tensor(
        ds4_gpu_tensor *qkv, ds4_gpu_tensor *state, const ds4_gpu_tensor *mixed,
        ds4_gpu_tensor *ga, ds4_gpu_tensor *gb, const void *model_map,
        uint64_t model_size, uint64_t conv_offset, uint64_t alpha_offset,
        uint64_t beta_offset, uint64_t ssm_a_offset, uint64_t dt_bias_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_k_head,
        uint32_t n_v_head, uint32_t head_dim, uint32_t conv_kernel,
        uint32_t in_dim, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok) {
    uint32_t C=(2*n_k_head+n_v_head)*head_dim;
    uint64_t rowb = type_row_bytes(weight_type, in_dim);
    uint64_t hist_bytes = (uint64_t)(conv_kernel - 1u) * C * 4;
    if (n_tokens <= 4u && rowb && rowb <= UINT32_MAX && conv_kernel >= 2u && head_dim &&
        (weight_type == 0u || weight_type == 1u || weight_type == 2u || weight_type == 8u || weight_type == 30u) &&
        (weight_type != 8u || ((in_dim % 32u) == 0u && (mixed->address & 15u) == 0u && (n_tokens == 1u || (in_dim & 3u) == 0u))) &&
        tensor_bounds(qkv, 0, (uint64_t)n_tokens * C * 4) &&
        tensor_bounds(state, 0, hist_bytes) &&
        tensor_bounds(mixed, 0, (uint64_t)n_tokens * in_dim * 4) &&
        tensor_bounds(ga, 0, (uint64_t)n_tokens * n_v_head * 4) &&
        tensor_bounds(gb, 0, (uint64_t)n_tokens * n_v_head * 4) &&
        (!snap_state || tensor_bounds(snap_state, 0, hist_bytes)) &&
        (!snap2_state || tensor_bounds(snap2_state, 0, hist_bytes))) {
        VkDeviceAddress cw = model_address(model_map, model_size, conv_offset, (uint64_t)C * conv_kernel * 4);
        VkDeviceAddress aw = model_address(model_map, model_size, alpha_offset, rowb * n_v_head);
        VkDeviceAddress bw = model_address(model_map, model_size, beta_offset, rowb * n_v_head);
        VkDeviceAddress ssm = model_address(model_map, model_size, ssm_a_offset, (uint64_t)n_v_head * 4);
        VkDeviceAddress dt = model_address(model_map, model_size, dt_bias_offset, (uint64_t)n_v_head * 4);
        if (cw && aw && bw && ssm && dt) {
            struct {
                VkDeviceAddress qkv, state, mixed, ga, gb;
                VkDeviceAddress conv_w, alpha_w, beta_w, ssm_a, dt_bias;
                VkDeviceAddress snap, snap2;
                uint32_t tokens, hk, hv, dim, kernel, in_dim, weight_type, row_bytes;
                uint32_t snap_tok, snap2_tok;
            } pc = {
                qkv->address, state->address, mixed->address, ga->address, gb->address,
                cw, aw, bw, ssm, dt,
                snap_state ? snap_state->address : 0, snap2_state ? snap2_state->address : 0,
                n_tokens, n_k_head, n_v_head, head_dim, conv_kernel, in_dim, weight_type, (uint32_t)rowb,
                snap_tok, snap2_tok
            };
            uint32_t gx = n_k_head + n_v_head;
            const uint32_t spec[3] = { weight_type, 0u, 0u };
            const ds4_gpu_tensor *rd[] = { qkv, state, mixed };
            const ds4_gpu_tensor *wr[] = { qkv, state, ga, gb, snap_state, snap2_state };
            return vk_dispatch_rw("qwen_gdn_front", &pc, sizeof(pc), gx, 1, 1, NULL, spec, rd, 3, wr, 6);
        }
    }
    return vk_gdn_conv(qkv,state,model_address(model_map,model_size,conv_offset,(uint64_t)C*conv_kernel*4),
            n_tokens,C,conv_kernel,1,snap_state,snap_tok,snap2_state,snap2_tok) &&
        vk_matmul(ga,model_map,model_size,alpha_offset,weight_type,in_dim,n_v_head,mixed,n_tokens) &&
        vk_matmul(gb,model_map,model_size,beta_offset,weight_type,in_dim,n_v_head,mixed,n_tokens) &&
        ds4_gpu_qwen4_gdn_prep_tensor(qkv,ga,gb,model_map,model_size,ssm_a_offset,dt_bias_offset,
            n_tokens,n_k_head,n_v_head,head_dim);
}

int ds4_gpu_qwen4_gdn_scan_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t n_tokens,
        uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok) {
    uint32_t C=(2*n_k_head+n_v_head)*head_dim;
    uint64_t sb=(uint64_t)n_v_head*head_dim*head_dim*4;
    if (!n_tokens || !n_k_head || !n_v_head || !head_dim ||
        !tensor_bounds(qkv,0,(uint64_t)n_tokens*C*4) || !tensor_bounds(state,0,sb) ||
        !tensor_bounds(out,0,(uint64_t)n_tokens*n_v_head*head_dim*4) ||
        !tensor_bounds(a,0,(uint64_t)n_tokens*n_v_head*4) || !tensor_bounds(b,0,(uint64_t)n_tokens*n_v_head*4) ||
        (snap_state && !tensor_bounds(snap_state,0,sb)) || (snap2_state && !tensor_bounds(snap2_state,0,sb))) return 0;
    VkGdnPush pc={.x=qkv->address,.state=state->address,.a=a->address,.b=b->address,.out_data=out->address,
        .snap=snap_state?snap_state->address:0,.snap2=snap2_state?snap2_state->address:0,
        .mode=2,.tokens=n_tokens,.hk=n_k_head,.hv=n_v_head,.dim=head_dim,.snap_tok=snap_tok,.snap2_tok=snap2_tok};
    const ds4_gpu_tensor *rd[] = { qkv, a, b, state };
    const ds4_gpu_tensor *wr[] = { out, state, snap_state, snap2_state };
    if (!getenv("DS4_VK_GDN_REFERENCE") && head_dim == 128 && g_vk.subgroup.subgroupSize == 32 &&
        (g_vk.subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT)) {
        uint32_t t_spec = 0u;
        if (n_tokens == 1u && !snap_state && !snap2_state) t_spec = 4u;
        else if (n_tokens == 2u && snap_state && !snap2_state && snap_tok == 0u) t_spec = 2u;
        else if (n_tokens == 3u && snap_state && snap2_state && snap_tok == 0u && snap2_tok == 1u) t_spec = 3u;
        uint32_t has_snap = (snap_state || snap2_state) ? 1u : 0u;
        /* Prefill (t_spec == 0) uses 32-thread WGs (1024 WGs) for fine-grained
         * scheduling across long token loops; decode & MTP (t_spec = 2..4,
         * 2 rows/SG, 512 WGs) use 128-thread WGs for 2x register occupancy. */
        uint32_t wg_size = (t_spec != 0u) ? 128u : 32u;
        uint32_t gx = (t_spec != 0u) ? (head_dim / 8u) : (head_dim / 4u);
        const uint32_t spec[3] = { t_spec, wg_size, has_snap };
        return vk_dispatch_rw("qwen_gdn_scan",&pc,sizeof(pc),gx,n_v_head,1,NULL,spec,rd,4,wr,4);
    }
    return vk_dispatch_rw("qwen_gdn",&pc,sizeof(pc),head_dim,n_v_head,1,NULL,NULL,rd,4,wr,4);
}

int ds4_vulkan_qwen4_gdn_scan_out_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t norm_weight_offset,
        uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        float eps, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok) {
    if (getenv("DS4_VK_GDN_REFERENCE") || head_dim != 128u || !n_k_head || !n_v_head) return 0;
    uint32_t t_spec = 0u;
    if (n_tokens == 1u && !snap_state && !snap2_state) t_spec = 1u;
    else if (n_tokens == 2u && snap_state && !snap2_state && snap_tok == 0u) t_spec = 2u;
    else if (n_tokens == 3u && snap_state && snap2_state && snap_tok == 0u && snap2_tok == 1u) t_spec = 3u;
    else return 0;
    if (g_vk.subgroup.subgroupSize != 32u ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        g_vk.props.limits.maxComputeWorkGroupInvocations < 512u ||
        g_vk.props.limits.maxComputeWorkGroupSize[0] < 512u) return 0;
    uint32_t C = (2u * n_k_head + n_v_head) * head_dim;
    uint64_t sb = (uint64_t)n_v_head * head_dim * head_dim * 4;
    uint64_t ob = (uint64_t)n_tokens * n_v_head * head_dim * 4;
    VkDeviceAddress nw = model_address(model_map, model_size, norm_weight_offset, (uint64_t)head_dim * 4);
    if (!nw || !out || !state || !qkv || !a || !b || !z ||
        ((out->address | z->address | nw) & 15u) != 0u ||
        !tensor_bounds(qkv, 0, (uint64_t)n_tokens * C * 4) || !tensor_bounds(state, 0, sb) ||
        !tensor_bounds(out, 0, ob) || !tensor_bounds(z, 0, ob) ||
        !tensor_bounds(a, 0, (uint64_t)n_tokens * n_v_head * 4) ||
        !tensor_bounds(b, 0, (uint64_t)n_tokens * n_v_head * 4) ||
        (snap_state && !tensor_bounds(snap_state, 0, sb)) ||
        (snap2_state && !tensor_bounds(snap2_state, 0, sb))) return 0;
    struct {
        VkDeviceAddress x, state, a, b, out_data, z, norm_w, snap, snap2;
        uint32_t tokens, hk, hv, dim, snap_tok, snap2_tok;
        float eps;
    } pc = {
        qkv->address, state->address, a->address, b->address,
        out->address, z->address, nw,
        snap_state ? snap_state->address : 0, snap2_state ? snap2_state->address : 0,
        n_tokens, n_k_head, n_v_head, head_dim, snap_tok, snap2_tok, eps
    };
    uint32_t wg_x = (n_v_head <= 32u &&
                     g_vk.props.limits.maxComputeWorkGroupInvocations >= 1024u &&
                     g_vk.props.limits.maxComputeWorkGroupSize[0] >= 1024u) ? 1024u : 512u;
    const uint32_t spec[3] = { t_spec, wg_x, 0u };
    const ds4_gpu_tensor *rd[] = { qkv, a, b, state, z };
    const ds4_gpu_tensor *wr[] = { out, state, snap_state, snap2_state };
    return vk_dispatch_rw("qwen_gdn_scan_out", &pc, sizeof(pc), 1, n_v_head, 1, NULL, spec, rd, 5, wr, 4);
}

int ds4_gpu_qwen4_gdn_out_tensor(
        ds4_gpu_tensor *o, const ds4_gpu_tensor *z, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_tokens,
        uint32_t n_head, uint32_t head_dim, float eps) {
    uint64_t bytes=(uint64_t)n_tokens*n_head*head_dim*4;
    VkDeviceAddress w=model_address(model_map,model_size,weight_offset,(uint64_t)head_dim*4);
    if (!n_tokens || !n_head || !head_dim || !w || !tensor_bounds(o,0,bytes) || !tensor_bounds(z,0,bytes)) return 0;
    VkGdnPush pc={.x=o->address,.state=z->address,.a=w,.mode=3,.tokens=n_tokens,.hv=n_head,.dim=head_dim,.eps=eps};
    const ds4_gpu_tensor *rd[] = { o, z }, *wr[] = { o };
    if (head_dim == 128u && g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        ((o->address | z->address | w) & 15u) == 0u) {
        pc.mode = 4u;
        return vk_dispatch_rw("qwen_gdn",&pc,sizeof(pc),(n_head+3u)/4u,n_tokens,1,NULL,NULL,rd,2,wr,1);
    }
    return vk_dispatch_rw("qwen_gdn",&pc,sizeof(pc),n_head,n_tokens,1,NULL,NULL,rd,2,wr,1);
}

/* ---- Qwen PLE, router, MTP and multi-GEMV ---- */

typedef struct {
    VkDeviceAddress r,key,value,gated,normed,gk,gq,gc,history,w,snap,snap2;
    uint32_t mode,tokens,embd,hc,channels,kernel,dilation,type,snap_tok,snap2_tok;
    float eps;
} VkPlePush;

int ds4_gpu_qwen4_ple_gate_tensor(
        ds4_gpu_tensor *gated, ds4_gpu_tensor *normed, const ds4_gpu_tensor *R,
        const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
        const void *model_map, uint64_t model_size, uint64_t g_key_offset,
        uint64_t g_query_offset, uint64_t g_conv_offset, uint32_t n_tokens,
        uint32_t n_embd, uint32_t n_hc, float eps) {
    const uint32_t dim = n_embd * n_hc;
    if (!gated || !normed || !R || !key || !value || !n_tokens || !dim) return 0;
    if (gated->size < (uint64_t)n_tokens * dim * 4 ||
        normed->size < (uint64_t)n_tokens * dim * 4 ||
        R->size < (uint64_t)n_tokens * dim * 4 ||
        key->size < (uint64_t)n_tokens * dim * 4 ||
        value->size < (uint64_t)n_tokens * n_embd * 4) return 0;
    VkDeviceAddress gk_a = model_address(model_map, model_size, g_key_offset, (uint64_t)dim * 4);
    VkDeviceAddress gq_a = model_address(model_map, model_size, g_query_offset, (uint64_t)dim * 4);
    VkDeviceAddress gc_a = model_address(model_map, model_size, g_conv_offset, (uint64_t)dim * 4);
    if (!gk_a || !gq_a || !gc_a) return 0;
    VkPlePush pc={.r=R->address,.key=key->address,.value=value->address,
        .gated=gated->address,.normed=normed->address,
        .gk=gk_a,.gq=gq_a,.gc=gc_a,
        .tokens=n_tokens,.embd=n_embd,.hc=n_hc,.eps=eps};
    const ds4_gpu_tensor *rd[] = { R, key, value }, *wr[] = { gated, normed };
    return vk_dispatch_rw("qwen_ple",&pc,sizeof(pc),n_hc,n_tokens,1,NULL,NULL,rd,3,wr,2);
}

int ds4_gpu_qwen4_ple_conv_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *gated,
        const ds4_gpu_tensor *normed, ds4_gpu_tensor *history,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_channels,
        uint32_t conv_kernel, uint32_t dilation,
        ds4_gpu_tensor *snap_history, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_history, uint32_t snap2_tok) {
    if (!R || !gated || !normed || !history || !n_tokens || !n_channels ||
        conv_kernel < 2 || !dilation) return 0;
    if (R->size < (uint64_t)n_tokens * n_channels * 4 ||
        gated->size < (uint64_t)n_tokens * n_channels * 4 ||
        normed->size < (uint64_t)n_tokens * n_channels * 4) return 0;
    const uint32_t H = (conv_kernel - 1) * dilation;
    if (history->size < (uint64_t)H * n_channels * 4) return 0;
    uint64_t rowb = type_row_bytes(weight_type, conv_kernel);
    if (!rowb) return 0;
    if (weight_type!=0 && weight_type!=1 && weight_type!=30) return 0;
    VkDeviceAddress wa = model_address(model_map, model_size, weight_offset, rowb * n_channels);
    if (!wa) return 0;
    if ((snap_history && !tensor_bounds(snap_history,0,(uint64_t)H*n_channels*4)) ||
        (snap2_history && !tensor_bounds(snap2_history,0,(uint64_t)H*n_channels*4))) return 0;
    VkPlePush pc={.r=R->address,.gated=gated->address,.normed=normed->address,.history=history->address,
        .w=wa,
        .snap=snap_history?snap_history->address:0,.snap2=snap2_history?snap2_history->address:0,
        .mode=1,.tokens=n_tokens,.channels=n_channels,.kernel=conv_kernel,.dilation=dilation,
        .type=weight_type,.snap_tok=snap_tok,.snap2_tok=snap2_tok};
    const ds4_gpu_tensor *rd[] = { R, gated, normed, history };
    const ds4_gpu_tensor *wr[] = { R, history, snap_history, snap2_history };
    return vk_dispatch_rw("qwen_ple",&pc,sizeof(pc),(n_channels+127)/128,1,1,NULL,NULL,rd,4,wr,4);
}

int ds4_gpu_qwen4_router_topk_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint32_t gate_type, uint32_t in_dim, ds4_gpu_tensor *shared_gate,
        uint32_t n_tokens, uint32_t n_expert, uint32_t n_used) {
    if (!selected || !weights || !logits || !x || !n_tokens || !n_expert ||
        !n_used || n_used > n_expert || !in_dim) return 0;
    if (selected->size < (uint64_t)n_tokens * n_used * 4 ||
        weights->size < (uint64_t)n_tokens * n_used * 4 ||
        logits->size < (uint64_t)n_tokens * n_expert * 4 ||
        x->size < (uint64_t)n_tokens * in_dim * 4) return 0;
    uint64_t gate_row = type_row_bytes(gate_type, in_dim);
    if (!gate_row) return 0;
    if (shared_gate && shared_gate->size < (uint64_t)n_tokens * 4) return 0;
    if (n_expert>1024) return 0;
    VkDeviceAddress gate_addr = 0;
    if (shared_gate) {
        if (gate_type == 0u || gate_type == 1u || gate_type == 8u || gate_type == 30u) {
            gate_addr = model_address(model_map, model_size, gate_offset, gate_row);
            if (!gate_addr) return 0;
        } else if (!vk_matmul(shared_gate,model_map,model_size,gate_offset,gate_type,in_dim,1,x,n_tokens)) {
            return 0;
        }
    } else if (!model_address(model_map, model_size, gate_offset, gate_row)) {
        return 0;
    }
    VkUtilPush pc={.out_data=selected->address,.a=logits->address,.b=weights->address,
        .c=gate_addr?shared_gate->address:0,.d=gate_addr?x->address:0,.e=gate_addr,
        .mode=3,.rows=n_tokens,.dim=in_dim,.slots=n_used,.stride=gate_type,.count=n_expert};
    const ds4_gpu_tensor *rd[] = { logits, gate_addr ? x : NULL };
    const ds4_gpu_tensor *wr[] = { selected, weights, gate_addr ? shared_gate : NULL };
    if ((n_expert == 512u || n_expert == 256u) && n_used <= 32u && (logits->address & 15u) == 0u &&
        g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        (!gate_addr || gate_type == 0u || gate_type == 1u || gate_type == 30u ||
         (gate_type == 8u && (in_dim % 32u) == 0u && (x->address & 15u) == 0u))) {
        const uint32_t rspec[3] = { gate_addr ? gate_type : 99u, gate_addr ? 64u : 32u, n_expert == 256u ? 1u : 0u };
        return vk_dispatch_rw("qwen_router_topk", &pc, sizeof(pc), n_tokens, 1, 1, NULL, rspec,
                              rd, gate_addr ? 2u : 1u, wr, gate_addr ? 3u : 2u);
    }
    const uint32_t spec[3]={3u,0u,0u};
    return vk_dispatch_rw("qwen_util",&pc,sizeof(pc),n_tokens,1,1,NULL,spec,rd,gate_addr ? 2u : 1u,wr,gate_addr ? 3u : 2u);
}

int ds4_gpu_qwen4_mtp_stage_tensor(
        ds4_gpu_tensor *cat, const ds4_gpu_tensor *e, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t g_e_offset,
        uint64_t g_h_offset, uint32_t n_embd, uint32_t n_hc, float eps) {
    uint64_t eb=(uint64_t)n_embd*4;
    if (!n_embd || !n_hc || !tensor_bounds(cat,0,(n_hc+1)*2*eb) || !tensor_bounds(e,0,eb) || !tensor_bounds(R,0,n_hc*eb)) return 0;
    VkDeviceAddress ge=model_address(model_map,model_size,g_e_offset,eb),gh=model_address(model_map,model_size,g_h_offset,n_hc*eb);
    if (!ge || !gh) return 0;
    VkUtilPush pc={.out_data=cat->address,.a=e->address,.b=R->address,.c=ge,.d=gh,.mode=1,.dim=n_embd,.hc=n_hc,.eps=eps};
    const ds4_gpu_tensor *rd[] = { e, R }, *wr[] = { cat };
    return vk_dispatch_rw("qwen_util",&pc,sizeof(pc),2,1,1,NULL,NULL,rd,2,wr,1);
}

int ds4_gpu_qwen4_mtp_project_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *cat,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n_embd, uint32_t n_hc, uint32_t n_tokens) {
    if (!out || !cat || !n_embd || !n_hc || !n_tokens || (n_embd % 32u) != 0u) return 0;
    const uint64_t rows = (uint64_t)n_tokens * ((uint64_t)n_hc + 1u);
    const uint64_t in_dim = (uint64_t)n_embd * 2u;
    const uint64_t row_bytes = type_row_bytes(8u, in_dim);
    const uint64_t x_bytes = rows * in_dim * 4u;
    const uint64_t y_bytes = rows * n_embd * 4u;
    if (!row_bytes || row_bytes > UINT32_MAX ||
        !tensor_bounds(cat, 0, x_bytes) || !tensor_bounds(out, 0, y_bytes)) return 0;
    if (out->slab == cat->slab) {
        const uint64_t a0 = cat->offset, a1 = a0 + x_bytes;
        const uint64_t b0 = out->offset, b1 = b0 + y_bytes;
        if (a0 < b1 && b0 < a1) return 0;
    }
    VkDeviceAddress wa = model_address(model_map, model_size, weight_offset, row_bytes * n_embd);
    if (!wa) return 0;
    if (n_tokens <= 4u && n_hc <= 4u && (cat->address & 15u) == 0u &&
        g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
        (g_vk.subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
        struct {
            VkDeviceAddress w, x, y;
            uint32_t n_embd, n_hc, n_tokens, row_bytes;
        } pc = { wa, cat->address, out->address, n_embd, n_hc, n_tokens, (uint32_t)row_bytes };
        const uint32_t gx = (n_embd + 15u) / 16u;
        const ds4_gpu_tensor *rd[] = { cat };
        const ds4_gpu_tensor *wr[] = { out };
        const uint32_t spec_emb[3] = { 1u, n_tokens, 0u };
        const uint32_t spec_hid[3] = { 0u, n_hc, 0u };
        return vk_dispatch_rw("qwen_mtp_proj", &pc, sizeof(pc), gx, 1, 1, NULL, spec_emb, rd, 1, wr, 1) &&
               vk_dispatch_rw("qwen_mtp_proj", &pc, sizeof(pc), gx, n_tokens, 1, NULL, spec_hid, rd, 1, wr, 1);
    }
    return ds4_gpu_qwen4_matmul_q8_0_tensor(out, model_map, model_size, weight_offset,
                                            in_dim, n_embd, cat, rows);
}

int ds4_gpu_qwen4_mtp_combine_tensor(ds4_gpu_tensor *R_out,
                                     const ds4_gpu_tensor *proj,
                                     uint32_t n_embd, uint32_t n_hc) {
    uint64_t n=(uint64_t)n_embd*n_hc;
    if (!n || !tensor_bounds(R_out,0,n*4) || !tensor_bounds(proj,0,(n+n_embd)*4)) return 0;
    VkUtilPush pc={.out_data=R_out->address,.a=proj->address,.mode=2,.dim=n_embd,.hc=n_hc};
    const ds4_gpu_tensor *rd[] = { proj }, *wr[] = { R_out };
    return vk_dispatch_rw("qwen_util",&pc,sizeof(pc),(n+127)/128,1,1,NULL,NULL,rd,1,wr,1);
}

int ds4_gpu_qwen4_multi_gemv_tensor(
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t in_dim,
        uint32_t n_out, ds4_gpu_tensor *const *outs,
        const void *model_map, uint64_t model_size, const uint64_t *offsets,
        const uint32_t *types, const uint32_t *out_rows) {
    if (!x || !outs || !offsets || !types || !out_rows || !n_out) return 0;
    if (n_out > 1u && n_out <= 4u && n_tokens <= 8u &&
        vk_multi_mv_dispatch(x, n_tokens, in_dim, n_out, outs,
                             model_map, model_size, offsets, types, out_rows))
        return 1;
    for (uint32_t i = 0; i < n_out; i++) {
        if (!vk_matmul(outs[i], model_map, model_size, offsets[i], types[i],
                         in_dim, out_rows[i], x, n_tokens)) return 0;
    }
    return 1;
}

/* ---- Qwen indexer score/select ---- */

typedef struct {
    VkDeviceAddress out_data,a,b,aux;
    uint32_t mode,tokens,blocks,heads,dim,pos0,ratio,topk,stride;
} VkIndexerPush;

int ds4_gpu_qwen4_idx_score_tensor(
        ds4_gpu_tensor *score, ds4_gpu_tensor *tile_max,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *block_key,
        uint32_t n_tokens, uint32_t n_blocks, uint32_t n_idx_head,
        uint32_t idx_dim, uint32_t pos0, uint32_t ratio) {
    if (!score || !iq || !block_key || !n_tokens || !n_blocks ||
        !n_idx_head || !idx_dim || !ratio) return 0;
    if (score->size < (uint64_t)n_tokens * n_blocks * 4 ||
        iq->size < (uint64_t)n_tokens * n_idx_head * idx_dim * 4 ||
        block_key->size < (uint64_t)n_blocks * idx_dim * 2) return 0;
    if (tile_max) {
        uint32_t n_tiles = (n_blocks + 7u) / 8u;
        if (tile_max->size < (uint64_t)n_tokens * n_tiles * 4) return 0;
    }
    VkIndexerPush pc={.out_data=score->address,.a=iq->address,.b=block_key->address,
        .tokens=n_tokens,.blocks=n_blocks,.heads=n_idx_head,.dim=idx_dim,.pos0=pos0,.ratio=ratio};
    uint32_t bg = (n_blocks + 3u) / 4u;
    const ds4_gpu_tensor *rd0[] = { iq, block_key }, *wr0[] = { score };
    if (!vk_dispatch_rw("qwen_indexer",&pc,sizeof(pc),bg<65535u?bg:65535u,n_tokens,(bg+65534u)/65535u,NULL,NULL,rd0,2,wr0,1)) return 0;
    /* Vulkan idx_select scans scores directly and ignores tile_max; skip the
     * dead reduction dispatch during graph execution. */
    if (!tile_max || g_commands_active) return 1;
    pc.mode=1;pc.out_data=tile_max->address;pc.a=score->address;
    const ds4_gpu_tensor *rd1[] = { score }, *wr1[] = { tile_max };
    return vk_dispatch_rw("qwen_indexer",&pc,sizeof(pc),((n_blocks+7)/8+127)/128,n_tokens,1,NULL,NULL,rd1,1,wr1,1);
}

int ds4_gpu_qwen4_idx_select_tensor(ds4_gpu_tensor *sel,const ds4_gpu_tensor *score,
    const ds4_gpu_tensor *tile_max,uint32_t n_blocks,uint32_t n_tokens,uint32_t top_k) {
    (void)tile_max;
    uint64_t bytes=(uint64_t)n_blocks*n_tokens*4;
    if (!n_blocks || !n_tokens || !top_k || top_k>n_blocks || !tensor_bounds(score,0,bytes) ||
        !tensor_bounds(sel,0,(uint64_t)n_tokens*top_k*4)) return 0;
    VkIndexerPush pc={.out_data=sel->address,.a=score->address,.mode=2,
        .tokens=n_tokens,.blocks=n_blocks,.topk=top_k};
    const ds4_gpu_tensor *rd[] = { score }, *wr[] = { sel };
    return vk_dispatch_rw("qwen_indexer",&pc,sizeof(pc),n_tokens,1,1,NULL,NULL,rd,1,wr,1);
}

int ds4_gpu_indexer_topk_tensor(ds4_gpu_tensor *selected,const ds4_gpu_tensor *scores,
    uint32_t n_comp,uint32_t n_tokens,uint32_t top_k) {
    return ds4_gpu_qwen4_idx_select_tensor(selected,scores,NULL,n_comp,n_tokens,top_k);
}

/* ---- Qwen attention decode ---- */

int ds4_gpu_qwen4_attn_decode_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache, const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *sel_tokens, const ds4_gpu_tensor *n_sel,
        ds4_gpu_tensor *part, uint32_t n_tokens, uint32_t n_head,
        uint32_t n_head_kv, uint32_t head_dim, uint32_t pos0, bool use_sel,
        uint32_t sel_stride, float scale) {
    if (!out || !q || !gate || !k_cache || !v_cache || !n_tokens || !n_head ||
        !n_head_kv || !head_dim || n_head % n_head_kv != 0 || head_dim > 512)
        return 0;
    const uint64_t qn = (uint64_t)n_tokens * n_head * head_dim;
    if (out->size < qn * 4 || q->size < qn * 4 || gate->size < qn * 4) return 0;
    const uint64_t kvn = (uint64_t)(pos0 + n_tokens) * n_head_kv * head_dim;
    if (k_cache->size < kvn * 2 || v_cache->size < kvn * 2) return 0;
    if (use_sel) {
        if (!sel_tokens || !n_sel || sel_tokens->size < (uint64_t)n_tokens * sel_stride * 4 ||
            n_sel->size < (uint64_t)n_tokens * 4) return 0;
    }
    const uint32_t group = n_head / n_head_kv;
    const bool use_mm_g8 = group <= 8u;
    const bool use_mm = n_tokens > 8u && head_dim == 256u && group <= 16u &&
        g_vk.coop_mat_f16 && g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        vk_smem_ok(use_mm_g8 ? 13824u : 22432u) &&
        !getenv("DS4_QWEN4_NO_ATTN_MM");
    /* Split-key partials take n_head * 64 * (head_dim + 2) floats per row
     * (1.5 MiB for Qwen3.8), so a full prefill chunk would need GiBs of
     * scratch allocated mid-session. Rows are independent (row t reads q, gate,
     * selections at t and attends up to pos0 + t), so run bounded row batches
     * against one small buffer. The matrix path needs no partials at all. */
    if (!part && !use_mm && n_tokens > DS4_VK_ATTN_PART_ROWS) {
        const uint64_t row_bytes = (uint64_t)n_head * head_dim * 4u;
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += DS4_VK_ATTN_PART_ROWS) {
            const uint32_t nt = n_tokens - t0 < DS4_VK_ATTN_PART_ROWS ?
                n_tokens - t0 : DS4_VK_ATTN_PART_ROWS;
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out, t0 * row_bytes, nt * row_bytes);
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(q, t0 * row_bytes, nt * row_bytes);
            ds4_gpu_tensor *gv = ds4_gpu_tensor_view(gate, t0 * row_bytes, nt * row_bytes);
            ds4_gpu_tensor *sv = use_sel ? ds4_gpu_tensor_view(sel_tokens, (uint64_t)t0 * sel_stride * 4u,
                                                               (uint64_t)nt * sel_stride * 4u) : NULL;
            ds4_gpu_tensor *cv = use_sel ? ds4_gpu_tensor_view(n_sel, (uint64_t)t0 * 4u,
                                                               (uint64_t)nt * 4u) : NULL;
            const int ok = ov && qv && gv && (!use_sel || (sv && cv)) &&
                ds4_gpu_qwen4_attn_decode_tensor(ov, qv, gv, k_cache, v_cache,
                                                 use_sel ? sv : sel_tokens, use_sel ? cv : n_sel,
                                                 NULL, nt, n_head, n_head_kv, head_dim, pos0 + t0,
                                                 use_sel, sel_stride, scale);
            ds4_gpu_tensor_free(cv);
            ds4_gpu_tensor_free(sv);
            ds4_gpu_tensor_free(gv);
            ds4_gpu_tensor_free(qv);
            ds4_gpu_tensor_free(ov);
            if (!ok) return 0;
        }
        return 1;
    }
    if (!use_mm) {
        uint64_t bytes=ds4_gpu_qwen4_attn_part_floats(n_tokens,n_head,head_dim)*4;
        if (!part) {
            if (!g_attn_partial || g_attn_partial->size<bytes) {
                ds4_gpu_tensor_free(g_attn_partial);g_attn_partial=ds4_gpu_tensor_alloc(bytes);
                if (!g_attn_partial) return 0;
            }
            part=g_attn_partial;
        }
        if (!tensor_bounds(part,0,bytes)) return 0;
    }
    uint32_t splits=(pos0+n_tokens+63)/64;
    if (splits>64) splits=64;
    struct {
        VkDeviceAddress out_data,q,gate,k,v,selected,counts,partial;
        uint32_t mode,heads,kv_heads,dim,pos0,sparse,stride,splits;
        float scale;
    } pc={.out_data=out->address,.q=q->address,.gate=gate->address,.k=k_cache->address,.v=v_cache->address,
        .selected=sel_tokens?sel_tokens->address:0,.counts=n_sel?n_sel->address:0,.partial=part?part->address:0,
        .heads=n_head,.kv_heads=n_head_kv,.dim=head_dim,.pos0=pos0,.sparse=use_sel,.stride=sel_stride,.splits=splits,.scale=scale};
    if (use_mm) {
        const ds4_gpu_tensor *rd[] = { q, gate, k_cache, v_cache, use_sel ? sel_tokens : NULL, use_sel ? n_sel : NULL };
        const ds4_gpu_tensor *wr[] = { out };
        return vk_dispatch_rw(use_mm_g8 ? "qwen_attn_mm_g8" : "qwen_attn_mm",
                              &pc,sizeof(pc),n_head_kv,n_tokens,1,NULL,NULL,rd,use_sel ? 6u : 4u,wr,1);
    }
    if (head_dim == 256u && (n_head / n_head_kv) <= 16u &&
        g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        ((out->address | q->address | gate->address) & 15u) == 0u &&
        ((k_cache->address | v_cache->address) & 7u) == 0u) {
        uint32_t max_k = pos0 + n_tokens;
        if (use_sel && sel_stride < max_k) max_k = sel_stride;
        const char *split_env = getenv("DS4_QWEN4_ATTN_SPLIT_KEYS");
        const uint32_t split_keys = split_env && atoi(split_env) > 0 ? (uint32_t)atoi(split_env) : 64u;
        uint32_t fast_splits = (max_k + split_keys - 1u) / split_keys;
        if (fast_splits < 1u) fast_splits = 1u;
        if (fast_splits > 64u) fast_splits = 64u;
        pc.splits = fast_splits;
        pc.mode = 2u;
        /* Specialize mode 2 to nsg subgroups holding hps query heads each:
         * fewer heads per subgroup means fewer registers and more resident
         * threads. The per-head arithmetic does not depend on the grouping. */
        const uint32_t group = n_head / n_head_kv;
        const char *nsg_env = getenv("DS4_QWEN4_ATTN_NSG");
        uint32_t default_nsg = (group == 8u) ? 4u : 6u;
        uint32_t nsg = nsg_env && atoi(nsg_env) > 0 ? (uint32_t)atoi(nsg_env) : default_nsg;
        if (nsg > 32u) nsg = 32u;
        uint32_t hps = (group + nsg - 1u) / nsg;
        if (hps > 4u) { hps = 4u; nsg = (group + 3u) / 4u; }
        const uint32_t spec_decode[3] = { 2u, 32u * nsg, hps };
        const uint32_t spec_merge[3] = { 3u, 128u, 4u };
        if (fast_splits == 1u) {
            const ds4_gpu_tensor *rd[] = { q, gate, k_cache, v_cache, use_sel ? sel_tokens : NULL, use_sel ? n_sel : NULL };
            const ds4_gpu_tensor *wr[] = { out };
            return vk_dispatch_rw("qwen_attention",&pc,sizeof(pc),fast_splits,n_head_kv,n_tokens,NULL,spec_decode,rd,use_sel ? 6u : 4u,wr,1);
        }
        const ds4_gpu_tensor *rd0[] = { q, k_cache, v_cache, use_sel ? sel_tokens : NULL, use_sel ? n_sel : NULL };
        const ds4_gpu_tensor *wr0[] = { part };
        if (!vk_dispatch_rw("qwen_attention",&pc,sizeof(pc),fast_splits,n_head_kv,n_tokens,NULL,spec_decode,rd0,use_sel ? 5u : 3u,wr0,1)) return 0;
        pc.mode = 3u;
        const ds4_gpu_tensor *rd1[] = { part, gate }, *wr1[] = { out };
        return vk_dispatch_rw("qwen_attention",&pc,sizeof(pc),n_head,n_tokens,1,NULL,spec_merge,rd1,2,wr1,1);
    }
    const ds4_gpu_tensor *rd0[] = { q, k_cache, v_cache, use_sel ? sel_tokens : NULL, use_sel ? n_sel : NULL };
    const ds4_gpu_tensor *wr0[] = { part };
    if (!vk_dispatch_rw("qwen_attention",&pc,sizeof(pc),n_head,n_tokens,splits,NULL,NULL,rd0,use_sel ? 5u : 3u,wr0,1)) return 0;
    pc.mode=1;
    const ds4_gpu_tensor *rd1[] = { part, gate }, *wr1[] = { out };
    return vk_dispatch_rw("qwen_attention",&pc,sizeof(pc),n_head,n_tokens,1,NULL,NULL,rd1,2,wr1,1);
}

uint64_t ds4_gpu_qwen4_attn_part_floats(uint32_t n_tokens, uint32_t n_head,
                                        uint32_t head_dim) {
    if (!n_tokens || !n_head || !head_dim) return 0;
    return (uint64_t)n_tokens * n_head * 64u * (head_dim + 2u);
}

/* ---- Qwen attention prep and indexer block expansion ---- */

void ds4_gpu_qwen4_set_rope(const float *freq, uint32_t n_pairs, float mscale) {
    float *p = n_pairs ? malloc((size_t)n_pairs * sizeof(float)) : NULL;
    if (n_pairs && !p) { fprintf(stderr, "ds4 vulkan: RoPE allocation failed\n"); exit(1); }
    if (n_pairs) memcpy(p, freq, (size_t)n_pairs * sizeof(float));
    ds4_gpu_tensor_free(g_rope_gpu); g_rope_gpu = NULL;
    free(g_rope_freq); g_rope_freq = p; g_rope_pairs = n_pairs; g_rope_mscale = mscale;
}

void ds4_gpu_qwen4_set_verify_rows_exact(bool on) { (void)on; }

typedef struct {
    VkDeviceAddress qo,gate,kc,vc,iqo,ikc,qg,kp,vp,iq,ik,pos3,gq,gk,giq,freq;
    uint32_t mode,heads,kv_heads,dim,rot,idx_heads,idx_dim,pos0,block0,ratio;
    float base,eps,mscale;
} VkAttnPrepPush;

static int vk_attn_rope(VkAttnPrepPush *pc) {
    pc->mscale=1.0f;
    if (g_rope_pairs!=pc->rot/2 || !g_rope_pairs) return 1;
    if (!g_rope_gpu) {
        g_rope_gpu=ds4_gpu_tensor_alloc((uint64_t)g_rope_pairs*4);
        if (!g_rope_gpu || !ds4_gpu_tensor_write(g_rope_gpu,0,g_rope_freq,(uint64_t)g_rope_pairs*4)) return 0;
    }
    pc->freq=g_rope_gpu->address; pc->mscale=g_rope_mscale;
    return 1;
}

int ds4_gpu_qwen4_attn_prep_tensor(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *gate_out,
        ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache,
        ds4_gpu_tensor *iq_out, ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kproj,
        const ds4_gpu_tensor *vproj, const ds4_gpu_tensor *iq,
        const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *model_map, uint64_t model_size, uint64_t g_q_offset,
        uint64_t g_k_offset, uint64_t g_iq_offset, uint32_t n_tokens,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t n_idx_head, uint32_t idx_dim, uint32_t pos0, uint32_t cache_cap,
        float rope_base, float eps) {
    if (!q_out || !gate_out || !k_cache || !v_cache || !ik_cache ||
        !qg || !kproj || !vproj || !ik || !n_tokens || !n_head ||
        !n_head_kv || !head_dim || !idx_dim) return 0;
    if (n_idx_head && (!iq_out || !iq)) return 0;
    if (q_out->size < (uint64_t)n_tokens * n_head * head_dim * 4 ||
        gate_out->size < (uint64_t)n_tokens * n_head * head_dim * 4 ||
        qg->size < (uint64_t)n_tokens * n_head * 2 * head_dim * 4 ||
        kproj->size < (uint64_t)n_tokens * n_head_kv * head_dim * 4 ||
        vproj->size < (uint64_t)n_tokens * n_head_kv * head_dim * 4 ||
        (n_idx_head && iq->size < (uint64_t)n_tokens * n_idx_head * idx_dim * 4) ||
        (n_idx_head && iq_out->size < (uint64_t)n_tokens * n_idx_head * idx_dim * 4) ||
        ik->size < (uint64_t)n_tokens * idx_dim * 4 ||
        ik_cache->size < (uint64_t)cache_cap * idx_dim * 4 ||
        k_cache->size < (uint64_t)cache_cap * n_head_kv * head_dim * 2 ||
        v_cache->size < (uint64_t)cache_cap * n_head_kv * head_dim * 2)
        return 0;
    VkDeviceAddress gq_a = model_address(model_map, model_size, g_q_offset, (uint64_t)head_dim * 4);
    VkDeviceAddress gk_a = model_address(model_map, model_size, g_k_offset, (uint64_t)head_dim * 4);
    VkDeviceAddress giq_a = n_idx_head ? model_address(model_map, model_size, g_iq_offset, (uint64_t)idx_dim * 4) : 0;
    if (!gq_a || !gk_a || (n_idx_head && !giq_a)) return 0;
    if (head_dim>512 || idx_dim>512 || n_rot>head_dim || n_rot>idx_dim || (n_rot&1) ||
        pos0>cache_cap || n_tokens>cache_cap-pos0 ||
        (pos3 && !tensor_bounds(pos3,0,(uint64_t)(pos0+n_tokens)*16))) return 0;
    VkAttnPrepPush pc={.qo=q_out->address,.gate=gate_out->address,.kc=k_cache->address,.vc=v_cache->address,
        .iqo=n_idx_head?iq_out->address:0,.ikc=ik_cache->address,.qg=qg->address,.kp=kproj->address,.vp=vproj->address,
        .iq=n_idx_head?iq->address:0,.ik=ik->address,.pos3=pos3?pos3->address:0,
        .gq=gq_a,.gk=gk_a,.giq=giq_a,
        .heads=n_head,.kv_heads=n_head_kv,.dim=head_dim,.rot=n_rot,.idx_heads=n_idx_head,
        .idx_dim=idx_dim,.pos0=pos0,.base=rope_base,.eps=eps};
    const ds4_gpu_tensor *rd[] = { qg, kproj, vproj, n_idx_head ? iq : NULL, ik, pos3 };
    const ds4_gpu_tensor *wr[] = { q_out, gate_out, k_cache, v_cache, n_idx_head ? iq_out : NULL, ik_cache };
    return vk_attn_rope(&pc) && vk_dispatch_rw("qwen_attn_prep",&pc,sizeof(pc),n_head+n_head_kv+n_idx_head+1,n_tokens,1,NULL,NULL,rd,pos3 ? 6u : 5u,wr,6);
}

int ds4_gpu_qwen4_attn_cache_prep_tensor(
        ds4_gpu_tensor *k_cache, ds4_gpu_tensor *v_cache, ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *kproj, const ds4_gpu_tensor *vproj, const ds4_gpu_tensor *ik,
        const ds4_gpu_tensor *pos3, const void *model_map, uint64_t model_size, uint64_t g_k_offset,
        uint32_t n_tokens, uint32_t n_head_kv, uint32_t head_dim, uint32_t n_rot,
        uint32_t idx_dim, uint32_t pos0, uint32_t cache_cap, float rope_base, float eps) {
    if (!k_cache || !v_cache || !ik_cache || !kproj || !vproj || !ik ||
        !n_tokens || !n_head_kv || !head_dim || !idx_dim) return 0;
    const uint64_t kv_bytes = (uint64_t)cache_cap * n_head_kv * head_dim * 2u;
    const uint64_t ikc_bytes = (uint64_t)cache_cap * idx_dim * 4u;
    if (kproj->size < (uint64_t)n_tokens * n_head_kv * head_dim * 4 ||
        vproj->size < (uint64_t)n_tokens * n_head_kv * head_dim * 4 ||
        ik->size < (uint64_t)n_tokens * idx_dim * 4 ||
        ik_cache->size < ikc_bytes ||
        k_cache->size < kv_bytes ||
        v_cache->size < kv_bytes)
        return 0;
    const ds4_gpu_tensor *outs[3] = { k_cache, v_cache, ik_cache };
    const uint64_t out_bytes[3] = { kv_bytes, kv_bytes, ikc_bytes };
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (outs[i]->slab == outs[j]->slab &&
                outs[i]->offset < outs[j]->offset + out_bytes[j] &&
                outs[j]->offset < outs[i]->offset + out_bytes[i])
                return 0;
        }
    }
    VkDeviceAddress gk_a = model_address(model_map, model_size, g_k_offset, (uint64_t)head_dim * 4);
    if (!gk_a) return 0;
    if (head_dim>512 || idx_dim>512 || n_rot>head_dim || n_rot>idx_dim || (n_rot&1) ||
        pos0>cache_cap || n_tokens>cache_cap-pos0 ||
        (pos3 && !tensor_bounds(pos3,0,(uint64_t)(pos0+n_tokens)*16))) return 0;
    VkAttnPrepPush pc={.kc=k_cache->address,.vc=v_cache->address,.ikc=ik_cache->address,
        .kp=kproj->address,.vp=vproj->address,.ik=ik->address,.pos3=pos3?pos3->address:0,
        .gk=gk_a,.heads=0,.kv_heads=n_head_kv,.dim=head_dim,.rot=n_rot,.idx_heads=0,
        .idx_dim=idx_dim,.pos0=pos0,.base=rope_base,.eps=eps};
    const ds4_gpu_tensor *rd[] = { kproj, vproj, ik, pos3 };
    const ds4_gpu_tensor *wr[] = { k_cache, v_cache, ik_cache };
    return vk_attn_rope(&pc) && vk_dispatch_rw("qwen_attn_prep",&pc,sizeof(pc),n_head_kv+1,n_tokens,1,NULL,NULL,rd,pos3 ? 4u : 3u,wr,3);
}

int ds4_gpu_qwen4_idx_block_key_tensor(
        ds4_gpu_tensor *block_key, const ds4_gpu_tensor *ik_cache,
        const ds4_gpu_tensor *pos3, const void *model_map, uint64_t model_size,
        uint64_t g_ik_offset, uint32_t block0, uint32_t n_blocks,
        uint32_t ratio, uint32_t idx_dim, uint32_t n_rot, float rope_base,
        float eps) {
    uint64_t rows=(uint64_t)block0+n_blocks;
    if (!n_blocks || !ratio || !idx_dim || idx_dim>512 || n_rot>idx_dim || (n_rot&1) ||
        !tensor_bounds(block_key,0,rows*idx_dim*2) || !tensor_bounds(ik_cache,0,rows*ratio*idx_dim*4) ||
        (pos3 && !tensor_bounds(pos3,0,rows*ratio*16))) return 0;
    VkDeviceAddress gamma=model_address(model_map,model_size,g_ik_offset,(uint64_t)idx_dim*4);
    if (!gamma) return 0;
    VkAttnPrepPush pc={.iqo=block_key->address,.ikc=ik_cache->address,.pos3=pos3?pos3->address:0,
        .giq=gamma,.mode=1,.idx_dim=idx_dim,.rot=n_rot,.block0=block0,.ratio=ratio,.base=rope_base,.eps=eps};
    const ds4_gpu_tensor *rd[] = { ik_cache, pos3 }, *wr[] = { block_key };
    return vk_attn_rope(&pc) && vk_dispatch_rw("qwen_attn_prep",&pc,sizeof(pc),n_blocks,1,1,NULL,NULL,rd,pos3 ? 2u : 1u,wr,1);
}

int ds4_gpu_qwen4_idx_expand_tensor(
        ds4_gpu_tensor *sel_tokens, ds4_gpu_tensor *n_sel,
        const ds4_gpu_tensor *sel_blocks, uint32_t n_tokens,
        uint32_t n_sel_blocks, uint32_t ratio, uint32_t pos0,
        uint32_t sel_stride) {
    if (!sel_tokens || !n_sel || !sel_blocks || !n_tokens || !ratio) return 0;
    if (sel_tokens->size < (uint64_t)n_tokens * sel_stride * 4 ||
        n_sel->size < (uint64_t)n_tokens * 4 ||
        sel_blocks->size < (uint64_t)n_tokens * n_sel_blocks * 4) return 0;
    if ((uint64_t)n_sel_blocks*ratio+ratio-1>sel_stride) return 0;
    VkIndexerPush pc={.out_data=sel_tokens->address,.a=sel_blocks->address,.aux=n_sel->address,
        .mode=3,.tokens=n_tokens,.pos0=pos0,.ratio=ratio,.topk=n_sel_blocks,.stride=sel_stride};
    const ds4_gpu_tensor *rd[] = { sel_blocks }, *wr[] = { sel_tokens, n_sel };
    return vk_dispatch_rw("qwen_indexer",&pc,sizeof(pc),n_tokens,1,1,NULL,NULL,rd,1,wr,2);
}

/* ---- Qwen MoE ---- */

enum {
    VK_REPACK_NONE     = 0u,
    VK_REPACK_Q2K_C224 = 1u,
    VK_REPACK_IQ2_BN   = 2u,
};

/* Repacking is in-place. Require enough shared memory for the largest
 * consumer (qwen_moe_mm_mid_bn), including its expanded sign masks. */
enum { VK_IQ2_BN_MM_SMEM = 17920u };

typedef struct {
    const void *model_map;
    uint64_t key_offset;
    uint64_t aux_offset;
    uint32_t kind;
    uint32_t row_bytes;
    uint32_t n_expert, rows, cols;
} VkMoeRepack;

static VkMoeRepack g_moe_repacks[256];
static uint32_t g_moe_repack_count;

static uint32_t vk_c224_row_bytes(uint32_t in_dim) {
    uint32_t ng = in_dim >> 4u;
    uint32_t nb = (in_dim + 255u) >> 8u;
    uint32_t dm_off = (ng * 5u + 3u) & ~3u;
    uint32_t tight = (dm_off + nb * 4u + 7u) & ~7u;
    uint32_t pad16 = (dm_off + nb * 4u + 15u) & ~15u;
    uint32_t raw_rb = nb * 84u;
    return pad16 <= raw_rb ? pad16 : tight;
}

static const VkMoeRepack *vk_find_repack(const void *map, uint64_t key_offset,
                                         uint64_t aux_offset, uint32_t kind,
                                         uint32_t n_expert, uint32_t rows, uint32_t cols) {
    for (uint32_t i = 0; i < g_moe_repack_count; i++) {
        const VkMoeRepack *r = &g_moe_repacks[i];
        if (r->kind == kind && r->model_map == map && r->key_offset == key_offset &&
            r->aux_offset == aux_offset && r->n_expert == n_expert &&
            r->rows == rows && r->cols == cols)
            return r;
    }
    return NULL;
}

static void vk_repack_evict_map(const void *map) {
    uint32_t dst = 0;
    for (uint32_t i = 0; i < g_moe_repack_count; i++) {
        if (g_moe_repacks[i].model_map != map)
            g_moe_repacks[dst++] = g_moe_repacks[i];
    }
    g_moe_repack_count = dst;
}

static void vk_repack_clear_all(void) {
    g_moe_repack_count = 0;
}

static void vk_repack_q2k_c224_row(const uint8_t *src, uint8_t *dst, uint32_t in_dim, uint32_t c224_rb) {
    uint32_t ng = in_dim >> 4u;
    uint32_t nb = (in_dim + 255u) >> 8u;
    uint32_t sc_off = ng * 4u;
    uint32_t dm_off = (ng * 5u + 3u) & ~3u;
    uint32_t *qs_out = (uint32_t *)dst;
    uint8_t *sc_out = dst + sc_off;
    uint8_t *dm_out = dst + dm_off;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 84u;
        memcpy(dm_out + b * 4u, blk + 80u, 4u);
        uint32_t g_base = b * 16u;
        uint32_t g_cnt = ng - g_base;
        if (g_cnt > 16u) g_cnt = 16u;
        memcpy(sc_out + g_base, blk, g_cnt);
        for (uint32_t h = 0; h < 2u && h * 8u < g_cnt; h++) {
            for (uint32_t odd = 0; odd < 2u; odd++) {
                const uint8_t *q = blk + 16u + h * 32u + odd * 16u;
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                for (uint32_t i = 0; i < 16u; i++) {
                    uint32_t v = q[i];
                    uint32_t s = i * 2u;
                    p0 |= (v & 3u) << s;
                    p1 |= ((v >> 2u) & 3u) << s;
                    p2 |= ((v >> 4u) & 3u) << s;
                    p3 |= (v >> 6u) << s;
                }
                uint32_t g0 = g_base + h * 8u + odd;
                if (g0 + 0u < ng) qs_out[g0 + 0u] = p0;
                if (g0 + 2u < ng) qs_out[g0 + 2u] = p1;
                if (g0 + 4u < ng) qs_out[g0 + 4u] = p2;
                if (g0 + 6u < ng) qs_out[g0 + 6u] = p3;
            }
        }
    }
    if (dm_off + nb * 4u < c224_rb)
        memset(dst + dm_off + nb * 4u, 0, c224_rb - (dm_off + nb * 4u));
}

static void vk_repack_iq2_bn_row(const uint8_t *g_raw, const uint8_t *u_raw,
                                 uint32_t *qa_out, uint8_t *db_out, uint32_t nb) {
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *gb = g_raw + (size_t)b * 66u;
        const uint8_t *ub = u_raw + (size_t)b * 66u;
        memcpy(db_out + (size_t)b * 4u + 0u, gb, 2u);
        memcpy(db_out + (size_t)b * 4u + 2u, ub, 2u);
        for (uint32_t ib = 0; ib < 8u; ib++) {
            uint32_t ag, as, ug, us;
            memcpy(&ag, gb + 2u + ib * 8u, 4u);
            memcpy(&as, gb + 6u + ib * 8u, 4u);
            memcpy(&ug, ub + 2u + ib * 8u, 4u);
            memcpy(&us, ub + 6u + ib * 8u, 4u);
            size_t kb = (size_t)b * 8u + ib;
            qa_out[kb * 4u + 0u] = ag;
            qa_out[kb * 4u + 1u] = as;
            qa_out[kb * 4u + 2u] = ug;
            qa_out[kb * 4u + 3u] = us;
        }
    }
}

typedef struct {
    const void *model_map;
    uint64_t model_size;
    const ds4_vulkan_moe_repack_layer *layers;
    uint32_t n_layers;
    uint32_t next_q2k;
    uint32_t next_iq2;
    pthread_mutex_t lock;
    uint8_t *q2k_ok;
    uint8_t *iq2_ok;
} VkMoeRepackJob;

static void *vk_moe_repack_q2k_worker(void *arg) {
    VkMoeRepackJob *job = (VkMoeRepackJob *)arg;
    for (;;) {
        pthread_mutex_lock(&job->lock);
        uint32_t il = job->next_q2k++;
        pthread_mutex_unlock(&job->lock);
        if (il >= job->n_layers) break;

        const ds4_vulkan_moe_repack_layer *l = &job->layers[il];
        if (l->down_type == 10u && l->ff_dim && (l->ff_dim & 31u) == 0u &&
            l->ff_dim <= 1024u && l->n_expert && l->out_dim) {
            uint32_t df = ((l->ff_dim + 255u) / 256u) * 256u;
            uint64_t raw_rb = type_row_bytes(10u, df);
            uint32_t c224_rb = vk_c224_row_bytes(l->ff_dim);
            uint64_t total_rows = (uint64_t)l->n_expert * l->out_dim;
            uint64_t raw_bytes = raw_rb * total_rows;
            VkModelMap *mm = NULL;
            uint64_t packed = 0;
            if (raw_rb && raw_rb <= 512u && c224_rb <= raw_rb &&
                model_location(job->model_map, job->model_size, l->down_offset, raw_bytes, &mm, &packed) &&
                ((mm->address + packed) & 15u) == 0u && mm->slab && mm->slab->map) {
                uint8_t *base = mm->slab->map + packed;
                uint8_t row_tmp[512];
                for (uint64_t r = 0; r < total_rows; r++) {
                    memcpy(row_tmp, base + r * raw_rb, (size_t)raw_rb);
                    vk_repack_q2k_c224_row(row_tmp, base + r * c224_rb, l->ff_dim, c224_rb);
                }
                job->q2k_ok[il] = 1u;
            }
        }
    }
    return NULL;
}

static void *vk_moe_repack_iq2_worker(void *arg) {
    VkMoeRepackJob *job = (VkMoeRepackJob *)arg;
    uint8_t *iq2_tmp = NULL;
    size_t iq2_tmp_cap = 0;
    for (;;) {
        pthread_mutex_lock(&job->lock);
        uint32_t il = job->next_iq2++;
        pthread_mutex_unlock(&job->lock);
        if (il >= job->n_layers) break;

        const ds4_vulkan_moe_repack_layer *l = &job->layers[il];
        if (l->gate_type == 16u && l->in_dim && (l->in_dim % 256u) == 0u &&
            l->in_dim <= 2560u && l->n_expert >= 2u && (l->n_expert & 1u) == 0u &&
            l->ff_dim && l->gate_offset != l->up_offset) {
            uint32_t nb = l->in_dim >> 8u;
            uint32_t nk = l->in_dim >> 5u;
            uint64_t raw_rb = (uint64_t)nb * 66u;
            uint64_t total_rows = (uint64_t)l->n_expert * l->ff_dim;
            uint64_t raw_bytes = total_rows * raw_rb;
            uint64_t half_rows = total_rows >> 1u;
            uint64_t qa_bytes = half_rows * (uint64_t)nk * 16u;
            uint64_t db_bytes = half_rows * (uint64_t)nb * 4u;
            uint64_t half_bytes = qa_bytes + db_bytes; /* == raw_bytes */
            VkModelMap *gm = NULL, *um = NULL;
            uint64_t gpack = 0, upack = 0;
            if (half_bytes == raw_bytes && raw_rb <= 1024u &&
                model_location(job->model_map, job->model_size, l->gate_offset, raw_bytes, &gm, &gpack) &&
                model_location(job->model_map, job->model_size, l->up_offset, raw_bytes, &um, &upack) &&
                ((gm->address + gpack) & 15u) == 0u && ((um->address + upack) & 15u) == 0u &&
                gm->slab && gm->slab->map && um->slab && um->slab->map) {
                uint8_t *g_base = gm->slab->map + gpack;
                uint8_t *u_base = um->slab->map + upack;
                bool overlap = (g_base + raw_bytes > u_base) && (u_base + raw_bytes > g_base);
                if (!overlap) {
                    if (iq2_tmp_cap < (size_t)half_bytes) {
                        uint8_t *nt = realloc(iq2_tmp, (size_t)half_bytes);
                        if (nt) { iq2_tmp = nt; iq2_tmp_cap = (size_t)half_bytes; }
                    }
                    if (iq2_tmp_cap >= (size_t)half_bytes) {
                        uint32_t *tmp_qa = (uint32_t *)iq2_tmp;
                        uint8_t  *tmp_db = iq2_tmp + qa_bytes;
                        for (uint64_t r = 0; r < half_rows; r++) {
                            uint64_t sr = half_rows + r;
                            vk_repack_iq2_bn_row(g_base + sr * raw_rb, u_base + sr * raw_rb,
                                                 tmp_qa + r * (uint64_t)nk * 4u,
                                                 tmp_db + r * (uint64_t)nb * 4u, nb);
                        }
                        uint8_t save_g[2048];
                        uint64_t n_save = half_rows < 2u ? half_rows : 2u;
                        memcpy(save_g, g_base, (size_t)(n_save * raw_rb));
                        uint32_t *g_qa = (uint32_t *)g_base;
                        uint8_t  *g_db = g_base + qa_bytes;
                        for (uint64_t r = half_rows; r-- > n_save;) {
                            vk_repack_iq2_bn_row(g_base + r * raw_rb, u_base + r * raw_rb,
                                                 g_qa + r * (uint64_t)nk * 4u,
                                                 g_db + r * (uint64_t)nb * 4u, nb);
                        }
                        for (uint64_t r = n_save; r-- > 0;) {
                            vk_repack_iq2_bn_row(save_g + r * raw_rb, u_base + r * raw_rb,
                                                 g_qa + r * (uint64_t)nk * 4u,
                                                 g_db + r * (uint64_t)nb * 4u, nb);
                        }
                        memcpy(u_base, iq2_tmp, (size_t)half_bytes);
                        job->iq2_ok[il] = 1u;
                    }
                }
            }
        }
    }
    free(iq2_tmp);
    return NULL;
}

int ds4_vulkan_repack_qwen4_moe(const void *model_map, uint64_t model_size,
                                const ds4_vulkan_moe_repack_layer *layers,
                                uint32_t n_layers) {
    if (!model_map || !layers || !n_layers) return 0;
    const char *no_rep = getenv("DS4_VK_NO_REPACK");
    if (no_rep && no_rep[0] && strcmp(no_rep, "0") != 0) return 1;
    if (!g_initialized) return 0;
    vk_submit_pending();
    vk_wait_all_inflight();

    uint8_t *q2k_ok = calloc(n_layers, 1);
    uint8_t *iq2_ok = calloc(n_layers, 1);
    if (!q2k_ok || !iq2_ok) { free(q2k_ok); free(iq2_ok); return 0; }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    VkMoeRepackJob job = {
        .model_map = model_map, .model_size = model_size,
        .layers = layers, .n_layers = n_layers, .next_q2k = 0, .next_iq2 = 0,
        .q2k_ok = q2k_ok, .iq2_ok = iq2_ok,
    };
    pthread_mutex_init(&job.lock, NULL);
    /* Phase 1: Q2_K in-place (0 B heap) across 8 threads. */
    if (vk_smem_ok(6400u) && g_vk.coop_mat_f16 && g_vk.subgroup.subgroupSize == 32u) {
        uint32_t n_thr = n_layers < 8u ? n_layers : 8u;
        pthread_t thrs[8];
        uint32_t started = 0;
        for (uint32_t i = 1; i < n_thr; i++) {
            if (pthread_create(&thrs[started], NULL, vk_moe_repack_q2k_worker, &job) == 0) started++;
        }
        vk_moe_repack_q2k_worker(&job);
        for (uint32_t i = 0; i < started; i++) pthread_join(thrs[i], NULL);
    }
    /* Phase 2: IQ2_XXS split-half across 6 threads (transient staging freed on return). */
    if (vk_smem_ok(VK_IQ2_BN_MM_SMEM) && g_vk.coop_mat_f16 && g_vk.subgroup.subgroupSize == 32u) {
        uint32_t n_thr = n_layers < 6u ? n_layers : 6u;
        pthread_t thrs[6];
        uint32_t started = 0;
        for (uint32_t i = 1; i < n_thr; i++) {
            if (pthread_create(&thrs[started], NULL, vk_moe_repack_iq2_worker, &job) == 0) started++;
        }
        vk_moe_repack_iq2_worker(&job);
        for (uint32_t i = 0; i < started; i++) pthread_join(thrs[i], NULL);
    }
    pthread_mutex_destroy(&job.lock);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

    uint32_t n_q2k = 0, n_iq2 = 0;
    uint64_t saved_bytes = 0;
    for (uint32_t il = 0; il < n_layers; il++) {
        const ds4_vulkan_moe_repack_layer *l = &layers[il];
        if (q2k_ok[il] && g_moe_repack_count < 256u) {
            uint32_t c224_rb = vk_c224_row_bytes(l->ff_dim);
            uint64_t raw_rb = type_row_bytes(10u, ((l->ff_dim + 255u) / 256u) * 256u);
            g_moe_repacks[g_moe_repack_count++] = (VkMoeRepack){
                .model_map = model_map, .key_offset = l->down_offset, .aux_offset = 0,
                .kind = VK_REPACK_Q2K_C224, .row_bytes = c224_rb,
                .n_expert = l->n_expert, .rows = l->out_dim, .cols = l->ff_dim,
            };
            n_q2k++;
            saved_bytes += (raw_rb - c224_rb) * (uint64_t)l->n_expert * l->out_dim;
        }
        if (iq2_ok[il] && g_moe_repack_count < 256u) {
            g_moe_repacks[g_moe_repack_count++] = (VkMoeRepack){
                .model_map = model_map, .key_offset = l->gate_offset, .aux_offset = l->up_offset,
                .kind = VK_REPACK_IQ2_BN, .row_bytes = 0,
                .n_expert = l->n_expert, .rows = l->ff_dim, .cols = l->in_dim,
            };
            n_iq2++;
        }
    }
    free(q2k_ok);
    free(iq2_ok);
    if (n_q2k || n_iq2) {
        fprintf(stderr, "ds4 vulkan: repacked %u Q2_K Compact224 (-%.2f GiB active) + %u IQ2_XXS Byte-Neutral (0.00 GiB) in-place in %.2f s\n",
                n_q2k, (double)saved_bytes / 1073741824.0, n_iq2, dt);
    }
    return 1;
}

static uint32_t moe_down_cols(uint32_t dtype, uint32_t ff_dim) {
    if (dtype == 10u) return ((ff_dim + 255u) / 256u) * 256u;
    return ff_dim;
}

typedef struct {
    VkDeviceAddress gate, up, shared_gate, shared_up;
    VkDeviceAddress x, y, selected, grid, signs;
    uint32_t in_dim, out_dim, row_bytes, shared_row_bytes;
    uint32_t weight_type, shared_type, n_slots, n_out;
    uint32_t down;
    uint32_t grouped, list_cap, n_expert;
    VkDeviceAddress lists, counts;
    uint32_t expert, tokens;
    VkDeviceAddress work;
} VkMoePush;

static int vk_ensure_iq2_tables(void) {
    if (g_iq2_tables) return 1;
    /* Layout: [0..2048) raw uint64_t grid, [2048..2176) raw uint8_t signs,
     * [2176..6272) pre-unpacked f16vec4 grid_h[512], [6272..8320) f16vec4 sgn_h[256]. */
    const uint64_t raw_bytes = sizeof(ds4_iq2_grid) + sizeof(ds4_iq2_ksigns);
    const uint64_t grid_h_off = 2176u;
    const uint64_t sgn_h_off = 6272u;
    const uint64_t total_bytes = 8320u;
    if (raw_bytes != grid_h_off) return 0;
    uint16_t grid_h[256 * 8];
    uint16_t sgn_h[128 * 8];
    for (uint32_t g = 0; g < 256u; g++) {
        uint64_t gw = ds4_iq2_grid[g];
        for (uint32_t i = 0; i < 8u; i++) {
            _Float16 f = (_Float16)(uint32_t)((gw >> (8u * i)) & 0xffu);
            memcpy(&grid_h[g * 8u + i], &f, 2);
        }
    }
    for (uint32_t s = 0; s < 128u; s++) {
        uint8_t sm = ds4_iq2_ksigns[s];
        for (uint32_t i = 0; i < 8u; i++) {
            _Float16 f = ((sm >> i) & 1u) ? (_Float16)(-1.0f) : (_Float16)(1.0f);
            memcpy(&sgn_h[s * 8u + i], &f, 2);
        }
    }
    g_iq2_tables = ds4_gpu_tensor_alloc(total_bytes);
    if (!g_iq2_tables) return 0;
    if (!ds4_gpu_tensor_write(g_iq2_tables, 0, ds4_iq2_grid, sizeof(ds4_iq2_grid)) ||
        !ds4_gpu_tensor_write(g_iq2_tables, sizeof(ds4_iq2_grid), ds4_iq2_ksigns, sizeof(ds4_iq2_ksigns)) ||
        !ds4_gpu_tensor_write(g_iq2_tables, grid_h_off, grid_h, sizeof(grid_h)) ||
        !ds4_gpu_tensor_write(g_iq2_tables, sgn_h_off, sgn_h, sizeof(sgn_h))) {
        ds4_gpu_tensor_free(g_iq2_tables);
        g_iq2_tables = NULL;
        return 0;
    }
    return 1;
}

static int vk_moe_launch_rw(const char *name,const VkMoePush *pc,uint32_t gx,uint32_t gy,uint32_t gz,
                            const ds4_gpu_tensor *indirect,
                            const ds4_gpu_tensor *const *reads,uint32_t nr,
                            const ds4_gpu_tensor *const *writes,uint32_t nw) {
    /* Eliminate unused dequantizers and gate/up arithmetic from down kernels. */
    const uint32_t specialization[]={pc->weight_type,pc->down,pc->shared_type};
    return vk_dispatch_rw(name,pc,sizeof(*pc),gx,gy,gz,indirect,specialization,reads,nr,writes,nw);
}

static int vk_moe_type(uint32_t type) {
    return type == 0u || type == 1u || type == 2u || type == 8u || type == 10u ||
           type == 12u || type == 16u || type == 30u || type == 39u;
}

static bool vk_moe_uses_matrix(uint32_t in_dim, uint32_t down, uint32_t weight_type,
                               uint32_t repack_kind) {
    if (!g_vk.coop_mat_f16 || g_vk.subgroup.subgroupSize != 32u || (in_dim % 32u) != 0u)
        return false;
    uint32_t need = down ? 7168u
                         : (repack_kind == VK_REPACK_IQ2_BN ? VK_IQ2_BN_MM_SMEM
                            : (weight_type == 16u ? 15872u : 11776u));
    return vk_smem_ok(need);
}

static int vk_moe_map(const void *map, uint64_t size, uint32_t type,
                       uint32_t shared_type) {
    return map == g_model_map_host && g_model_map_addr && size <= g_model_map_size &&
           vk_moe_type(type) &&
           (shared_type == UINT32_MAX || vk_moe_type(shared_type));
}

static int moe_selected_valid(const ds4_gpu_tensor *selected, uint32_t tokens,
                               uint32_t slots, uint32_t experts) {
    if (g_commands_active) return 1; /* Graph-generated router IDs stay on the GPU. */
    const int32_t *ids = (const int32_t *)tensor_host_const(selected);
    for (uint64_t i = 0; i < (uint64_t)tokens * slots; i++)
        if (ids[i] < 0 || (uint32_t)ids[i] >= experts) return 0;
    return 1;
}

static int vk_moe_dispatch(VkMoePush *pc, uint32_t n_tokens,
                           const ds4_gpu_tensor *t_x, const ds4_gpu_tensor *t_y,
                           const ds4_gpu_tensor *t_sel, const ds4_gpu_tensor *t_lists,
                           const ds4_gpu_tensor *t_counts, uint32_t repack_kind) {
    if (pc->out_dim > g_vk.props.limits.maxComputeWorkGroupCount[0] ||
        pc->n_out > g_vk.props.limits.maxComputeWorkGroupCount[1] ||
        n_tokens > g_vk.props.limits.maxComputeWorkGroupCount[2]) return 0;
    if (pc->weight_type == 16u || pc->shared_type == 16u) {
        /* Mesa's Apple GPU compiler lowers large constant arrays poorly. Keep the
         * codebook (raw + pre-unpacked f16vec4) in one shared device buffer. */
        if (!vk_ensure_iq2_tables()) return 0;
        pc->grid = g_iq2_tables->address;
        pc->signs = g_iq2_tables->address + sizeof(ds4_iq2_grid);
    }
    if (pc->grouped == 2) {
        /* Compact the expert tiles on the GPU. A single indirect dispatch
         * replaces the CPU count readback and hundreds of serial dispatches. */
        bool use_mm = vk_moe_uses_matrix(pc->in_dim, pc->down, pc->weight_type, repack_kind);
        bool use_small = false;
        if (use_mm && g_vk.subgroup.subgroupSize == 32u &&
            (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
            (pc->x & 15u) == 0u) {
            const uint64_t pairs = (uint64_t)n_tokens * pc->n_slots;
            if (!pc->down && pc->weight_type == 16u && repack_kind == VK_REPACK_IQ2_BN &&
                (pc->in_dim % 256u) == 0u && vk_smem_ok(6304u) &&
                pairs <= (uint64_t)pc->n_expert * 2u) {
                use_small = true;
            } else if (pc->down && pc->weight_type == 10u && repack_kind == VK_REPACK_Q2K_C224 &&
                       (pc->in_dim & 31u) == 0u && pc->in_dim <= 640u && vk_smem_ok(7184u) &&
                       pairs * 2u <= (uint64_t)pc->n_expert * 3u) {
                use_small = true;
            }
        }
        uint32_t tsz = use_small ? 4u : (use_mm ? 32u : 8u);
        uint32_t row_groups = use_small ? (pc->out_dim + 31u) / 32u
                                        : (use_mm ? (pc->out_dim + 63u) / 64u : pc->out_dim);
        uint64_t tiles=(uint64_t)pc->n_expert*((pc->list_cap+tsz-1ull)/tsz);
        if (tiles>(UINT32_MAX-4u)/2u ||
            (tiles+65534)/65535>g_vk.props.limits.maxComputeWorkGroupCount[2]) return 0;
        uint64_t bytes=16+tiles*8;
        if (!g_moe_work || g_moe_work->size<bytes) {
            ds4_gpu_tensor_free(g_moe_work);
            g_moe_work=ds4_gpu_tensor_alloc(bytes);
            if (!g_moe_work) return 0;
        }
        struct { VkDeviceAddress counts,work; uint32_t experts,capacity,rows,finalize,tile_toks; } args={
            pc->counts,g_moe_work->address,pc->n_expert,pc->list_cap,row_groups,0,tsz};
        const ds4_gpu_tensor *wrd[] = { t_counts }, *wwr[] = { g_moe_work };
        if (!vk_dispatch_rw("qwen_moe_work",&args,sizeof(args),1,1,1,NULL,NULL,wrd,1,wwr,1)) return 0;
        pc->work=g_moe_work->address;
        pc->tokens=n_tokens;
        const ds4_gpu_tensor *rd[] = { t_x, t_lists, t_counts, g_moe_work };
        const ds4_gpu_tensor *wr[] = { t_y };
        if (use_small) {
            return vk_dispatch_rw(pc->down ? "qwen_moe_small_c224" : "qwen_moe_small_iq2_bn",
                                  pc, sizeof(*pc), 1, 1, 1, g_moe_work, NULL, rd, 4, wr, 1);
        }
        if (use_mm && pc->down && pc->weight_type == 10u &&
            (pc->in_dim & 31u) == 0u && (pc->x & 15u) == 0u) {
            if (repack_kind == VK_REPACK_Q2K_C224) {
                const uint32_t qspec[3] = { 1u, 0u, 0u };
                return vk_dispatch_rw("qwen_moe_mm_down_q2k", pc, sizeof(*pc), 1, 1, 1,
                                      g_moe_work, qspec, rd, 4, wr, 1);
            }
            const char *no128 = getenv("DS4_VK_NO_Q2K_128T");
            if (!no128 || !no128[0] || strcmp(no128, "0") == 0) {
                const uint32_t qspec[3] = { 0u, 0u, 0u };
                return vk_dispatch_rw("qwen_moe_mm_down_q2k", pc, sizeof(*pc), 1, 1, 1,
                                      g_moe_work, qspec, rd, 4, wr, 1);
            }
        }
        if (use_mm && pc->down && pc->weight_type == 12u &&
            (pc->in_dim % 256u) == 0u && ((pc->gate | pc->row_bytes) & 15u) == 0u &&
            (pc->x & 15u) == 0u) {
            return vk_dispatch_rw("qwen_moe_mm_down_q4k", pc, sizeof(*pc), 1, 1, 1,
                                  g_moe_work, NULL, rd, 4, wr, 1);
        }
        if (use_mm && !pc->down && pc->weight_type == 12u &&
            (pc->in_dim % 256u) == 0u && ((pc->gate | pc->up | pc->row_bytes) & 15u) == 0u &&
            (pc->x & 15u) == 0u) {
            return vk_dispatch_rw("qwen_moe_mm_mid_q4k", pc, sizeof(*pc), 1, 1, 1,
                                  g_moe_work, NULL, rd, 4, wr, 1);
        }
        if (use_mm && !pc->down && pc->weight_type == 16u &&
            repack_kind == VK_REPACK_IQ2_BN &&
            (pc->in_dim % 256u) == 0u && (pc->x & 15u) == 0u) {
            return vk_dispatch_rw("qwen_moe_mm_mid_bn", pc, sizeof(*pc), 1, 1, 1,
                                  g_moe_work, NULL, rd, 4, wr, 1);
        }
        /* The remaining kernels read the original IQ2_XXS / Q2_K layouts. */
        if (repack_kind == VK_REPACK_IQ2_BN || repack_kind == VK_REPACK_Q2K_C224) return 0;
        return vk_moe_launch_rw(use_mm ? (pc->down ? "qwen_moe_mm_down" : "qwen_moe_mm_mid") : "qwen_moe_tiles",
                                pc,1,1,1,g_moe_work,rd,4,wr,1);
    }
    const ds4_gpu_tensor *rd[] = { t_x, t_sel };
    const ds4_gpu_tensor *wr[] = { t_y };
    if (pc->grouped == 0u && g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        (pc->in_dim % 32u) == 0u && (pc->x & 15u) == 0u &&
        ((pc->weight_type != 16u && pc->weight_type != 12u) || (pc->in_dim % 256u) == 0u) &&
        ((pc->shared_type != 16u && pc->shared_type != 12u) || (pc->in_dim % 256u) == 0u)) {
        uint32_t tb = (n_tokens >= 2u && n_tokens <= 4u) ? n_tokens : 1u;
        if (!pc->down && pc->weight_type == 12u && vk_smem_ok(8448u) &&
            pc->in_dim <= 2048u && ((pc->gate | pc->up | pc->row_bytes) & 15u) == 0u &&
            (pc->n_out == pc->n_slots || pc->shared_type == 8u ||
             (pc->shared_type == 30u && ((pc->shared_gate | pc->shared_up | pc->shared_row_bytes) & 15u) == 0u))) {
            const uint32_t qspec[3] = { pc->shared_type, 0u, tb };
            uint32_t gy = (pc->n_out > pc->n_slots && pc->shared_type == 30u)
                ? (pc->n_slots + 4u) : pc->n_out;
            pc->tokens = n_tokens;
            return vk_dispatch_rw("qwen_moe_decode_q4k_mid", pc, sizeof(*pc),
                                  (pc->out_dim + 63u) / 64u, gy, n_tokens,
                                  NULL, qspec, rd, 2, wr, 1);
        }
        if (pc->down && pc->weight_type == 12u && vk_smem_ok(4224u) &&
            pc->in_dim <= 1024u && ((pc->gate | pc->row_bytes) & 15u) == 0u &&
            (pc->n_out == pc->n_slots || pc->shared_type == 8u ||
             (pc->shared_type == 30u && ((pc->shared_gate | pc->shared_row_bytes) & 15u) == 0u))) {
            const uint32_t qspec[3] = { pc->shared_type, 0u, tb };
            uint32_t gy = (pc->n_out > pc->n_slots && pc->shared_type == 30u)
                ? (pc->n_slots + 4u) : pc->n_out;
            pc->tokens = n_tokens;
            return vk_dispatch_rw("qwen_moe_decode_q4k_down", pc, sizeof(*pc),
                                  (pc->out_dim + 63u) / 64u, gy, n_tokens,
                                  NULL, qspec, rd, 2, wr, 1);
        }
        if (!pc->down && pc->weight_type == 16u &&
            vk_smem_ok(pc->in_dim <= 2048u ? 8320u : 9344u) &&
            repack_kind == VK_REPACK_IQ2_BN && pc->in_dim <= 2560u &&
            (pc->n_out == pc->n_slots || pc->shared_type == 8u ||
             (pc->shared_type == 30u && ((pc->shared_gate | pc->shared_up | pc->shared_row_bytes) & 15u) == 0u))) {
            const uint32_t x_vec4 = pc->in_dim <= 2048u ? 512u : 640u;
            const uint32_t bspec[3] = { pc->shared_type, x_vec4, tb };
            uint32_t gy = (pc->n_out > pc->n_slots && pc->shared_type == 30u)
                ? (pc->n_slots + 4u) : pc->n_out;
            pc->tokens = n_tokens;
            return vk_dispatch_rw("qwen_moe_decode_iq2_bn", pc, sizeof(*pc),
                                  (pc->out_dim + 31u) / 32u, gy, n_tokens,
                                  NULL, bspec, rd, 2, wr, 1);
        }
        if (pc->down && pc->weight_type == 10u && vk_smem_ok(6400u) &&
            repack_kind == VK_REPACK_Q2K_C224 && pc->in_dim <= 1024u &&
            (pc->n_out == pc->n_slots || pc->shared_type == 8u ||
             (pc->shared_type == 30u && ((pc->shared_gate | pc->shared_row_bytes) & 15u) == 0u))) {
            const uint32_t cspec[3] = { pc->shared_type, 0u, tb };
            uint32_t gy = (pc->n_out > pc->n_slots && pc->shared_type == 30u)
                ? (pc->n_slots + 4u) : pc->n_out;
            pc->tokens = n_tokens;
            return vk_dispatch_rw("qwen_moe_decode_c224", pc, sizeof(*pc),
                                  (pc->out_dim + 63u) / 64u, gy, n_tokens,
                                  NULL, cspec, rd, 2, wr, 1);
        }
        if (repack_kind == VK_REPACK_IQ2_BN || repack_kind == VK_REPACK_Q2K_C224) return 0;
        if (!pc->down && pc->weight_type == 16u &&
            (pc->n_out == pc->n_slots || pc->shared_type == 8u)) {
            uint32_t rows_per_wg = 8u; /* 8 subgroups x 1 row = 256 threads/WG */
            const uint32_t ispec[] = { pc->weight_type, 1u | (tb << 1u), pc->shared_type };
            pc->tokens = n_tokens;
            return vk_dispatch_rw("qwen_moe_decode_iq2",pc,sizeof(*pc),(pc->out_dim+rows_per_wg-1u)/rows_per_wg,pc->n_out,n_tokens,NULL,ispec,rd,2,wr,1);
        }
        uint32_t nr_sg = (pc->down && (pc->weight_type == 10u || pc->weight_type == 12u)) ? 4u : 2u;
        uint32_t rows_per_wg = 4u * nr_sg;
        pc->tokens = n_tokens;
        const uint32_t dspec[] = { pc->weight_type, pc->down | (tb << 1u), pc->shared_type };
        return vk_dispatch_rw("qwen_moe_decode",pc,sizeof(*pc),(pc->out_dim+rows_per_wg-1u)/rows_per_wg,pc->n_out,n_tokens,NULL,dspec,rd,2,wr,1);
    }
    /* A supported GPU operation must fail visibly if its shader is missing;
     * silently running the reference would make GPU parity tests misleading. */
    if (repack_kind == VK_REPACK_IQ2_BN || repack_kind == VK_REPACK_Q2K_C224) return 0;
    return vk_moe_launch_rw("qwen_moe",pc,pc->out_dim,
                            pc->grouped ? pc->n_slots : pc->n_out,n_tokens,NULL,rd,2,wr,1);
}

uint8_t *ds4_vulkan_resident_weights(const void *map, uint64_t size) {
    VkModelMap *m;
    uint64_t offset;
    if (!model_location(map, size, 0, size, &m, &offset) || m->span_count ||
        m->slab->map == map || ds4_vulkan_streaming_enabled()) return NULL;
    return m->slab->map;
}

/* A worker snapshots only its own expert. The inference thread uses the same
 * addresses in reverse after the forward fence. Either projection can have
 * fallen back to its original GGUF layout independently at load time. */
void ds4_vulkan_refit_q2_transfer(const void *map, uint8_t *resident, const uint64_t offsets[3],
        uint32_t expert, uint8_t *gate, uint8_t *up, uint8_t *down, bool publish) {
    if (vk_find_repack(map, offsets[0], offsets[1], VK_REPACK_IQ2_BN,
                       REFIT_EXPERTS, REFIT_FF, REFIT_EMBD)) {
        const uint32_t half = REFIT_EXPERTS / 2;
        uint8_t *base = resident + offsets[expert / half];
        const size_t first = (expert % half) * REFIT_BLOCKS;
        uint8_t *codes = base + first * 128;
        uint8_t *scales = base + half * REFIT_BLOCKS * 128 + first * 4;
        if (publish) {
            vk_repack_iq2_bn_row(gate, up, (uint32_t *)codes, scales, REFIT_BLOCKS);
        } else {
            for (size_t b = 0; b < REFIT_BLOCKS; b++) {
                memcpy(gate + 66*b, scales + 4*b, 2);
                memcpy(up + 66*b, scales + 4*b + 2, 2);
                for (int j = 0; j < 8; j++, codes += 16) {
                    memcpy(gate + 66*b + 2 + 8*j, codes, 8);
                    memcpy(up + 66*b + 2 + 8*j, codes + 8, 8);
                }
            }
        }
    } else {
        uint8_t *g = resident + offsets[0] + expert * REFIT_IQ2_BYTES;
        uint8_t *u = resident + offsets[1] + expert * REFIT_IQ2_BYTES;
        memcpy(publish ? g : gate, publish ? gate : g, REFIT_IQ2_BYTES);
        memcpy(publish ? u : up, publish ? up : u, REFIT_IQ2_BYTES);
    }

    uint8_t *d = resident + offsets[2] + expert * REFIT_Q2K_BYTES;
    if (!vk_find_repack(map, offsets[2], 0, VK_REPACK_Q2K_C224,
                        REFIT_EXPERTS, REFIT_EMBD, REFIT_FF)) {
        memcpy(publish ? d : down, publish ? down : d, REFIT_Q2K_BYTES);
        return;
    }
    /* Two complete blocks per row. Undo the transpose of the four bit planes. */
    for (int row = 0; row < REFIT_EMBD; row++, d += 168, down += 168) {
        if (publish) {
            vk_repack_q2k_c224_row(down, d, REFIT_FF, 168);
            continue;
        }
        for (int b = 0; b < 2; b++) {
            uint8_t *raw = down + b * 84;
            memcpy(raw, d + 128 + b * 16, 16);
            memcpy(raw + 80, d + 160 + b * 4, 4);
            for (int i = 0; i < 64; i++) {
                const uint8_t *q = d + b * 64 + (i / 32) * 32 + (i % 32) / 4;
                int shift = 2 * (i % 4);
                raw[16 + i] = ((q[0] >> shift) & 3) | (((q[8] >> shift) & 3) << 2) |
                              (((q[16] >> shift) & 3) << 4) | (((q[24] >> shift) & 3) << 6);
            }
        }
    }
}

/* Q4 side cache is projection-major within each layer. The base dispatch
 * already wrote every slot, including the shared expert. Recompute just
 * promoted pairs, then apply their low-rank output corrections. */
int ds4_vulkan_refit_apply(const ds4_gpu_tensor *index, const ds4_gpu_tensor *q4,
        const ds4_gpu_tensor *factors, uint32_t slots, uint32_t layer, uint32_t tokens,
        const ds4_gpu_tensor *x, ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
        const ds4_gpu_tensor *counts, uint32_t capacity) {
    const uint32_t stride = REFIT_SLOTS + !capacity;
    const uint64_t pairs = (uint64_t)tokens * stride;
    if (!slots || slots > REFIT_MAX_HOT) return 0;
    const uint64_t bank = slots * REFIT_Q_BYTES;
    const uint64_t rows = (uint64_t)(layer + 1) * slots;
    if (!index || !x || !mid || !part || !selected || !tokens || layer >= REFIT_LAYERS ||
        !vk_smem_ok(11776u) || g_vk.subgroup.subgroupSize != 32u ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        index->size < (layer + 1) * REFIT_INDEX * 4 ||
        (q4 && q4->size < rows * 3 * REFIT_Q_BYTES) ||
        (factors && factors->size < rows * REFIT_FACTORS * 4) ||
        selected->size < (uint64_t)tokens * REFIT_SLOTS * 4 ||
        x->size < (uint64_t)tokens * REFIT_EMBD * 4 || part->size < pairs * REFIT_EMBD * 4 ||
        mid->size < pairs * REFIT_FF * 4 || ((x->address | mid->address | part->address) & 15u) ||
        (capacity && (capacity < tokens || !counts || !lists ||
         counts->size < REFIT_EXPERTS * 4 || lists->size < (uint64_t)REFIT_EXPERTS * capacity * 4)))
        return 0;
    const VkDeviceAddress table = index->address + layer * REFIT_INDEX * 4;
    if (q4) {
        VkDeviceAddress base = q4->address + layer * 3 * bank;
        if (base & 15u) return 0;
        for (int down = 0; down < 2; down++) {
            uint32_t cols = down ? REFIT_FF : REFIT_EMBD, out = down ? REFIT_EMBD : REFIT_FF;
            VkMoePush pc = {
                .gate = down ? base + 2 * bank : base, .up = base + bank,
                .x = down ? mid->address : x->address, .y = down ? part->address : mid->address,
                .selected = selected->address, .grid = table, .tokens = tokens,
                .in_dim = cols, .out_dim = out, .row_bytes = cols / 256 * 144,
                .weight_type = 12, .shared_type = UINT32_MAX, .down = down,
                .n_slots = REFIT_SLOTS, .n_out = stride, .n_expert = REFIT_EXPERTS,
                .list_cap = capacity, .grouped = 5,
                .lists = capacity ? lists->address : 0, .counts = capacity ? counts->address : 0
            };
            const ds4_gpu_tensor *rd[] = { down ? mid : x, selected, index, q4, lists, counts };
            const ds4_gpu_tensor *wr[] = { down ? part : mid };
            if (capacity && g_vk.coop_mat_f16) {
                if (!vk_dispatch_rw(down ? "qwen_moe_mm_down_q4k" : "qwen_moe_mm_mid_q4k",
                        &pc, sizeof(pc), out / 64, (tokens + 31) / 32, slots,
                        NULL, NULL, rd, 6, wr, 1)) return 0;
            } else {
                const uint32_t spec[] = { UINT32_MAX, 1, 1 };
                if (!vk_dispatch_rw(down ? "qwen_moe_decode_q4k_down" : "qwen_moe_decode_q4k_mid",
                        &pc, sizeof(pc), out / 64, REFIT_SLOTS, tokens,
                        NULL, spec, rd, 4, wr, 1)) return 0;
            }
        }
    }
    if (!factors) return 1;
    struct { VkDeviceAddress x, y, selected, slots, factors; uint32_t stride; } pc = {
        x->address, part->address, selected->address, table,
        factors->address + layer * slots * REFIT_FACTORS * 4, stride
    };
    const ds4_gpu_tensor *rd[] = { x, part, selected, index, factors }, *wr[] = { part };
    return vk_dispatch_rw("qwen_refit_residual", &pc, sizeof(pc), REFIT_SLOTS, tokens, 1,
                          NULL, NULL, rd, 5, wr, 1);
}

int ds4_vulkan_refit_energy(ds4_gpu_tensor *stats, ds4_gpu_tensor *samples, uint32_t layer, uint32_t tokens,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, uint32_t capacity) {
    const uint32_t n = REFIT_LAYERS * REFIT_EXPERTS;
    const uint64_t pairs = (uint64_t)tokens * REFIT_SLOTS;
    if (!stats || !x || !mid || !selected || !tokens || layer >= REFIT_LAYERS ||
        (samples && samples->size < (uint64_t)n * REFIT_SAMPLES * REFIT_EMBD * 2) ||
        stats->size < (uint64_t)n * (REFIT_CHANNELS + 1) * 4 ||
        x->size < (uint64_t)tokens * REFIT_EMBD * 4 || selected->size < pairs * 4 ||
        mid->size < (pairs + (capacity ? 0 : tokens)) * REFIT_FF * 4 ||
        (capacity && (!lists || !counts || capacity < tokens ||
          lists->size < (uint64_t)REFIT_EXPERTS * capacity * 4 || counts->size < REFIT_EXPERTS * 4)) ||
        (!capacity && tokens > 8)) return 0;
    const uint32_t first = layer * REFIT_EXPERTS;
    struct {
        VkDeviceAddress x, mid, selected, lists, counts, hits, energy, samples;
        uint32_t tokens, capacity, slots, experts, embd, ff;
    } pc = {
        x->address, mid->address, selected->address, capacity ? lists->address : 0,
        capacity ? counts->address : 0, stats->address + first * 4,
        stats->address + (n + first * REFIT_CHANNELS) * 4,
        samples ? samples->address + (uint64_t)first * REFIT_SAMPLES * REFIT_EMBD * 2 : 0,
        tokens, capacity, REFIT_SLOTS, REFIT_EXPERTS, REFIT_EMBD, REFIT_FF
    };
    const ds4_gpu_tensor *rd[] = { x, mid, selected, lists, counts }, *wr[] = { stats, samples };
    return vk_dispatch_rw("qwen_refit", &pc, sizeof(pc), (REFIT_CHANNELS + 127) / 128,
                          capacity ? REFIT_EXPERTS : (uint32_t)pairs, 1, NULL, NULL,
                          rd, capacity ? 5 : 3, wr, samples ? 2 : 1);
}

int ds4_gpu_qwen4_moe_build_lists_tensor(
        ds4_gpu_tensor *lists, ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_slots,
        uint32_t n_expert, uint32_t list_cap) {
    if (!lists || !counts || !selected || !n_tokens || !n_slots ||
        !n_expert || !list_cap) return 0;
    if (lists->size < (uint64_t)n_expert * list_cap * 4 ||
        counts->size < (uint64_t)n_expert * 4 ||
        selected->size < (uint64_t)n_tokens * n_slots * 4) return 0;
    if (!vk_fill(counts,0,(uint64_t)n_expert*4)) return 0;
    struct { VkDeviceAddress selected,lists,counts; uint32_t tokens,slots,experts,capacity,invert; } pc={
        selected->address,lists->address,counts->address,n_tokens,n_slots,n_expert,list_cap,0};
    const ds4_gpu_tensor *rd[] = { selected, counts }, *wr[] = { lists, counts };
    return vk_dispatch_rw("qwen_moe_lists",&pc,sizeof(pc),((uint64_t)n_tokens*n_slots+127)/128,1,1,NULL,NULL,rd,2,wr,2);
}

int ds4_gpu_qwen4_moe_mid_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *selected, const void *model_map,
        uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens,
        uint32_t n_slots, uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset,
        uint32_t shared_type) {
    if (!mid || !x || !selected || !n_tokens || !in_dim || !ff_dim) return 0;
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    if (mid->size < (uint64_t)n_tokens * n_out * ff_dim * 4 ||
        x->size < (uint64_t)n_tokens * in_dim * 4 ||
        selected->size < (uint64_t)n_tokens * n_slots * 4) return 0;
    uint64_t rowb = type_row_bytes(weight_type, in_dim);
    uint64_t srowb = has_shared ? type_row_bytes(shared_type, in_dim) : 0;
    if (!rowb || (has_shared && !srowb)) return 0;
    if (vk_moe_map(model_map, model_size, weight_type, shared_type)) {
        if (rowb > UINT32_MAX || srowb > UINT32_MAX) return 0;
        VkDeviceAddress ga = model_address(model_map, model_size, gate_offset, rowb * (uint64_t)n_total_expert * ff_dim);
        VkDeviceAddress ua = model_address(model_map, model_size, up_offset, rowb * (uint64_t)n_total_expert * ff_dim);
        VkDeviceAddress sga = has_shared ? model_address(model_map, model_size, shared_gate_offset, srowb * ff_dim) : 0;
        VkDeviceAddress sua = has_shared ? model_address(model_map, model_size, shared_up_offset, srowb * ff_dim) : 0;
        if (!ga || !ua || (has_shared && (!sga || !sua))) return 0;
        if (!moe_selected_valid(selected, n_tokens, n_slots, n_total_expert)) return 0;
        const VkMoeRepack *rep = (weight_type == 16u)
            ? vk_find_repack(model_map, gate_offset, up_offset, VK_REPACK_IQ2_BN,
                             n_total_expert, ff_dim, in_dim)
            : NULL;
        VkMoePush pc = {
            .gate = ga, .up = ua,
            .shared_gate = sga, .shared_up = sua,
            .x = x->address, .y = mid->address, .selected = selected->address,
            .in_dim = in_dim, .out_dim = ff_dim,
            .row_bytes = (uint32_t)rowb, .shared_row_bytes = (uint32_t)srowb,
            .weight_type = weight_type, .shared_type = shared_type,
            .n_slots = n_slots, .n_out = n_out, .n_expert = n_total_expert,
        };
        return vk_moe_dispatch(&pc, n_tokens, x, mid, selected, NULL, NULL,
                               rep ? rep->kind : VK_REPACK_NONE);
    }
    const uint8_t *gate = model_bytes(model_map, model_size, gate_offset,
                                      rowb * (uint64_t)n_total_expert * ff_dim);
    const uint8_t *up = model_bytes(model_map, model_size, up_offset,
                                    rowb * (uint64_t)n_total_expert * ff_dim);
    const uint8_t *sg = has_shared
        ? model_bytes(model_map, model_size, shared_gate_offset, srowb * ff_dim) : NULL;
    const uint8_t *su = has_shared
        ? model_bytes(model_map, model_size, shared_up_offset, srowb * ff_dim) : NULL;
    if (!gate || !up || (has_shared && (!sg || !su))) return 0;
    if (!moe_selected_valid(selected, n_tokens, n_slots, n_total_expert)) return 0;
    const int32_t *sel = (const int32_t *)(selected->slab->map + selected->offset);
    const float *xv = tensor_host_const(x);
    float *m = tensor_host(mid);
    for (uint32_t t = 0; t < n_tokens; t++) {
        const float *xt = xv + (uint64_t)t * in_dim;
        for (uint32_t s = 0; s < n_out; s++) {
            const bool shared = has_shared && s == n_slots;
            int32_t e = shared ? 0 : sel[(uint64_t)t * n_slots + s];
            const uint8_t *gbase = shared ? sg : gate;
            const uint8_t *ubase = shared ? su : up;
            const uint64_t stride = shared ? srowb : rowb;
            const uint32_t wt = shared ? shared_type : weight_type;
            const uint64_t base = shared ? 0 : (uint64_t)e * ff_dim;
            for (uint32_t f = 0; f < ff_dim; f++) {
                double g = weight_dot(wt, gbase + (base + f) * stride,
                                      0, in_dim, xt);
                double u = weight_dot(wt, ubase + (base + f) * stride,
                                      0, in_dim, xt);
                m[((uint64_t)t * n_out + s) * ff_dim + f] =
                    (float)(silu_d(g) * u);
            }
        }
    }
    return 1;
}

int ds4_gpu_qwen4_moe_down_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *selected, const void *model_map,
        uint64_t model_size, uint64_t down_offset, uint32_t weight_type,
        uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim, uint64_t shared_down_offset,
        uint32_t shared_type) {
    if (!part || !mid || !selected || !n_tokens || !ff_dim || !out_dim) return 0;
    if ((ff_dim & 31u) != 0) return 0;
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    if (part->size < (uint64_t)n_tokens * n_out * out_dim * 4 ||
        mid->size < (uint64_t)n_tokens * n_out * ff_dim * 4 ||
        selected->size < (uint64_t)n_tokens * n_slots * 4) return 0;
    const uint32_t DF = moe_down_cols(weight_type, ff_dim);
    uint64_t rowb = type_row_bytes(weight_type, DF);
    uint64_t srowb = has_shared ? type_row_bytes(shared_type, ff_dim) : 0;
    if (!rowb || (has_shared && !srowb)) return 0;
    if (vk_moe_map(model_map, model_size, weight_type, shared_type)) {
        if (rowb > UINT32_MAX || srowb > UINT32_MAX) return 0;
        VkDeviceAddress da = model_address(model_map, model_size, down_offset, rowb * (uint64_t)n_total_expert * out_dim);
        VkDeviceAddress sda = has_shared ? model_address(model_map, model_size, shared_down_offset, srowb * out_dim) : 0;
        if (!da || (has_shared && !sda)) return 0;
        if (!moe_selected_valid(selected, n_tokens, n_slots, n_total_expert)) return 0;
        const VkMoeRepack *rep = (weight_type == 10u)
            ? vk_find_repack(model_map, down_offset, 0, VK_REPACK_Q2K_C224,
                             n_total_expert, out_dim, ff_dim)
            : NULL;
        VkMoePush pc = {
            .gate = da,
            .shared_gate = sda,
            .x = mid->address, .y = part->address, .selected = selected->address,
            .in_dim = ff_dim, .out_dim = out_dim,
            .row_bytes = rep ? rep->row_bytes : (uint32_t)rowb, .shared_row_bytes = (uint32_t)srowb,
            .weight_type = weight_type, .shared_type = shared_type,
            .n_slots = n_slots, .n_out = n_out, .down = 1, .n_expert = n_total_expert,
        };
        return vk_moe_dispatch(&pc, n_tokens, mid, part, selected, NULL, NULL,
                               rep ? rep->kind : VK_REPACK_NONE);
    }
    const uint8_t *down = model_bytes(model_map, model_size, down_offset,
                                      rowb * (uint64_t)n_total_expert * out_dim);
    const uint8_t *sd = has_shared
        ? model_bytes(model_map, model_size, shared_down_offset, srowb * out_dim) : NULL;
    if (!down || (has_shared && !sd)) return 0;
    if (!moe_selected_valid(selected, n_tokens, n_slots, n_total_expert)) return 0;
    const int32_t *sel = (const int32_t *)(selected->slab->map + selected->offset);
    const float *mv = tensor_host_const(mid);
    float *pv = tensor_host(part);
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t s = 0; s < n_out; s++) {
            const bool shared = has_shared && s == n_slots;
            int32_t e = shared ? 0 : sel[(uint64_t)t * n_slots + s];
            const uint8_t *base = shared ? sd : down + (uint64_t)e * out_dim * rowb;
            const uint64_t stride = shared ? srowb : rowb;
            const uint32_t wt = shared ? shared_type : weight_type;
            const float *mi = mv + ((uint64_t)t * n_out + s) * ff_dim;
            for (uint32_t d = 0; d < out_dim; d++) {
                pv[((uint64_t)t * n_out + s) * out_dim + d] =
                    (float)weight_dot(wt, base + (uint64_t)d * stride,
                                      0, ff_dim, mi);
            }
        }
    }
    return 1;
}

int ds4_vulkan_qwen4_moe_down_reduce_tensor(
        ds4_gpu_tensor *blk_out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sh_gate,
        const ds4_gpu_tensor *inj, const void *model_map, uint64_t model_size,
        uint64_t down_offset, uint32_t weight_type,
        uint64_t shared_down_offset, uint32_t shared_type,
        uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim, uint32_t n_hc) {
    if (!blk_out || !mid || !selected || !weights || !n_tokens || !n_slots ||
        n_slots > 32u || !ff_dim || !out_dim || (ff_dim & 31u) != 0u ||
        weight_type != 10u || (shared_type != 8u && shared_type != UINT32_MAX) ||
        (n_hc != 4u && n_hc != 0u)) return 0;
    /* When down weights are repacked to Compact224, the parallel 2-step path
     * (qwen_moe_decode_c224 + qwen_moe_reduce) is ~1.8x faster than fused raw down_reduce. */
    if (vk_find_repack(model_map, down_offset, 0, VK_REPACK_Q2K_C224,
                       n_total_expert, out_dim, ff_dim)) return 0;
    if (g_vk.subgroup.subgroupSize != 32u ||
        !(g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) return 0;
    const bool has_shared = (shared_type != UINT32_MAX);
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    if (!vk_moe_map(model_map, model_size, weight_type, shared_type)) return 0;
    if (mid->size < (uint64_t)n_tokens * n_out * ff_dim * 4 ||
        selected->size < (uint64_t)n_tokens * n_slots * 4 ||
        weights->size < (uint64_t)n_tokens * n_slots * 4 ||
        blk_out->size < (uint64_t)n_tokens * out_dim * 4 ||
        (sh_gate && sh_gate->size < (uint64_t)n_tokens * 4)) return 0;
    if (n_hc) {
        if (!R || !inj ||
            R->size < (uint64_t)n_tokens * n_hc * out_dim * 4 ||
            inj->size < (uint64_t)n_tokens * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * 4) return 0;
    }
    if (((mid->address | blk_out->address | (R ? R->address : 0ul) |
          (inj ? inj->address : 0ul)) & 15u) != 0u) return 0;
    const uint32_t DF = moe_down_cols(weight_type, ff_dim);
    uint64_t rowb = type_row_bytes(weight_type, DF);
    uint64_t srowb = has_shared ? type_row_bytes(shared_type, ff_dim) : 0;
    if (!rowb || rowb > UINT32_MAX || (has_shared && (!srowb || srowb > UINT32_MAX))) return 0;
    VkDeviceAddress da = model_address(model_map, model_size, down_offset,
                                       rowb * (uint64_t)n_total_expert * out_dim);
    VkDeviceAddress sda = has_shared
        ? model_address(model_map, model_size, shared_down_offset, srowb * out_dim) : 0;
    if (!da || (has_shared && !sda)) return 0;
    if (!moe_selected_valid(selected, n_tokens, n_slots, n_total_expert)) return 0;
    struct {
        VkDeviceAddress down_w, sh_down_w, x, selected, weights, sh_gate, blk_out, R, inj;
        uint32_t in_dim, out_dim, row_bytes, sh_row_bytes;
        uint32_t n_slots, n_out, tokens, hc;
    } pc = {
        da, sda, mid->address, selected->address, weights->address,
        sh_gate ? sh_gate->address : 0, blk_out->address,
        n_hc ? R->address : 0, n_hc ? inj->address : 0,
        ff_dim, out_dim, (uint32_t)rowb, (uint32_t)srowb,
        n_slots, n_out, n_tokens, n_hc
    };
    const uint32_t spec[3] = { n_hc, n_slots == 10u ? 10u : 0u, (has_shared && sh_gate) ? 1u : 0u };
    const ds4_gpu_tensor *rd[] = { mid, selected, weights, sh_gate, n_hc ? R : NULL, n_hc ? inj : NULL };
    const ds4_gpu_tensor *wr[] = { blk_out, n_hc ? R : NULL };
    uint32_t gx = (out_dim + 7u) / 8u;
    return vk_dispatch_rw("qwen_moe_down_reduce", &pc, sizeof(pc), gx, n_tokens, 1,
                          NULL, spec, rd, 6, wr, n_hc ? 2u : 1u);
}

int ds4_gpu_qwen4_moe_reduce_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *shared_gate,
        const ds4_gpu_tensor *shared, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *inj, uint32_t n_tokens, uint32_t n_slots,
        uint32_t part_stride, uint32_t dim, uint32_t n_hc) {
    if (!out || !part || !weights || !n_tokens || !n_slots ||
        !part_stride || !dim || part_stride < n_slots) return 0;
    const uint32_t CH = DS4_QWEN4_HC_CHUNKS;
    if (out->size < (uint64_t)n_tokens * dim * 4 ||
        part->size < (uint64_t)n_tokens * part_stride * dim * 4 ||
        weights->size < (uint64_t)n_tokens * n_slots * 4 ||
        (shared_gate && shared_gate->size < (uint64_t)n_tokens * 4)) return 0;
    if (shared && shared->size < (uint64_t)n_tokens * dim * 4) return 0;
    if (n_hc) {
        if (!R || !inj ||
            R->size < (uint64_t)n_tokens * n_hc * dim * 4 ||
            inj->size < (uint64_t)n_tokens * n_hc * CH * n_hc * 4) return 0;
    }
    VkUtilPush pc={.out_data=out->address,.a=part->address,.b=weights->address,
        .c=shared_gate?shared_gate->address:0,.d=shared?shared->address:0,
        .e=R?R->address:0,.f=inj?inj->address:0,.mode=4,.rows=n_tokens,.dim=dim,
        .hc=n_hc,.slots=n_slots,.stride=part_stride};
    const ds4_gpu_tensor *rd[] = { part, weights, shared_gate, shared, n_hc ? R : NULL, n_hc ? inj : NULL };
    const ds4_gpu_tensor *wr[] = { out, n_hc ? R : NULL };
    if ((n_hc == 4u || n_hc == 0u) && n_slots <= 32u && ((dim & 3u) == 0u) &&
        g_vk.subgroup.subgroupSize == 32u &&
        (g_vk.subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        (((out->address | part->address | (shared ? shared->address : 0ul) |
           (R ? R->address : 0ul) | (inj ? inj->address : 0ul)) & 15u) == 0u)) {
        const uint32_t rspec[3] = { n_hc, n_slots == 10u ? 10u : (n_slots == 8u ? 8u : 0u), 0u };
        return vk_dispatch_rw("qwen_moe_reduce", &pc, sizeof(pc), (dim / 4u + 31u) / 32u, n_tokens, 1,
                              NULL, rspec, rd, 6, wr, n_hc ? 2u : 1u);
    }
    const uint32_t spec[3]={4u,0u,0u};
    bool vec4_ok = n_tokens > 8u && n_slots <= 32u && ((dim & 3u) == 0u) &&
        (((out->address | part->address | (shared ? shared->address : 0ul) |
           (R ? R->address : 0ul)) & 15u) == 0u);
    uint32_t gx = vec4_ok ? ((dim / 4u + 127u) / 128u) : ((dim + 127u) / 128u);
    return vk_dispatch_rw("qwen_util",&pc,sizeof(pc),gx,n_tokens,1,NULL,spec,rd,6,wr,n_hc ? 2u : 1u);
}

static double weight_dot_f16_tiles(uint32_t type, const uint8_t *row,
                                   uint32_t start, uint32_t n,
                                   const float *x) {
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double w = (double)(_Float16)(float)weight_elem(type, row, start + i);
        double xv = (double)(_Float16)x[i];
        acc += w * xv;
    }
    return acc;
}

static int moe_mm_impl(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                       const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
                       const void *model_map, uint64_t model_size,
                       uint64_t gate_offset, uint64_t up_offset,
                       uint64_t down_offset, uint32_t weight_type,
                       uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots,
                       uint32_t n_out, uint32_t in_dim, uint32_t ff_dim,
                       uint32_t out_dim, uint32_t list_cap, int down) {
    if (!out || !x || !lists || !counts || !n_tokens || !n_slots ||
        !n_out || !in_dim || !ff_dim || !list_cap) return 0;
    if (lists->size < (uint64_t)n_expert * list_cap * 4 ||
        counts->size < (uint64_t)n_expert * 4) return 0;
    if (vk_moe_map(model_map, model_size, weight_type, UINT32_MAX)) {
        uint32_t cols=down?ff_dim:in_dim, rows=down?out_dim:ff_dim;
        uint64_t rb=type_row_bytes(weight_type,down?moe_down_cols(weight_type,ff_dim):in_dim);
        uint64_t wbytes=rb*(uint64_t)n_expert*rows;
        VkDeviceAddress gate=model_address(model_map,model_size,down?down_offset:gate_offset,wbytes);
        VkDeviceAddress up=down?0:model_address(model_map,model_size,up_offset,wbytes);
        if (!rb || rb>UINT32_MAX || !gate || (!down && !up) ||
            !tensor_bounds(out,0,(uint64_t)n_tokens*n_out*rows*4) ||
            !tensor_bounds(x,0,(uint64_t)n_tokens*(down?n_out:1)*cols*4)) return 0;
        const VkMoeRepack *rep = NULL;
        if (down && weight_type == 10u) {
            rep = vk_find_repack(model_map, down_offset, 0, VK_REPACK_Q2K_C224,
                                 n_expert, rows, cols);
        } else if (!down && weight_type == 16u) {
            rep = vk_find_repack(model_map, gate_offset, up_offset, VK_REPACK_IQ2_BN,
                                 n_expert, rows, cols);
        }
        VkMoePush pc={.gate=gate,.up=up,.x=x->address,.y=out->address,
            .in_dim=cols,.out_dim=rows,.row_bytes=(rep && rep->row_bytes)?rep->row_bytes:(uint32_t)rb,
            .weight_type=weight_type,.shared_type=UINT32_MAX,
            .n_slots=n_slots,.n_out=n_out,.down=down,.grouped=2,.list_cap=list_cap,.n_expert=n_expert,
            .lists=lists->address,.counts=counts->address};
        return vk_moe_dispatch(&pc,n_tokens,x,out,NULL,lists,counts,
                               rep ? rep->kind : VK_REPACK_NONE);
    }
    const int32_t *lst = (const int32_t *)(lists->slab->map + lists->offset);
    const int32_t *cnt = (const int32_t *)(counts->slab->map + counts->offset);
    const float *xv = tensor_host_const(x);
    float *ov = tensor_host(out);
    if (down) {
        uint32_t DF = moe_down_cols(weight_type, ff_dim);
        uint64_t rb = type_row_bytes(weight_type, DF);
        uint64_t srb = type_row_bytes(weight_type, ff_dim);
        if (!rb) return 0;
        const uint8_t *dw = model_bytes(model_map, model_size, down_offset,
                                        rb * (uint64_t)n_expert * out_dim);
        if (!dw) return 0;
        (void)srb;
        for (uint32_t e = 0; e < n_expert; e++) {
            int32_t c = cnt[e];
            if (c < 0) c = 0;
            if ((uint32_t)c > list_cap) c = (int32_t)list_cap;
            for (int32_t i = 0; i < c; i++) {
                int32_t pair = lst[(uint64_t)e * list_cap + i];
                uint32_t t = (uint32_t)pair / n_slots;
                uint32_t s = (uint32_t)pair % n_slots;
                if (t >= n_tokens) continue;
                const float *mi = xv + ((uint64_t)t * n_out + s) * ff_dim;
                for (uint32_t d = 0; d < out_dim; d++)
                    ov[((uint64_t)t * n_out + s) * out_dim + d] =
                        (float)weight_dot_f16_tiles(weight_type,
                                          dw + ((uint64_t)e * out_dim + d) * rb,
                                          0, ff_dim, mi);
            }
        }
    } else {
        uint64_t rb = type_row_bytes(weight_type, in_dim);
        if (!rb) return 0;
        const uint8_t *gw = model_bytes(model_map, model_size, gate_offset,
                                        rb * (uint64_t)n_expert * ff_dim);
        const uint8_t *uw = model_bytes(model_map, model_size, up_offset,
                                        rb * (uint64_t)n_expert * ff_dim);
        if (!gw || !uw) return 0;
        for (uint32_t e = 0; e < n_expert; e++) {
            int32_t c = cnt[e];
            if (c < 0) c = 0;
            if ((uint32_t)c > list_cap) c = (int32_t)list_cap;
            for (int32_t i = 0; i < c; i++) {
                int32_t pair = lst[(uint64_t)e * list_cap + i];
                uint32_t t = (uint32_t)pair / n_slots;
                uint32_t s = (uint32_t)pair % n_slots;
                if (t >= n_tokens) continue;
                const float *xt = xv + (uint64_t)t * in_dim;
                for (uint32_t f = 0; f < ff_dim; f++) {
                    double g = weight_dot_f16_tiles(weight_type,
                        gw + ((uint64_t)e * ff_dim + f) * rb, 0, in_dim, xt);
                    double u = weight_dot_f16_tiles(weight_type,
                        uw + ((uint64_t)e * ff_dim + f) * rb, 0, in_dim, xt);
                    ov[((uint64_t)t * n_out + s) * ff_dim + f] =
                        (float)(silu_d(g) * u);
                }
            }
        }
    }
    return 1;
}

int ds4_gpu_qwen4_moe_mm_mid_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset,
        uint64_t up_offset, uint32_t weight_type, uint32_t n_expert,
        uint32_t n_tokens, uint32_t n_slots, uint32_t n_out, uint32_t in_dim,
        uint32_t ff_dim, uint32_t list_cap) {
    return moe_mm_impl(mid, x, lists, counts, model_map, model_size,
                       gate_offset, up_offset, 0, weight_type, n_expert,
                       n_tokens, n_slots, n_out, in_dim, ff_dim, 0, list_cap, 0);
}

int ds4_gpu_qwen4_moe_mm_down_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens,
        uint32_t n_slots, uint32_t n_out, uint32_t ff_dim, uint32_t out_dim,
        uint32_t list_cap) {
    return moe_mm_impl(part, mid, lists, counts, model_map, model_size,
                       0, 0, down_offset, weight_type, n_expert, n_tokens,
                       n_slots, n_out, ff_dim, ff_dim, out_dim, list_cap, 1);
}

int ds4_gpu_qwen4_hc_mix_rows_tensor(ds4_gpu_tensor *mixed,
                                     const ds4_gpu_tensor *u,
                                     const ds4_gpu_tensor *xn,
                                     uint32_t n_tokens, uint32_t n_embd,
                                     uint32_t n_hc) {
    uint64_t dim=(uint64_t)n_embd*n_hc;
    if (!n_tokens || !n_embd || !n_hc || !tensor_bounds(mixed,0,(uint64_t)n_tokens*n_embd*4) ||
        !tensor_bounds(xn,0,(uint64_t)n_tokens*dim*4) || !tensor_bounds(u,0,(uint64_t)n_tokens*dim*4)) return 0;
    VkHcPush pc={.x=xn->address,.lo=u->address,.out_data=mixed->address,
        .mode=4,.tokens=n_tokens,.embd=n_embd,.hc=n_hc};
    const uint32_t spec[3]={4u,0u,0u};
    bool vec4_ok = ((n_embd & 3u) == 0u) && (((xn->address | u->address | mixed->address) & 15u) == 0u);
    uint32_t gx = vec4_ok ? ((n_embd / 4u + 127u) / 128u) : ((n_embd + 127u) / 128u);
    const ds4_gpu_tensor *rd[] = { u, xn }, *wr[] = { mixed };
    return vk_dispatch_rw("qwen_hc",&pc,sizeof(pc),gx,n_tokens,1,NULL,spec,rd,2,wr,1);
}

int ds4_gpu_directional_steering_project_tensor(ds4_gpu_tensor *x,
        const ds4_gpu_tensor *directions, uint32_t layer, uint32_t width,
        uint32_t rows, float scale) {
    if (!width || !rows || !tensor_bounds(x,0,(uint64_t)width*rows*4) ||
        !tensor_bounds(directions,(uint64_t)layer*width*4,(uint64_t)width*4)) return 0;
    VkUtilPush pc={.out_data=x->address,.a=directions->address+(uint64_t)layer*width*4,
        .mode=6,.dim=width,.rows=rows,.scale=scale};
    return vk_dispatch("qwen_util",&pc,sizeof(pc),rows,1,1);
}

/* Qwen's vision encoder shares dense projections with the language model;
 * only patch assembly, spatial attention, LayerNorm and GELU are distinct. */
typedef struct {
    VkDeviceAddress out_data,a,b,c,d,e;
    uint32_t mode,N,E,H,D,grid_w,activation;
    float eps;
} VkVisionPush;

static int vision_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t wo, uint64_t bo,
        uint32_t N, uint32_t E, float eps) {
    VkVisionPush p={.out_data=out->address,.a=x->address,
        .b=model_address(map,size,wo,(uint64_t)E*4),
        .c=model_address(map,size,bo,(uint64_t)E*4),.mode=1,.N=N,.E=E,.eps=eps};
    return p.b && p.c && vk_dispatch("qwen_vision",&p,sizeof(p),N,1,1);
}
static int vision_add(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t bo,
        uint32_t N, uint32_t E, uint32_t activation) {
    VkVisionPush p={.out_data=out->address,.a=x?x->address:0,
        .b=model_address(map,size,bo,(uint64_t)E*4),.mode=4,.N=N,.E=E,.activation=activation};
    return p.b && vk_dispatch("qwen_vision",&p,sizeof(p),(uint32_t)(((uint64_t)N*E+127)/128 < 65535 ? ((uint64_t)N*E+127)/128 : 65535),
        (uint32_t)(((uint64_t)N*E+128*65535-1)/(128*65535)),1);
}
int ds4_gpu_qwen4_vision_encode(float *out, const float *patches, const float *pos_embed,
        uint32_t N, uint32_t grid_w, const void *map, uint64_t size,
        const ds4_qwen4_vision_weights *w) {
    if (!out || !patches || !pos_embed || !w || !map || !N || N>65535 || g_commands_active) return 0;
    const uint32_t E=w->n_embd, FF=w->n_ff, H=w->n_head, D=H?E/H:0;
    const uint32_t P=w->n_patch, M=w->n_merge, O=w->n_out;
    if (M!=2 || !grid_w || grid_w%M || N%grid_w || (N/grid_w)%M ||
        (D!=64 && D!=72) || H*D!=E || !FF || !O || !P || P>32 || E%32) return 0;
    const uint32_t IP=3*P*P, ME=E*4, merged=N/4;
    uint64_t lengths[]={ (uint64_t)N*IP,(uint64_t)N*E,(uint64_t)N*E,(uint64_t)N*E,
        (uint64_t)N*E,(uint64_t)N*E,(uint64_t)N*3*E,(uint64_t)N*E,(uint64_t)N*E,
        (uint64_t)N*E,(uint64_t)N*E,(uint64_t)N*FF,(uint64_t)merged*ME,(uint64_t)merged*O };
    ds4_gpu_tensor *buf[14]={0}; int ok=1,active=0;
    for (uint32_t i=0;i<14;i++) if (!(buf[i]=ds4_gpu_tensor_alloc(lengths[i]*4))) { ok=0; break; }
    ds4_gpu_tensor *patch=buf[0],*a0=buf[1],*a1=buf[2],*pos=buf[3],*x=buf[4],*tmp=buf[5],
        *qkv=buf[6],*q=buf[7],*k=buf[8],*v=buf[9],*attn=buf[10],*ffn=buf[11],*m0=buf[12],*res=buf[13];
#define VMM(dst,src,off,type,n,cols,rows) ds4_gpu_qwen4_dense_mm_tensor(dst,src,map,size,off,type,n,cols,rows)
#define VNORM(dst,src,wo,bo) vision_norm(dst,src,map,size,wo,bo,N,E,w->eps)
#define VADD(dst,src,bo,n,dim,mode) vision_add(dst,src,map,size,bo,n,dim,mode)
    if (ok) ok=ds4_gpu_tensor_write(patch,0,patches,lengths[0]*4) && ds4_gpu_tensor_write(pos,0,pos_embed,lengths[3]*4);
    if (ok) ok=active=ds4_gpu_begin_commands();
    if (ok) ok=VMM(a0,patch,w->patch_w0,w->patch_type,N,IP,E) && VMM(a1,patch,w->patch_w1,w->patch_type,N,IP,E);
    if (ok) {
        VkVisionPush p={.out_data=x->address,.a=a0->address,.b=a1->address,
            .c=model_address(map,size,w->patch_b,(uint64_t)E*4),.d=pos->address,.N=N,.E=E};
        ok=p.c && vk_dispatch("qwen_vision",&p,sizeof(p),(uint32_t)(((uint64_t)N*E+127)/128 < 65535 ? ((uint64_t)N*E+127)/128 : 65535),
        (uint32_t)(((uint64_t)N*E+128*65535-1)/(128*65535)),1);
    }
    for (uint32_t l=0;ok && l<DS4_QWEN4_VISION_LAYERS;l++) {
        const ds4_qwen4_vision_layer_weights *lw=&w->layer[l];
        ok=VNORM(tmp,x,lw->ln1_w,lw->ln1_b) && VMM(qkv,tmp,lw->qkv_w,lw->qkv_type,N,E,3*E);
        if (!ok) break;
        VkVisionPush p={.out_data=q->address,.a=qkv->address,
            .b=model_address(map,size,lw->qkv_b,(uint64_t)3*E*4),.c=k->address,.d=v->address,
            .mode=2,.N=N,.E=E,.H=H,.D=D,.grid_w=grid_w};
        ok=p.b && vk_dispatch("qwen_vision",&p,sizeof(p),N,1,1);
        p=(VkVisionPush){.out_data=attn->address,.a=q->address,.b=k->address,.c=v->address,.mode=3,.N=N,.E=E,.H=H,.D=D};
        ok=ok && vk_dispatch("qwen_vision",&p,sizeof(p),N,H,1) &&
            VMM(tmp,attn,lw->out_w,lw->out_type,N,E,E) && VADD(x,tmp,lw->out_b,N,E,2) &&
            VNORM(tmp,x,lw->ln2_w,lw->ln2_b) && VMM(ffn,tmp,lw->up_w,lw->up_type,N,E,FF) &&
            VADD(ffn,NULL,lw->up_b,N,FF,0) && VMM(tmp,ffn,lw->down_w,lw->down_type,N,FF,E) &&
            VADD(x,tmp,lw->down_b,N,E,2);
    }
    if (ok) ok=VNORM(tmp,x,w->post_ln_w,w->post_ln_b) && VMM(m0,tmp,w->mm0_w,w->mm0_type,merged,ME,ME) &&
        VADD(m0,NULL,w->mm0_b,merged,ME,1) && VMM(res,m0,w->mm2_w,w->mm2_type,merged,ME,O) && VADD(res,NULL,w->mm2_b,merged,O,2);
    if (active && !ds4_gpu_end_commands()) ok=0;
    if (ok) ok=ds4_gpu_tensor_read(res,0,out,(uint64_t)merged*O*4);
    for (int i=13;i>=0;i--) ds4_gpu_tensor_free(buf[i]);
#undef VMM
#undef VNORM
#undef VADD
    return ok;
}

int ds4_gpu_set_model_map_spans(const void *map, uint64_t size,
        const uint64_t *offsets, const uint64_t *sizes, uint32_t count, uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!map || !count || !offsets || !sizes || !vulkan_init()) return 0;
    VkModelSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return 0;
    uint64_t total=0;
    for (uint32_t i=0;i<count;i++) {
        if (!sizes[i] || offsets[i]>size || sizes[i]>size-offsets[i] || sizes[i]>UINT64_MAX-total-DS4_VK_ALIGN) { free(spans); return 0; }
        spans[i]=(VkModelSpan){offsets[i],sizes[i],total};
        total+=align_up(sizes[i],DS4_VK_ALIGN);
    }
    uint8_t *dst=ds4_gpu_model_map_alloc(total);
    if (!dst) { free(spans); return 0; }
    if (!model_upload(dst, map, spans, count)) {
        ds4_gpu_model_map_free(dst);
        free(spans);
        return 0;
    }
    VkModelMap *m=&g_model_maps[g_model_map_count-1];
    m->spans=spans; m->span_count=count; m->host=(void *)map; m->size=size;
    g_model_map_host=map; g_model_map_size=size; g_model_map_addr=m->address;
    g_model_map_flat=0;
    fprintf(stderr,"ds4 vulkan: loaded %.2f GiB static weights; routed experts stay on SSD\n",total/1073741824.0);
    return 1;
}

/* Parallel SSD reader pool + O(1) hash/LRU cache + wave-batched GPU dispatch.
 * Cache entries own coherent buffers, never mmap views of expert weights.
 * Up to DS4_VK_STREAM_READERS threads issue concurrent preads across a wave of
 * missing experts while the GPU executes cached hits or the preceding wave. */
typedef struct {
    ds4_gpu_tensor *data;
    uint64_t offsets[3], bytes[3], packed[3], gpu_epoch;
    uint32_t expert;
    int32_t hash_next, lru_prev, lru_next;
    int valid, pinned, in_hash;
} VkExpert;

static struct {
    int enabled, fd, cold, running, stop;
    uint32_t capacity, count, hash_mask;
    uint64_t slot_bytes, hits, misses, read_bytes;
    VkExpert *entries;
    int32_t *hash_head;
    int32_t lru_head, lru_tail;
    /* Persistent reader pool state */
    pthread_t threads[DS4_VK_STREAM_READERS];
    uint32_t n_threads;
    pthread_mutex_t mutex;
    pthread_cond_t start_cv, done_cv;
    uint64_t job_gen;
    VkExpert *jobs[DS4_VK_STREAM_WAVE];
    uint8_t job_fail[DS4_VK_STREAM_WAVE];
    uint32_t job_count, next_task, active_workers, pending;
} g_stream;

static uint32_t stream_hash_bucket(uint64_t off0, uint32_t expert) {
    uint64_t h = (off0 * 11400714819323198485ull) ^ ((uint64_t)expert * 2654435761ull);
    h ^= h >> 32;
    return (uint32_t)h & g_stream.hash_mask;
}

static void stream_hash_insert(uint32_t idx) {
    VkExpert *e = &g_stream.entries[idx];
    if (e->in_hash) return;
    uint32_t b = stream_hash_bucket(e->offsets[0], e->expert);
    e->hash_next = g_stream.hash_head[b];
    g_stream.hash_head[b] = (int32_t)idx;
    e->in_hash = 1;
}

static void stream_hash_remove(uint32_t idx) {
    VkExpert *e = &g_stream.entries[idx];
    if (!e->in_hash) return;
    uint32_t b = stream_hash_bucket(e->offsets[0], e->expert);
    int32_t *link = &g_stream.hash_head[b];
    while (*link >= 0) {
        if ((uint32_t)*link == idx) {
            *link = e->hash_next;
            break;
        }
        link = &g_stream.entries[*link].hash_next;
    }
    e->hash_next = -1;
    e->in_hash = 0;
}

static void stream_lru_unlink(uint32_t idx) {
    VkExpert *e = &g_stream.entries[idx];
    if (e->lru_prev >= 0) g_stream.entries[e->lru_prev].lru_next = e->lru_next;
    else if (g_stream.lru_head == (int32_t)idx) g_stream.lru_head = e->lru_next;
    if (e->lru_next >= 0) g_stream.entries[e->lru_next].lru_prev = e->lru_prev;
    else if (g_stream.lru_tail == (int32_t)idx) g_stream.lru_tail = e->lru_prev;
    e->lru_prev = e->lru_next = -1;
}

static void stream_lru_push_front(uint32_t idx) {
    VkExpert *e = &g_stream.entries[idx];
    e->lru_prev = -1;
    e->lru_next = g_stream.lru_head;
    if (g_stream.lru_head >= 0) g_stream.entries[g_stream.lru_head].lru_prev = (int32_t)idx;
    else g_stream.lru_tail = (int32_t)idx;
    g_stream.lru_head = (int32_t)idx;
}

static void stream_lru_touch(uint32_t idx) {
    if (g_stream.lru_head == (int32_t)idx) return;
    stream_lru_unlink(idx);
    stream_lru_push_front(idx);
}

static VkExpert *stream_lookup(const uint64_t offsets[3], const uint64_t bytes[3], uint32_t id) {
    uint32_t b = stream_hash_bucket(offsets[0], id);
    for (int32_t i = g_stream.hash_head[b]; i >= 0; i = g_stream.entries[i].hash_next) {
        VkExpert *p = &g_stream.entries[i];
        if (p->valid && p->expert == id &&
            !memcmp(p->offsets, offsets, sizeof(p->offsets)) &&
            !memcmp(p->bytes, bytes, sizeof(p->bytes))) {
            stream_lru_touch((uint32_t)i);
            g_stream.hits++;
            return p;
        }
    }
    return NULL;
}

static void *expert_worker(void *unused) {
    (void)unused;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_stream.mutex);
    for (;;) {
        while (!g_stream.stop && g_stream.job_gen == seen)
            pthread_cond_wait(&g_stream.start_cv, &g_stream.mutex);
        if (g_stream.stop) break;
        seen = g_stream.job_gen;
        uint32_t total_tasks = g_stream.job_count * 3u;
        for (;;) {
            uint32_t task = g_stream.next_task;
            if (task >= total_tasks) break;
            g_stream.next_task = task + 1u;
            uint32_t j = task / 3u, part = task % 3u;
            VkExpert *e = g_stream.jobs[j];
            int fd = g_stream.fd;
            uint8_t *dst = e->data->slab->map + e->data->offset + e->packed[part];
            uint64_t off = e->offsets[part] + (uint64_t)e->expert * e->bytes[part];
            uint64_t len = e->bytes[part];
            pthread_mutex_unlock(&g_stream.mutex);
            int ok = model_read(fd, dst, off, len);
            pthread_mutex_lock(&g_stream.mutex);
            if (!ok) g_stream.job_fail[j] = 1;
        }
        if (--g_stream.active_workers == 0) {
            g_stream.pending = 0;
            pthread_cond_broadcast(&g_stream.done_cv);
        }
    }
    pthread_mutex_unlock(&g_stream.mutex);
    return NULL;
}

static int expert_wait_batch(void) {
    pthread_mutex_lock(&g_stream.mutex);
    while (g_stream.pending) pthread_cond_wait(&g_stream.done_cv, &g_stream.mutex);
    uint32_t n = g_stream.job_count;
    int all_ok = 1;
    for (uint32_t j = 0; j < n; j++) {
        VkExpert *e = g_stream.jobs[j];
        if (!g_stream.job_fail[j]) {
            e->valid = 1;
            stream_hash_insert((uint32_t)(e - g_stream.entries));
        } else {
            e->valid = 0;
            all_ok = 0;
        }
    }
    g_stream.job_count = 0;
    pthread_mutex_unlock(&g_stream.mutex);
    return all_ok;
}

static void expert_cache_cleanup(void) {
    if (g_stream.running) {
        expert_wait_batch();
        pthread_mutex_lock(&g_stream.mutex);
        g_stream.stop = 1;
        pthread_cond_broadcast(&g_stream.start_cv);
        pthread_mutex_unlock(&g_stream.mutex);
        for (uint32_t i = 0; i < g_stream.n_threads; i++)
            pthread_join(g_stream.threads[i], NULL);
        pthread_cond_destroy(&g_stream.start_cv);
        pthread_cond_destroy(&g_stream.done_cv);
        pthread_mutex_destroy(&g_stream.mutex);
    }
    for (uint32_t i = 0; i < g_stream.count; i++) ds4_gpu_tensor_free(g_stream.entries[i].data);
    free(g_stream.entries);
    free(g_stream.hash_head);
    if (g_stream.enabled) fprintf(stderr,"ds4 vulkan: expert cache hits=%llu misses=%llu SSD reads=%.2f GiB\n",
        (unsigned long long)g_stream.hits,(unsigned long long)g_stream.misses,g_stream.read_bytes/1073741824.0);
    memset(&g_stream,0,sizeof(g_stream));
}

int ds4_vulkan_streaming_configure(int fd, uint64_t budget, uint64_t slot_bytes, uint32_t max_experts, int cold) {
    expert_cache_cleanup();
    if (fd<0 || !slot_bytes || budget<slot_bytes || !max_experts) return 0;
    uint64_t slots=budget/slot_bytes;
    if (slots>max_experts) slots=max_experts;
    uint32_t hsz = 16u;
    while (hsz < slots * 2u && hsz < (1u << 20)) hsz <<= 1u;
    g_stream.entries=calloc((size_t)slots,sizeof(*g_stream.entries));
    g_stream.hash_head=malloc((size_t)hsz*sizeof(*g_stream.hash_head));
    if (!g_stream.entries || !g_stream.hash_head) { expert_cache_cleanup(); return 0; }
    for (uint32_t i=0;i<hsz;i++) g_stream.hash_head[i]=-1;
    for (uint32_t i=0;i<(uint32_t)slots;i++) {
        g_stream.entries[i].hash_next = -1;
        g_stream.entries[i].lru_prev = -1;
        g_stream.entries[i].lru_next = -1;
    }
    g_stream.hash_mask = hsz - 1u;
    g_stream.lru_head = g_stream.lru_tail = -1;
    g_stream.fd=fd; g_stream.slot_bytes=slot_bytes; g_stream.capacity=(uint32_t)slots; g_stream.cold=cold;
    if (pthread_mutex_init(&g_stream.mutex,NULL)) { expert_cache_cleanup(); return 0; }
    if (pthread_cond_init(&g_stream.start_cv,NULL)) { pthread_mutex_destroy(&g_stream.mutex); expert_cache_cleanup(); return 0; }
    if (pthread_cond_init(&g_stream.done_cv,NULL)) { pthread_cond_destroy(&g_stream.start_cv); pthread_mutex_destroy(&g_stream.mutex); expert_cache_cleanup(); return 0; }
    for (uint32_t i=0;i<DS4_VK_STREAM_READERS;i++) {
        if (pthread_create(&g_stream.threads[i],NULL,expert_worker,NULL) != 0) break;
        g_stream.n_threads++;
    }
    if (!g_stream.n_threads) {
        pthread_cond_destroy(&g_stream.done_cv); pthread_cond_destroy(&g_stream.start_cv);
        pthread_mutex_destroy(&g_stream.mutex); expert_cache_cleanup(); return 0;
    }
    g_stream.running=1; g_stream.enabled=1;
    fprintf(stderr,"ds4 vulkan: SSD expert cache up to %u experts / %.2f GiB%s\n",g_stream.capacity,
        g_stream.capacity*slot_bytes/1073741824.0,cold?" (cold start, no preload)":"");
    return 1;
}
int ds4_vulkan_streaming_enabled(void) { return g_stream.enabled; }

/* A streamed projection uses the resident tile shape and accumulation order.
 * The weights cover one expert, so its token list can be dispatched directly. */
static int vk_moe_stream_projection(VkMoePush *pc, uint32_t count, int no_barrier) {
    const uint32_t spec[] = { pc->weight_type, pc->down, pc->shared_type };
    if (pc->grouped == 4 && vk_moe_uses_matrix(pc->in_dim, pc->down, pc->weight_type, VK_REPACK_NONE)) {
        if (pc->weight_type == 12u && (pc->in_dim % 256u) == 0u && (pc->x & 15u) == 0u &&
            ((pc->gate | (pc->down ? 0ul : pc->up) | pc->row_bytes) & 15u) == 0u) {
            const char *shader = pc->down ? "qwen_moe_mm_down_q4k" : "qwen_moe_mm_mid_q4k";
            return vk_dispatch_core(shader, pc, sizeof(*pc), (pc->out_dim + 63u) / 64u, (count + 31u) / 32u, 1,
                                    NULL, NULL, NULL, 0, NULL, 0, no_barrier);
        }
        const char *shader = pc->down ? "qwen_moe_mm_down" : "qwen_moe_mm_mid";
        return vk_dispatch_core(shader, pc, sizeof(*pc), (pc->out_dim + 63u) / 64u, (count + 31u) / 32u, 1,
                                NULL, spec, NULL, 0, NULL, 0, no_barrier);
    }
    return vk_dispatch_core("qwen_moe_tiles", pc, sizeof(*pc), pc->out_dim, (count + 7u) / 8u, 1,
                            NULL, spec, NULL, 0, NULL, 0, no_barrier);
}

/* Allocate or evict an unpinned cache slot for a missing expert.
 * Waits for the GPU only if an evicted slot is still referenced in flight. */
static VkExpert *stream_alloc_slot(const uint64_t offsets[3], const uint64_t bytes[3], uint32_t id) {
    uint64_t packed[3], total = 0;
    for (int i = 0; i < 3; i++) { packed[i] = total; total += align_up(bytes[i], DS4_VK_ALIGN); }
    if (total > g_stream.slot_bytes) return NULL;
    VkExpert *e = NULL;
    uint32_t idx = 0;
    if (g_stream.count < g_stream.capacity) {
        idx = g_stream.count;
        e = &g_stream.entries[idx];
        e->data = ds4_gpu_tensor_alloc(g_stream.slot_bytes);
        if (!e->data) return NULL;
        g_stream.count++;
        stream_lru_push_front(idx);
    } else {
        for (int32_t cur = g_stream.lru_tail; cur >= 0; cur = g_stream.entries[cur].lru_prev) {
            if (!g_stream.entries[cur].pinned) { idx = (uint32_t)cur; e = &g_stream.entries[cur]; break; }
        }
        if (!e) return NULL;
        if (e->gpu_epoch > g_vk.completed_epoch) {
            if (!vk_submit_pending()) return NULL;
        }
        stream_hash_remove(idx);
        stream_lru_touch(idx);
    }
    memcpy(e->offsets, offsets, sizeof(e->offsets));
    memcpy(e->bytes, bytes, sizeof(e->bytes));
    memcpy(e->packed, packed, sizeof(e->packed));
    e->expert = id;
    e->valid = 0;
    e->gpu_epoch = 0;
    g_stream.misses++;
    g_stream.read_bytes += bytes[0] + bytes[1] + bytes[2];
    return e;
}

static int stream_start_batch(VkExpert **batch, uint32_t count) {
    if (!count) return 1;
    pthread_mutex_lock(&g_stream.mutex);
    for (uint32_t i = 0; i < count; i++) {
        g_stream.jobs[i] = batch[i];
        g_stream.job_fail[i] = 0;
    }
    g_stream.job_count = count;
    g_stream.next_task = 0;
    g_stream.active_workers = g_stream.n_threads;
    g_stream.pending = 1;
    g_stream.job_gen++;
    pthread_cond_broadcast(&g_stream.start_cv);
    pthread_mutex_unlock(&g_stream.mutex);
    return 1;
}

static int stream_dispatch_wave(VkExpert *const *wave, const uint32_t *wave_counts, uint32_t wn,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *part, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        uint64_t rb, uint64_t drb, uint32_t gt, uint32_t dt, uint32_t NE, uint32_t T,
        uint32_t NS, uint32_t E, uint32_t FF, uint32_t cap) {
    if (!wn) return 1;
    VkMoePush base = {
        .x = x->address, .y = mid->address, .in_dim = E, .out_dim = FF,
        .row_bytes = (uint32_t)rb, .weight_type = gt, .shared_type = UINT32_MAX,
        .n_slots = NS, .n_out = NS, .grouped = T > 8 ? 4 : 3, .list_cap = cap,
        .n_expert = NE, .lists = lists->address, .counts = counts->address, .tokens = T
    };
    if (gt == 16 || dt == 16) {
        if (!vk_ensure_iq2_tables()) return 0;
        base.grid = g_iq2_tables->address;
        base.signs = base.grid + sizeof(ds4_iq2_grid);
    }
    /* All experts in the wave write disjoint (token, slot) rows of mid, then
     * disjoint rows of part: only two barriers are needed for the entire wave. */
    if (!vk_begin_pending()) return 0;
    if (g_vk.dirty_all || g_vk.n_dirty || g_vk.n_read) vk_compute_barrier(false, false, false);
    for (uint32_t i = 0; i < wn; i++) {
        VkExpert *e = wave[i];
        VkMoePush pc = base;
        pc.gate = e->data->address + e->packed[0];
        pc.up = e->data->address + e->packed[1];
        pc.expert = e->expert;
        if (!vk_moe_stream_projection(&pc, wave_counts[i], 1)) return 0;
        e->gpu_epoch = g_vk.submit_epoch + 1u;
    }
    if (g_vk.recording) vk_compute_barrier(false, false, false);
    for (uint32_t i = 0; i < wn; i++) {
        VkExpert *e = wave[i];
        VkMoePush pc = base;
        pc.gate = e->data->address + e->packed[2];
        pc.up = 0;
        pc.x = mid->address;
        pc.y = part->address;
        pc.in_dim = FF;
        pc.out_dim = E;
        pc.row_bytes = (uint32_t)drb;
        pc.weight_type = dt;
        pc.down = 1;
        pc.expert = e->expert;
        if (!vk_moe_stream_projection(&pc, wave_counts[i], 1)) return 0;
        e->gpu_epoch = g_vk.submit_epoch + 1u;
    }
    g_vk.dirty_all = 1;
    return 1;
}

int ds4_vulkan_qwen4_stream_moe(ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *map, uint64_t size, uint64_t go, uint64_t uo, uint64_t dw,
        uint32_t gt, uint32_t dt, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t E, uint32_t FF, uint32_t cap) {
    if (!g_stream.enabled || map!=g_model_map_host || size>g_model_map_size ||
        !vk_moe_type(gt) || !vk_moe_type(dt) || !NE || !NS || NS>NE || !T || cap<T ||
        !tensor_bounds(lists,0,(uint64_t)NE*cap*4) || !tensor_bounds(counts,0,(uint64_t)NE*4) ||
        !tensor_bounds(x,0,(uint64_t)T*E*4) || !tensor_bounds(mid,0,(uint64_t)T*NS*FF*4) ||
        !tensor_bounds(part,0,(uint64_t)T*NS*E*4)) return 0;
    uint64_t offsets[3]={go,uo,dw}, rb=type_row_bytes(gt,E), drb=type_row_bytes(dt,moe_down_cols(dt,FF));
    uint64_t bytes[3]={rb*FF,rb*FF,drb*E};
    for (int i=0;i<3;i++) if (!bytes[i] || offsets[i]>size || bytes[i]>((size-offsets[i])/NE)) return 0;
    const int32_t *cnt=(const int32_t *)tensor_host_const(counts);
    VkExpert **hits = malloc((size_t)NE * sizeof(*hits));
    uint32_t *hit_cnts = malloc((size_t)NE * sizeof(*hit_cnts));
    uint32_t *miss_ids = malloc((size_t)NE * sizeof(*miss_ids));
    uint32_t *miss_cnts = malloc((size_t)NE * sizeof(*miss_cnts));
    if (!hits || !hit_cnts || !miss_ids || !miss_cnts) {
        free(hits); free(hit_cnts); free(miss_ids); free(miss_cnts);
        return 0;
    }
    uint32_t n_hits = 0, n_miss = 0;
    for (uint32_t i = 0; i < NE; i++) {
        if (cnt[i] < 0 || (uint32_t)cnt[i] > cap) {
            free(hits); free(hit_cnts); free(miss_ids); free(miss_cnts);
            return 0;
        }
        if (!cnt[i]) continue;
        VkExpert *e = stream_lookup(offsets, bytes, i);
        if (e) { hits[n_hits] = e; hit_cnts[n_hits] = (uint32_t)cnt[i]; n_hits++; }
        else { miss_ids[n_miss] = i; miss_cnts[n_miss] = (uint32_t)cnt[i]; n_miss++; }
    }

    int ok = 1;
    uint32_t max_wave = g_stream.capacity >= 2u ? (g_stream.capacity / 2u) : 1u;
    if (max_wave > DS4_VK_STREAM_WAVE) max_wave = DS4_VK_STREAM_WAVE;

    VkExpert *cur_wave[DS4_VK_STREAM_WAVE];
    uint32_t cur_cnts[DS4_VK_STREAM_WAVE];
    uint32_t cur_n = 0, m_pos = 0;

    /* Run cached hits first. If spare slots exist, start the first wave of
     * missing SSD reads in parallel on the reader pool before GPU execution. */
    if (n_hits > 0) {
        uint32_t spare = g_stream.capacity > n_hits ? g_stream.capacity - n_hits : 0u;
        if (n_miss > 0 && spare > 0) {
            for (uint32_t i = 0; i < n_hits; i++) hits[i]->pinned = 1;
            uint32_t w0 = n_miss < max_wave ? n_miss : max_wave;
            if (w0 > spare) w0 = spare;
            for (uint32_t j = 0; j < w0; j++) {
                cur_wave[j] = stream_alloc_slot(offsets, bytes, miss_ids[j]);
                cur_cnts[j] = miss_cnts[j];
                if (!cur_wave[j]) { ok = 0; break; }
            }
            if (ok) {
                cur_n = w0;
                m_pos = w0;
                stream_start_batch(cur_wave, cur_n);
            }
        }
        if (ok) {
            ok = stream_dispatch_wave(hits, hit_cnts, n_hits, mid, part, x, lists, counts,
                                      rb, drb, gt, dt, NE, T, NS, E, FF, cap);
            if (ok && n_miss > 0) {
                ok = (spare > 0 ? vk_submit_async() : vk_submit_pending()) && ok;
            }
        }
        for (uint32_t i = 0; i < n_hits; i++) hits[i]->pinned = 0;
    }

    if (ok && n_miss > 0 && cur_n == 0) {
        uint32_t w0 = n_miss < max_wave ? n_miss : max_wave;
        for (uint32_t j = 0; j < w0; j++) {
            cur_wave[j] = stream_alloc_slot(offsets, bytes, miss_ids[j]);
            cur_cnts[j] = miss_cnts[j];
            if (!cur_wave[j]) { ok = 0; break; }
        }
        if (ok) {
            cur_n = w0;
            m_pos = w0;
            stream_start_batch(cur_wave, cur_n);
        }
    }

    while (cur_n > 0) {
        int read_ok = expert_wait_batch();
        if (!ok || !read_ok) { ok = 0; break; }
        for (uint32_t j = 0; j < cur_n; j++) cur_wave[j]->pinned = 1;
        ok = stream_dispatch_wave(cur_wave, cur_cnts, cur_n, mid, part, x, lists, counts,
                                  rb, drb, gt, dt, NE, T, NS, E, FF, cap);

        VkExpert *nxt_wave[DS4_VK_STREAM_WAVE];
        uint32_t nxt_cnts[DS4_VK_STREAM_WAVE];
        uint32_t nxt_n = 0;
        if (ok && m_pos < n_miss) {
            uint32_t spare = g_stream.capacity > cur_n ? g_stream.capacity - cur_n : 0u;
            if (spare > 0) {
                /* Submit current wave asynchronously, then overlap next wave's SSD reads. */
                ok = vk_submit_async();
                uint32_t wn = (n_miss - m_pos) < max_wave ? (n_miss - m_pos) : max_wave;
                if (wn > spare) wn = spare;
                for (uint32_t j = 0; ok && j < wn; j++) {
                    nxt_wave[j] = stream_alloc_slot(offsets, bytes, miss_ids[m_pos + j]);
                    nxt_cnts[j] = miss_cnts[m_pos + j];
                    if (!nxt_wave[j]) ok = 0;
                }
                if (ok) {
                    nxt_n = wn;
                    m_pos += wn;
                    stream_start_batch(nxt_wave, nxt_n);
                }
            } else {
                /* Single-slot cache: drain GPU before reusing the only slot. */
                ok = vk_submit_pending();
                for (uint32_t j = 0; j < cur_n; j++) cur_wave[j]->pinned = 0;
                if (ok) {
                    nxt_wave[0] = stream_alloc_slot(offsets, bytes, miss_ids[m_pos]);
                    nxt_cnts[0] = miss_cnts[m_pos];
                    if (!nxt_wave[0]) ok = 0;
                    else { nxt_n = 1; m_pos++; stream_start_batch(nxt_wave, 1); }
                }
                cur_n = 0;
            }
        }
        for (uint32_t j = 0; j < cur_n; j++) cur_wave[j]->pinned = 0;
        for (uint32_t j = 0; j < nxt_n; j++) { cur_wave[j] = nxt_wave[j]; cur_cnts[j] = nxt_cnts[j]; }
        cur_n = nxt_n;
    }

    if (g_stream.running && g_stream.pending) (void)expert_wait_batch();
    free(hits); free(hit_cnts); free(miss_ids); free(miss_cnts);
    return ok;
}

int ds4_vulkan_streaming_seed(uint64_t go, uint64_t uo, uint64_t dw,
        uint64_t gate_bytes, uint64_t down_bytes, uint32_t expert) {
    if (!g_stream.enabled || g_stream.cold || g_stream.count>=g_stream.capacity) return 1;
    uint64_t offsets[3]={go,uo,dw},bytes[3]={gate_bytes,gate_bytes,down_bytes};
    if (stream_lookup(offsets, bytes, expert)) return 1;
    VkExpert *entry = stream_alloc_slot(offsets, bytes, expert);
    if (!entry) return 0;
    stream_start_batch(&entry, 1);
    return expert_wait_batch() && entry->valid;
}
