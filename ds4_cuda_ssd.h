#ifndef DS4_CUDA_SSD_H
#define DS4_CUDA_SSD_H

#include "ds4_ssd_ram.h"

#ifdef __cplusplus
extern "C" {
#endif
/* CUDA borrows the engine's RAM cache only while its model is open. */
bool ds4_cuda_ram_supported(void);
void ds4_cuda_ram_register(ds4_ram_cache *cache);
void ds4_cuda_ram_unregister(ds4_ram_cache *cache);
void ds4_cuda_set_ram_cache(ds4_ram_cache *cache);
#ifdef __cplusplus
}
#endif

#endif
