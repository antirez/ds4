/* GPU cost of dependent compute launches with/without barriers.
 * usage: chain spv n_elems launches barrier(0|1) reps */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now_us(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
#define CK(x) do { VkResult r_=(x); if (r_) { fprintf(stderr,"%s -> %d\n",#x,r_); exit(1); } } while(0)
static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u<<i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    exit(2);
}
int main(int argc, char **argv) {
    const char *spv = argv[1]; uint32_t n = atoi(argv[2]), K = atoi(argv[3]), bar = atoi(argv[4]), reps = argc > 5 ? atoi(argv[5]) : 5;
    FILE *f = fopen(spv, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) return 3; fclose(f);
    VkApplicationInfo ai = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
    VkInstance inst; CK(vkCreateInstance(&ii, NULL, &inst));
    uint32_t pc = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &pc, &pd);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueCount=1,.pQueuePriorities=&prio};
    VkPhysicalDeviceVulkan12Features f12 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,.bufferDeviceAddress=VK_TRUE};
    VkPhysicalDeviceVulkan13Features f13 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,.synchronization2=VK_TRUE,.pNext=&f12};
    VkPhysicalDeviceFeatures2 f2 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&f13};
    f2.features.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo di = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&f2,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi};
    VkDevice dev; CK(vkCreateDevice(pd, &di, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);
    VkBuffer buf[2]; VkDeviceMemory mem[2]; VkDeviceAddress addr[2]; uint32_t *map[2];
    for (int b = 0; b < 2; b++) {
        VkBufferCreateInfo bi = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=(VkDeviceSize)n*4,
            .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
        CK(vkCreateBuffer(dev, &bi, NULL, &buf[b]));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf[b], &mr);
        VkMemoryAllocateFlagsInfo fi = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
        VkMemoryAllocateInfo mai = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.pNext=&fi,.allocationSize=mr.size,
            .memoryTypeIndex=find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        CK(vkAllocateMemory(dev, &mai, NULL, &mem[b])); CK(vkBindBufferMemory(dev, buf[b], mem[b], 0));
        VkBufferDeviceAddressInfo bda = {.sType=VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,.buffer=buf[b]};
        addr[b] = vkGetBufferDeviceAddress(dev, &bda);
        CK(vkMapMemory(dev, mem[b], 0, VK_WHOLE_SIZE, 0, (void **)&map[b]));
    }
    VkShaderModuleCreateInfo si = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=sz,.pCode=code};
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, NULL, &sm));
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
    VkPipelineLayoutCreateInfo li = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.pushConstantRangeCount=1,.pPushConstantRanges=&pr};
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &li, NULL, &pl));
    VkComputePipelineCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm,.pName="main"},.layout=pl};
    VkPipeline p; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
    VkQueryPoolCreateInfo qpi = {.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,.queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2};
    VkQueryPool qp; CK(vkCreateQueryPool(dev, &qpi, NULL, &qp));
    VkCommandPoolCreateInfo cpi = {.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
    VkCommandBufferAllocateInfo cai = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.commandBufferCount=1};
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci = {.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));
    double best = 1e30; int bad_total = 0;
    for (uint32_t r = 0; r < reps; r++) {
        memset(map[0], 0, (size_t)n*4); memset(map[1], 0, (size_t)n*4);
        VkCommandBufferBeginInfo bgi = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        CK(vkBeginCommandBuffer(cb, &bgi));
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        for (uint32_t k = 0; k < K; k++) {
            struct { VkDeviceAddress s, d; uint32_t n, step; } pcv = { addr[k&1], addr[(k&1)^1], n, k };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcv), &pcv);
            vkCmdDispatch(cb, (n + 255) / 256, 1, 1);
            if (bar) {
                VkMemoryBarrier2 mb = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,.srcAccessMask=VK_ACCESS_2_SHADER_WRITE_BIT,
                    .dstStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,.dstAccessMask=VK_ACCESS_2_SHADER_READ_BIT|VK_ACCESS_2_SHADER_WRITE_BIT};
                VkDependencyInfo dep = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.memoryBarrierCount=1,.pMemoryBarriers=&mb};
                vkCmdPipelineBarrier2(cb, &dep);
            }
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo sub = {.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cb};
        double t0 = now_us();
        CK(vkQueueSubmit(q, 1, &sub, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); vkResetFences(dev, 1, &fence);
        double us = now_us() - t0;
        if (r > 0 && us < best) best = us;
        uint32_t *res = map[K&1]; int bad = 0;
        for (uint32_t i = 0; i < n; i++) if (res[i] != K) bad++;
        if (bar) bad_total += bad;
    }
    printf("n=%u launches=%u barrier=%u: %.3f us total, %.3f us/launch, bad=%d\n", n, K, bar, best, best / K, bad_total);
    return bad_total ? 4 : 0;
}
