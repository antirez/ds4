/* Image dependent-chain test for compute barriers.
 * usage: imgchain imgchain.spv n launches mode(0=texture fetch,1=image load) reps
 * Two R32_UINT images in GENERAL layout ping-pong; every texel must equal the
 * number of launches at the end. Prints time per launch and the bad count. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CK(x) do { VkResult r_=(x); if (r_) { fprintf(stderr,"%s -> %d\n",#x,r_); exit(1); } } while(0)
static double now_us(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
static VkPhysicalDevice pd; static VkDevice dev;
static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u<<i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    exit(2);
}
static VkDeviceMemory alloc_for(VkMemoryRequirements mr, VkMemoryPropertyFlags want) {
    VkMemoryAllocateInfo mai = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=mr.size,.memoryTypeIndex=find_mem(mr.memoryTypeBits, want)};
    VkDeviceMemory m; CK(vkAllocateMemory(dev, &mai, NULL, &m)); return m;
}
int main(int argc, char **argv) {
    const char *spv = argv[1]; uint32_t n = atoi(argv[2]), K = atoi(argv[3]), mode = atoi(argv[4]), reps = argc > 5 ? atoi(argv[5]) : 4;
    FILE *f = fopen(spv, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) return 3; fclose(f);
    VkApplicationInfo ai = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
    VkInstance inst; CK(vkCreateInstance(&ii, NULL, &inst));
    uint32_t pc = 1; vkEnumeratePhysicalDevices(inst, &pc, &pd);
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueCount=1,.pQueuePriorities=&prio};
    VkPhysicalDeviceVulkan13Features f13 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,.synchronization2=VK_TRUE};
    VkDeviceCreateInfo di = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&f13,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi};
    CK(vkCreateDevice(pd, &di, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    VkImage img[2]; VkImageView view[2]; VkDeviceMemory imem[2];
    for (int i = 0; i < 2; i++) {
        VkImageCreateInfo ici = {.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,.format=VK_FORMAT_R32_UINT,
            .extent={n,n,1},.mipLevels=1,.arrayLayers=1,.samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_OPTIMAL,
            .usage=VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .initialLayout=VK_IMAGE_LAYOUT_UNDEFINED};
        CK(vkCreateImage(dev, &ici, NULL, &img[i]));
        VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, img[i], &mr);
        imem[i] = alloc_for(mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); CK(vkBindImageMemory(dev, img[i], imem[i], 0));
        VkImageViewCreateInfo vci = {.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=img[i],.viewType=VK_IMAGE_VIEW_TYPE_2D,
            .format=VK_FORMAT_R32_UINT,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
        CK(vkCreateImageView(dev, &vci, NULL, &view[i]));
    }
    VkBufferCreateInfo bci = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=(VkDeviceSize)n*n*4,.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer rb; CK(vkCreateBuffer(dev, &bci, NULL, &rb));
    VkMemoryRequirements bmr; vkGetBufferMemoryRequirements(dev, rb, &bmr);
    VkDeviceMemory rbm = alloc_for(bmr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CK(vkBindBufferMemory(dev, rb, rbm, 0)); uint32_t *map; CK(vkMapMemory(dev, rbm, 0, VK_WHOLE_SIZE, 0, (void **)&map));

    VkSamplerCreateInfo sci = {.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,.magFilter=VK_FILTER_NEAREST,.minFilter=VK_FILTER_NEAREST,
        .addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkSampler smp; CK(vkCreateSampler(dev, &sci, NULL, &smp));
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dli = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=3,.pBindings=b};
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo dpi = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=2,.poolSizeCount=2,.pPoolSizes=ps};
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetLayout dsls[2] = {dsl, dsl}; VkDescriptorSet ds[2];
    VkDescriptorSetAllocateInfo dsa = {.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=dp,.descriptorSetCount=2,.pSetLayouts=dsls};
    CK(vkAllocateDescriptorSets(dev, &dsa, ds));
    for (int s = 0; s < 2; s++) { /* set s reads img[s], writes img[s^1] */
        VkDescriptorImageInfo dst = {VK_NULL_HANDLE, view[s^1], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo tex = {smp, view[s], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo src = {VK_NULL_HANDLE, view[s], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[3] = {
            {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds[s],.dstBinding=0,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,.pImageInfo=&dst},
            {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds[s],.dstBinding=1,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.pImageInfo=&tex},
            {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds[s],.dstBinding=2,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,.pImageInfo=&src}};
        vkUpdateDescriptorSets(dev, 3, w, 0, NULL);
    }
    VkShaderModuleCreateInfo si = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=sz,.pCode=code};
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, NULL, &sm));
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
    VkPipelineLayoutCreateInfo li = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl,.pushConstantRangeCount=1,.pPushConstantRanges=&pr};
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &li, NULL, &pl));
    VkComputePipelineCreateInfo cpi = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm,.pName="main"},.layout=pl};
    VkPipeline p; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &p));
    VkCommandPoolCreateInfo cpoi = {.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpoi, NULL, &cp));
    VkCommandBufferAllocateInfo cai = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cp,.commandBufferCount=1};
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci = {.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));

    double best = 1e30; long bad_total = 0;
    for (uint32_t r = 0; r < reps; r++) {
        VkCommandBufferBeginInfo bgi = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        CK(vkBeginCommandBuffer(cb, &bgi));
        VkImageMemoryBarrier2 ib[2];
        for (int i = 0; i < 2; i++)
            ib[i] = (VkImageMemoryBarrier2){.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask=VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,.srcAccessMask=VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask=VK_PIPELINE_STAGE_2_CLEAR_BIT,.dstAccessMask=VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout=VK_IMAGE_LAYOUT_UNDEFINED,.newLayout=VK_IMAGE_LAYOUT_GENERAL,.image=img[i],
                .subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1},
                .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED};
        VkDependencyInfo dep0 = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.imageMemoryBarrierCount=2,.pImageMemoryBarriers=ib};
        vkCmdPipelineBarrier2(cb, &dep0);
        VkClearColorValue zero = {0};
        VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
        vkCmdClearColorImage(cb, img[0], VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        vkCmdClearColorImage(cb, img[1], VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        VkMemoryBarrier2 mb0 = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask=VK_PIPELINE_STAGE_2_CLEAR_BIT,.srcAccessMask=VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,.dstAccessMask=VK_ACCESS_2_SHADER_READ_BIT|VK_ACCESS_2_SHADER_WRITE_BIT};
        VkDependencyInfo dep1 = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.memoryBarrierCount=1,.pMemoryBarriers=&mb0};
        vkCmdPipelineBarrier2(cb, &dep1);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        for (uint32_t k = 0; k < K; k++) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[k&1], 0, NULL);
            uint32_t pcv[3] = { n, k, mode };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcv), pcv);
            vkCmdDispatch(cb, (n + 15) / 16, (n + 15) / 16, 1);
            /* The dependency the light barrier must still honour: storage
             * image write -> sampled / storage read in the next launch. */
            VkMemoryBarrier2 mb = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,.srcAccessMask=VK_ACCESS_2_SHADER_WRITE_BIT,
                .dstStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,.dstAccessMask=VK_ACCESS_2_SHADER_READ_BIT|VK_ACCESS_2_SHADER_WRITE_BIT};
            VkDependencyInfo dep = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.memoryBarrierCount=1,.pMemoryBarriers=&mb};
            vkCmdPipelineBarrier2(cb, &dep);
        }
        VkMemoryBarrier2 mb2 = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,.srcAccessMask=VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask=VK_PIPELINE_STAGE_2_COPY_BIT,.dstAccessMask=VK_ACCESS_2_TRANSFER_READ_BIT};
        VkDependencyInfo dep2 = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.memoryBarrierCount=1,.pMemoryBarriers=&mb2};
        vkCmdPipelineBarrier2(cb, &dep2);
        VkBufferImageCopy bic = {.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={n,n,1}};
        vkCmdCopyImageToBuffer(cb, img[K&1], VK_IMAGE_LAYOUT_GENERAL, rb, 1, &bic);
        VkMemoryBarrier2 mb3 = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask=VK_PIPELINE_STAGE_2_COPY_BIT,.srcAccessMask=VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask=VK_PIPELINE_STAGE_2_HOST_BIT,.dstAccessMask=VK_ACCESS_2_HOST_READ_BIT};
        VkDependencyInfo dep3 = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.memoryBarrierCount=1,.pMemoryBarriers=&mb3};
        vkCmdPipelineBarrier2(cb, &dep3);
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo sub = {.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cb};
        double t0 = now_us();
        CK(vkQueueSubmit(q, 1, &sub, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); vkResetFences(dev, 1, &fence);
        double us = now_us() - t0;
        if (r > 0 && us < best) best = us;
        long bad = 0;
        for (uint32_t i = 0; i < n*n; i++) if (map[i] != K) bad++;
        bad_total += bad;
    }
    printf("img n=%u launches=%u mode=%s: %.3f us/launch, bad=%ld\n", n, K, mode ? "imageLoad" : "texelFetch", best / K, bad_total);
    return bad_total ? 4 : 0;
}
