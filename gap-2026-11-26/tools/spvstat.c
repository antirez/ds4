/* Compile one SPIR-V compute shader into a pipeline (so the driver prints its
 * stats with AGX_MESA_DEBUG=shaderdb). usage: spvstat file.spv [c0 c1 ...]
 * Specialization constants are uint32 with ids 0..n-1. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CK(x) do { VkResult r_=(x); if (r_) { fprintf(stderr,"%s -> %d\n",#x,r_); return 1; } } while(0)
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb"); if (!f) return 3;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(n); if (fread(code, 1, n, f) != (size_t)n) return 4; fclose(f);
    VkApplicationInfo ai = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
    VkInstance inst; CK(vkCreateInstance(&ii, NULL, &inst));
    uint32_t pc = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &pc, &pd);
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueCount=1,.pQueuePriorities=&prio};
    VkPhysicalDeviceVulkan13Features f13 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,.pNext=&f13};
    VkPhysicalDeviceVulkan11Features f11 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,.pNext=&f12};
    VkPhysicalDeviceFeatures2 f2 = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&f11};
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    const char *ext[] = {"VK_KHR_cooperative_matrix"};
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, NULL);
    VkExtensionProperties *ep = calloc(ne, sizeof(*ep)); vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, ep);
    int has_cm = 0; for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, ext[0])) has_cm = 1;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = {.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,.cooperativeMatrix=VK_TRUE};
    if (has_cm) f13.pNext = &cm;
    VkDeviceCreateInfo di = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&f2,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi,
        .enabledExtensionCount=has_cm?1:0,.ppEnabledExtensionNames=ext};
    VkDevice dev; CK(vkCreateDevice(pd, &di, NULL, &dev));
    VkShaderModuleCreateInfo si = {.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=n,.pCode=code};
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, NULL, &sm));
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
    VkPipelineLayoutCreateInfo li = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.pushConstantRangeCount=1,.pPushConstantRanges=&pr};
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &li, NULL, &pl));
    uint32_t nc = argc - 2, vals[16]; VkSpecializationMapEntry me[16];
    for (uint32_t i = 0; i < nc && i < 16; i++) { vals[i] = strtoul(argv[2+i], NULL, 0); me[i] = (VkSpecializationMapEntry){i, i*4, 4}; }
    VkSpecializationInfo spi = {nc, me, nc*4, vals};
    VkComputePipelineCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=sm,.pName="main",.pSpecializationInfo=nc?&spi:NULL},
        .layout=pl};
    VkPipeline p; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
    vkDestroyPipeline(dev, p, NULL); vkDestroyPipelineLayout(dev, pl, NULL); vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    return 0;
}
