// D1 Vulkan 1.0 compute with host-visible coherent buffers. No driver installation.
#define main d1_baseline_main
#include "gpu_d1_probe.cpp"
#undef main
#include <fstream>
#include <cstring>
#include <array>
#include <set>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
#define VKCHECK(x) ck((x),#x)
#define I(n) auto n=reinterpret_cast<PFN_##n>(g(instance,#n));if(!n)throw std::runtime_error(#n)
#define D(n) auto n=reinterpret_cast<PFN_##n>(gd(device,#n));if(!n)throw std::runtime_error(#n)
struct Buf {VkBuffer b{};VkDeviceMemory m{};void* ptr{};VkDeviceSize allocated{};VkMemoryPropertyFlags flags{};};
int main(int argc,char**argv){
 try{
 if(argc!=3)throw std::runtime_error("usage: d1-vulkan shader.spv expected_vendor_decimal");
 uint32_t vendor=static_cast<uint32_t>(std::stoul(argv[2]));
 std::ifstream in(argv[1],std::ios::binary|std::ios::ate);auto sz=in.tellg();if(!in||sz<=0||sz>1024*1024||static_cast<size_t>(sz)%4)throw std::runtime_error("bad SPIR-V size");
 std::vector<uint32_t> spir(static_cast<size_t>(sz)/4);in.seekg(0);if(!in.read(reinterpret_cast<char*>(spir.data()),static_cast<std::streamsize>(sz))||spir[0]!=0x07230203)throw std::runtime_error("bad SPIR-V");
 Lib lib(L"vulkan-1.dll");if(!lib.h)throw std::runtime_error("Vulkan unavailable");
 auto g=load<PFN_vkGetInstanceProcAddr>(lib.h,"vkGetInstanceProcAddr");VkInstance instance{};
 auto create=reinterpret_cast<PFN_vkCreateInstance>(g(nullptr,"vkCreateInstance"));
 VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_0;
 VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&app;VKCHECK(create(&ici,nullptr,&instance));
 I(vkEnumeratePhysicalDevices);I(vkGetPhysicalDeviceProperties);I(vkGetPhysicalDeviceMemoryProperties);I(vkGetPhysicalDeviceQueueFamilyProperties);I(vkCreateDevice);I(vkDestroyInstance);I(vkGetDeviceProcAddr);
 auto gd=vkGetDeviceProcAddr;
 uint32_t count=0;VKCHECK(vkEnumeratePhysicalDevices(instance,&count,nullptr));std::vector<VkPhysicalDevice> devs(count);VKCHECK(vkEnumeratePhysicalDevices(instance,&count,devs.data()));
 VkPhysicalDevice physical{};VkPhysicalDeviceProperties props{};uint32_t family=0;
 for(auto p:devs){VkPhysicalDeviceProperties pr{};vkGetPhysicalDeviceProperties(p,&pr);if(pr.vendorID!=vendor||pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU)continue;uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&n,nullptr);std::vector<VkQueueFamilyProperties> qs(n);vkGetPhysicalDeviceQueueFamilyProperties(p,&n,qs.data());for(uint32_t j=0;j<n;j++){if(qs[j].queueCount&&(qs[j].queueFlags&VK_QUEUE_COMPUTE_BIT)){physical=p;props=pr;family=j;break;}}if(physical)break;}
 if(!physical)throw std::runtime_error("expected physical GPU not found");
 std::cout<<std::setprecision(9)<<"D1VK_DEVICE name="<<std::quoted(props.deviceName)<<" vendor="<<props.vendorID<<" device="<<props.deviceID<<"\n";
 VkPhysicalDeviceMemoryProperties mem{};vkGetPhysicalDeviceMemoryProperties(physical,&mem);
 float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
 VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;VkDevice device{};VKCHECK(vkCreateDevice(physical,&di,nullptr,&device));
 D(vkGetDeviceQueue);D(vkCreateBuffer);D(vkGetBufferMemoryRequirements);D(vkAllocateMemory);D(vkBindBufferMemory);D(vkMapMemory);D(vkUnmapMemory);D(vkDestroyBuffer);D(vkFreeMemory);
 D(vkCreateDescriptorSetLayout);D(vkCreatePipelineLayout);D(vkCreateShaderModule);D(vkCreateComputePipelines);D(vkCreateDescriptorPool);D(vkAllocateDescriptorSets);D(vkUpdateDescriptorSets);
 D(vkCreateCommandPool);D(vkAllocateCommandBuffers);D(vkBeginCommandBuffer);D(vkCmdBindPipeline);D(vkCmdBindDescriptorSets);D(vkCmdPushConstants);D(vkCmdDispatch);D(vkCmdPipelineBarrier);D(vkEndCommandBuffer);D(vkQueueSubmit);D(vkQueueWaitIdle);D(vkResetCommandPool);D(vkResetDescriptorPool);
 D(vkDestroyCommandPool);D(vkDestroyDescriptorPool);D(vkDestroyPipeline);D(vkDestroyShaderModule);D(vkDestroyPipelineLayout);D(vkDestroyDescriptorSetLayout);D(vkDestroyDevice);
 VkQueue q{};vkGetDeviceQueue(device,family,0,&q);
 auto makebuf=[&](VkDeviceSize bytes){Buf x;VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=bytes;ci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;VKCHECK(vkCreateBuffer(device,&ci,nullptr,&x.b));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device,x.b,&req);
 uint32_t type=UINT32_MAX;int best=-1;for(uint32_t j=0;j<mem.memoryTypeCount;j++){auto f=mem.memoryTypes[j].propertyFlags;if((req.memoryTypeBits&(1u<<j))&&(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&(f&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){int score=(f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?1:0;if(score>best){best=score;type=j;}}}if(type==UINT32_MAX)throw std::runtime_error("no coherent host-visible memory");
 VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;VKCHECK(vkAllocateMemory(device,&ai,nullptr,&x.m));VKCHECK(vkBindBufferMemory(device,x.b,x.m,0));VKCHECK(vkMapMemory(device,x.m,0,req.size,0,&x.ptr));x.allocated=req.size;x.flags=mem.memoryTypes[type].propertyFlags;return x;};
 std::array<VkDescriptorSetLayoutBinding,3> bindings{};for(uint32_t j=0;j<3;j++){bindings[j].binding=j;bindings[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[j].descriptorCount=1;bindings[j].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
 VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=3;li.pBindings=bindings.data();VkDescriptorSetLayout layout{};VKCHECK(vkCreateDescriptorSetLayout(device,&li,nullptr,&layout));
 VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,16};VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&layout;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&range;VkPipelineLayout pl{};VKCHECK(vkCreatePipelineLayout(device,&pli,nullptr,&pl));
 VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};smi.codeSize=spir.size()*4;smi.pCode=spir.data();VkShaderModule sm{};VKCHECK(vkCreateShaderModule(device,&smi,nullptr,&sm));
 VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pi.stage.module=sm;pi.stage.pName="main";pi.layout=pl;VkPipeline pipeline{};VKCHECK(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pi,nullptr,&pipeline));
 VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpi.maxSets=1;dpi.poolSizeCount=1;dpi.pPoolSizes=&ps;VkDescriptorPool pool{};VKCHECK(vkCreateDescriptorPool(device,&dpi,nullptr,&pool));
 VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.queueFamilyIndex=family;VkCommandPool cp{};VKCHECK(vkCreateCommandPool(device,&cpi,nullptr,&cp));
 // Allocate one command buffer once and reset the pool between cases.
 VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cai.commandPool=cp;cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cai.commandBufferCount=1;VkCommandBuffer cmd{};VKCHECK(vkAllocateCommandBuffers(device,&cai,&cmd));
 for(auto c:cases){
 std::vector<float>a(c.na),b(c.nb),o(c.nc),ref(c.nc);for(size_t j=0;j<a.size();j++)a[j]=val(j);for(size_t j=0;j<b.size();j++)b[j]=val(j+7);cpu(c,a,b,ref);
 std::array<Buf,3> bufs{makebuf(a.size()*4),makebuf(b.size()*4),makebuf(o.size()*4)};
 std::memcpy(bufs[0].ptr,a.data(),a.size()*4);std::memcpy(bufs[1].ptr,b.data(),b.size()*4);std::memset(bufs[2].ptr,0,o.size()*4);
 VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dai.descriptorPool=pool;dai.descriptorSetCount=1;dai.pSetLayouts=&layout;VkDescriptorSet ds{};VKCHECK(vkAllocateDescriptorSets(device,&dai,&ds));
 std::array<VkDescriptorBufferInfo,3> infos{};std::array<VkWriteDescriptorSet,3>writes{};std::array<VkDeviceSize,3> sizes{a.size()*4,b.size()*4,o.size()*4};for(uint32_t j=0;j<3;j++){infos[j]={bufs[j].b,0,sizes[j]};writes[j].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[j].dstSet=ds;writes[j].dstBinding=j;writes[j].descriptorCount=1;writes[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[j].pBufferInfo=&infos[j];}vkUpdateDescriptorSets(device,3,writes.data(),0,nullptr);
 VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};VKCHECK(vkBeginCommandBuffer(cmd,&bi));VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};pre.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;pre.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&pre,0,nullptr,0,nullptr);
 vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);int params[4]={c.op,c.n,c.k,int(c.nc)};vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,16,params);uint32_t groups=(uint32_t(c.nc)+63)/64,gx=std::min(groups,32768u);vkCmdDispatch(cmd,gx,(groups+gx-1)/gx,1);
 VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};post.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;post.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&post,0,nullptr,0,nullptr);VKCHECK(vkEndCommandBuffer(cmd));
 VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;std::vector<double> ts,ws,rs;
 for(int j=0;j<4;j++){double w=seconds([&]{std::memcpy(bufs[0].ptr,a.data(),a.size()*4);std::memcpy(bufs[1].ptr,b.data(),b.size()*4);});double t=seconds([&]{VKCHECK(vkQueueSubmit(q,1,&si,VK_NULL_HANDLE));VKCHECK(vkQueueWaitIdle(q));});double rr=seconds([&]{std::memcpy(o.data(),bufs[2].ptr,o.size()*4);});validate(o,ref);std::cout<<"\n";if(j){ts.push_back(t);ws.push_back(w);rs.push_back(rr);}}
 report(c,"vulkan_host_visible",ts);std::cout<<" mapped_write_GBps="<<(a.size()+b.size())*4/med(ws)/1e9<<" mapped_read_GBps="<<o.size()*4/med(rs)/1e9<<" allocated_bytes="<<(bufs[0].allocated+bufs[1].allocated+bufs[2].allocated)<<" memory_flags="<<bufs[0].flags<<","<<bufs[1].flags<<","<<bufs[2].flags<<"\n";
 VKCHECK(vkResetCommandPool(device,cp,0));VKCHECK(vkResetDescriptorPool(device,pool,0));for(auto x:bufs){vkUnmapMemory(device,x.m);vkDestroyBuffer(device,x.b,nullptr);vkFreeMemory(device,x.m,nullptr);}
 }
 vkDestroyCommandPool(device,cp,nullptr);vkDestroyDescriptorPool(device,pool,nullptr);vkDestroyPipeline(device,pipeline,nullptr);vkDestroyShaderModule(device,sm,nullptr);vkDestroyPipelineLayout(device,pl,nullptr);vkDestroyDescriptorSetLayout(device,layout,nullptr);vkDestroyDevice(device,nullptr);vkDestroyInstance(instance,nullptr);
 PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1VK_PEAK_RSS="<<pm.PeakWorkingSetSize<<"\n";
 std::cout<<"D1VK_PASS vendor="<<vendor<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<"D1VK_ERROR "<<e.what()<<"\n";return 1;}
}
