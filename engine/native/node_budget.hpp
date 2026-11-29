#pragma once
#include <fstream>
#include <string>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
namespace cpu_native {
inline uint64_t available_memory(std::istream& mem){
 std::string key,line;uint64_t n=0;while(mem>>key){if(key=="MemAvailable:"){std::string unit;if(!(mem>>n>>unit)||unit!="kB"||n>UINT64_MAX/1024)throw std::runtime_error("MemAvailable");return n*1024;}std::getline(mem,line);}throw std::runtime_error("missing MemAvailable");
}
inline uint64_t payload_budget(uint64_t available,uint64_t limit,uint64_t used,uint64_t reserve,uint64_t cap){
 uint64_t headroom=limit>used?limit-used:0;uint64_t total=std::min({available,headroom,cap});return total>reserve?total-reserve:0;
}
inline uint64_t linux_budget(uint64_t cap,uint64_t reserve){
 std::ifstream mem("/proc/meminfo");auto avail=available_memory(mem);
 std::ifstream max("/sys/fs/cgroup/memory.max"),current("/sys/fs/cgroup/memory.current");std::string s;uint64_t limit=UINT64_MAX,used=0;
 if(max>>s){if(s!="max"){limit=std::stoull(s);if(!(current>>used))throw std::runtime_error("cgroup current");}}
 return payload_budget(avail,limit,used,reserve,cap);
}
}
