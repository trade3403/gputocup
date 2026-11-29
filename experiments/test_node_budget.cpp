#include "../engine/native/node_budget.hpp"
#include <sstream>
#include <cassert>
int main(){using namespace cpu_native;std::istringstream m("MemTotal: 100 kB\nMemAvailable: 80 kB\n");assert(available_memory(m)==81920);assert(payload_budget(100,80,20,10,90)==50);assert(payload_budget(100,80,90,10,90)==0);assert(payload_budget(100,80,20,70,90)==0);assert(payload_budget(100,UINT64_MAX,0,10,50)==40);}
