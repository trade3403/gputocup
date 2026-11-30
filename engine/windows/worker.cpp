#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
int main(int argc,char**argv){
 MEMORYSTATUSEX m{};m.dwLength=sizeof(m);if(!GlobalMemoryStatusEx(&m))return 1;
 SYSTEM_INFO s{};GetNativeSystemInfo(&s);
 if(s.wProcessorArchitecture!=PROCESSOR_ARCHITECTURE_AMD64)return 2;
 std::cout<<"GPUtoCPU Windows Worker W1\n"
 <<"logical_cpus="<<s.dwNumberOfProcessors<<"\n"
 <<"physical_bytes="<<m.ullTotalPhys<<"\n"
 <<"available_bytes="<<m.ullAvailPhys<<"\n"
 <<"suggested_budget_bytes="<<(m.ullAvailPhys/4*3)<<"\n";
 if(argc==2&&std::string(argv[1])=="--self-test"){
 constexpr int n=64;std::vector<float>a(n*n,1),b(n*n,2),c(n*n,0);
 for(int i=0;i<n;++i)for(int k=0;k<n;++k)for(int j=0;j<n;++j)c[i*n+j]+=a[i*n+k]*b[k*n+j];
 for(float x:c)if(x!=128)return 3;
 std::cout<<"SELF_TEST_PASS\n";return 0;
 }
 std::cout<<"Local prototype only. Cluster registration is not implemented.\nPress Enter to exit.\n";
 std::cin.get();return 0;
}
