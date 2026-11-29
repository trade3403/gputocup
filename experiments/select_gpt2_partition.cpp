#include "../engine/native/partition_planner.hpp"
#include <fstream>
#include <iostream>
using namespace cpu_native;
NodeProfile read(std::istream& f){NodeProfile p;if(!(f>>p.budget>>p.fixed>>p.fixed_ms))throw std::runtime_error("profile");for(int i=0;i<12;++i){uint64_t b;double t;if(!(f>>b>>t))throw std::runtime_error("profile");p.layer_bytes.push_back(b);p.layer_ms.push_back(t);}return p;}
int main(int argc,char** argv){if(argc!=3&&argc!=4)return 2;double pre=0,dec=0;if(argc==4){std::ifstream link(argv[3]);if(!(link>>pre>>dec))return 2;}std::ifstream a(argv[1]),b(argv[2]);auto ap=read(a),bp=read(b),ad=read(a),bd=read(b);for(auto p:{plan_partition(ap,bp,pre),plan_partition(ad,bd,dec)})std::cerr<<"split="<<p.split<<" estimated_ms="<<p.latency_ms<<" bytes_a="<<p.bytes_a<<" bytes_b="<<p.bytes_b<<"\n";std::cout<<plan_partition(ad,bd,dec).split<<"\n";}
