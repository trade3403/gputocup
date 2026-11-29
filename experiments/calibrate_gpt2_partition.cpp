#define main pipeline_replay_main
#include "replay_gpt2_pipeline_partition.cpp"
#undef main
#include "../engine/native/partition_planner.hpp"
#include <iomanip>
#include "../engine/native/node_budget.hpp"
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
template<class F> double timed(F f){auto a=std::chrono::steady_clock::now();f();return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count();}
int main(int argc,char** argv){
 if(argc!=3)return 2;uint64_t budget=linux_budget(std::stoull(argv[1]),32ULL*1024*1024);if(!budget)return 2;bool coordinator=std::string(argv[2])=="coordinator";if(!coordinator&&std::string(argv[2])!="worker")return 2;
 configure_blas_threads(1);NodeProfile pre{budget,0,0,{},{}},dec=pre;
 constexpr uint64_t layer_bytes=(12*d*d+13*d)*4+16*2*d*4;
 for(int i=0;i<12;++i){Stage s(i,i+1);std::vector<double> p,q;for(int trial=0;trial<6;++trial){s.caches[0].reset();std::vector<float> x(4*d,.01f),y(d,.02f);double a=timed([&]{x=s.run(std::move(x),4);});double b=timed([&]{y=s.run(std::move(y),1);});if(trial){p.push_back(a);q.push_back(b);}}
 pre.layer_bytes.push_back(layer_bytes);dec.layer_bytes.push_back(layer_bytes);pre.layer_ms.push_back(median(p));dec.layer_ms.push_back(median(q));}
 if(coordinator){auto e=read("embedding",50257*d),p=read("position",1024*d);auto f=load("final",d,d);pre.fixed=dec.fixed=(e.size()+p.size()+f.w.size()+f.b.size())*4;std::vector<double> a,b;for(int i=0;i<6;++i){std::vector<float> x(d,.01f),y(50257);double t=timed([&]{auto z=norm(x,f,1);backend_matmul({1,50257,d},z.data(),e.data(),y.data(),candidate_backend(4));});double u=timed([&]{auto z=norm(x,f,1);backend_matmul({1,50257,d},z.data(),e.data(),y.data(),candidate_backend(1));});if(i){a.push_back(t);b.push_back(u);}}pre.fixed_ms=median(a);dec.fixed_ms=median(b);}
 std::cout<<std::setprecision(17);for(auto* p:{&pre,&dec}){std::cout<<p->budget<<" "<<p->fixed<<" "<<p->fixed_ms<<"\n";for(size_t i=0;i<12;++i)std::cout<<p->layer_bytes[i]<<" "<<p->layer_ms[i]<<"\n";}
}
