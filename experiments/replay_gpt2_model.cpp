#include "../engine/native/gpt2_model.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
using namespace cpu_native;
std::vector<float> read(std::string name,size_t n){std::vector<float> v(n);std::ifstream f("results/full/"+name+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(float))||f.peek()!=EOF)throw std::runtime_error("fixture");return v;}
Linear load(std::string name,size_t w,size_t b){return {read(name+"w",w),read(name+"b",b)};}
int main(){configure_blas_threads(1);constexpr size_t d=768;GPT2Model m;
 m.embedding=read("embedding",50257*d);m.position=read("position",1024*d);m.final_norm=load("final",d,d);
 for(size_t i=0;i<12;++i){auto n=std::to_string(i);m.layers[i]={load(n+"qkv",3*d*d,3*d),load(n+"proj",d*d,d),load(n+"fc",4*d*d,4*d),load(n+"out",4*d*d,d),load(n+"ln1",d,d),load(n+"ln2",d,d)};}
 std::ifstream f("results/full/tokens.txt");std::vector<int> expected(9);for(auto& id:expected)if(!(f>>id))return 2;
 for(int trial=0;trial<2;++trial)for(int order=0;order<3;++order){int mode=trial?2-order:order;GPT2Session session(m,16);std::vector<int> ids(expected.begin(),expected.begin()+4);double decode=0,maxerr=0,prefill=0;
 for(int step=0;step<5;++step){auto r=read("ref"+std::to_string(step),50257);auto b=mode==0?Backend::strict:mode==1?Backend::openblas:candidate_backend(ids.size());
 auto start=std::chrono::steady_clock::now();auto y=session.forward(ids,b);double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(step)decode+=sec;else prefill=sec;
 for(size_t j=0;j<y.size();++j){double e=std::abs(double(y[j])-r[j]);maxerr=std::max(maxerr,e);if(!std::isfinite(y[j])||e>0.02+0.001*std::abs(r[j])){std::cerr<<"logit mismatch "<<mode<<" "<<step<<" "<<j<<" "<<e<<"\n";return 1;}}
 int next=int(std::max_element(y.begin(),y.end())-y.begin());if(next!=expected[4+step]){std::cerr<<"token mismatch\n";return 3;}ids={next};}
 std::cout<<"trial="<<trial<<" mode="<<mode<<" prefill_seconds="<<prefill<<" decode_tokens_per_second="<<4/decode<<" max_abs="<<maxerr<<" matched_tokens=5\n";}
}
