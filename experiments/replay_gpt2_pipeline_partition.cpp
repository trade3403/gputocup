#include "../engine/native/gpt2_model.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cerrno>
#include <netinet/tcp.h>
#include <cstdlib>
#include <cstring>
using namespace cpu_native;
constexpr size_t d=768;
std::vector<float> read(std::string name,size_t n){std::vector<float> v(n);std::ifstream f("results/full/"+name+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(float))||f.peek()!=EOF)throw std::runtime_error("fixture");return v;}
Linear load(std::string name,size_t w,size_t b){return {read(name+"w",w),read(name+"b",b)};}
struct Stage {
 std::vector<GPT2Block> layers;std::vector<KVCache> caches;
 explicit Stage(int first,int end){for(int i=first;i<end;++i){auto n=std::to_string(i);layers.push_back({load(n+"qkv",3*d*d,3*d),load(n+"proj",d*d,d),load(n+"fc",4*d*d,4*d),load(n+"out",4*d*d,d),load(n+"ln1",d,d),load(n+"ln2",d,d)});caches.emplace_back(16);}}
 std::vector<float> run(std::vector<float> x,size_t t){for(size_t i=0;i<layers.size();++i)x=gpt2_cached(x,layers[i],t,candidate_backend(t),caches[i]);return x;}
};
void transfer(int fd,void* ptr,size_t n,bool send_data){auto p=static_cast<char*>(ptr);while(n){ssize_t k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<0&&errno==EINTR)continue;if(k<=0)throw std::runtime_error("socket transfer");p+=k;n-=size_t(k);}}
void timeout(int fd){const char* mode=std::getenv("PIPELINE_MODE");if(mode&&std::string(mode)!="baseline"){int yes=1;if(setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes)))throw std::runtime_error("nodelay");}timeval tv{60,0};if(setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv))||setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv)))throw std::runtime_error("timeout");}
void put(int fd,uint32_t v){v=htonl(v);transfer(fd,&v,4,true);}
uint32_t get(int fd){uint32_t v;transfer(fd,&v,4,false);return ntohl(v);}
bool fused(){const char* m=std::getenv("PIPELINE_MODE");return m&&std::string(m)=="fused";}
void frame(int fd,uint32_t step,uint32_t t,const float* data,size_t n){
 if(!fused()){put(fd,step);if(t)put(fd,t);transfer(fd,const_cast<float*>(data),n*4,true);return;}
 size_t header=t?8:4;std::vector<char> buf(header+n*4);uint32_t v=htonl(step);std::memcpy(buf.data(),&v,4);if(t){v=htonl(t);std::memcpy(buf.data()+4,&v,4);}std::memcpy(buf.data()+header,data,n*4);transfer(fd,buf.data(),buf.size(),true);
}
int main(int argc,char** argv){if(argc!=3)return 2;int split=std::stoi(argv[2]);if(split<1||split>11)return 2;configure_blas_threads(1);bool server=std::string(argv[1])=="server";if(!server&&std::string(argv[1])!="client")return 2;
 int fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0)return 2;sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28743);addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
 if(server){int yes=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));if(bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))||listen(fd,1))return 2;Stage stage(split,12);std::cout<<"ready"<<std::endl;int c=accept(fd,nullptr,nullptr);if(c<0)return 2;close(fd);fd=c;timeout(fd);if(get(fd)!=uint32_t(split))return 3;put(fd,split);
 for(uint32_t step=0;step<5;++step){if(get(fd)!=step)return 3;size_t t=get(fd);if(t!=(step?1:4))return 3;std::vector<float> x(t*d);transfer(fd,x.data(),x.size()*4,false);x=stage.run(std::move(x),t);frame(fd,step,0,x.data()+(t-1)*d,d);}
 }else{Stage stage(0,split);auto embedding=read("embedding",50257*d),position=read("position",1024*d);auto final=load("final",d,d);std::ifstream f("results/full/tokens.txt");std::vector<int> expected(9);for(auto& id:expected)if(!(f>>id)||id<0||id>=50257)return 2;
 if(connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))return 2;timeout(fd);put(fd,split);if(get(fd)!=uint32_t(split))return 3;std::vector<int> ids(expected.begin(),expected.begin()+4);size_t pos=0,bytes=0;double decode=0,prefill=0,maxerr=0;
 for(uint32_t step=0;step<5;++step){size_t t=ids.size();auto ref=read("ref"+std::to_string(step),50257);auto start=std::chrono::steady_clock::now();std::vector<float> x(t*d);for(size_t i=0;i<t;++i)for(size_t j=0;j<d;++j)x[i*d+j]=embedding[size_t(ids[i])*d+j]+position[(pos+i)*d+j];x=stage.run(std::move(x),t);
 auto net_start=std::chrono::steady_clock::now();frame(fd,step,t,x.data(),x.size());if(get(fd)!=step)return 3;std::vector<float> last(d);transfer(fd,last.data(),d*4,false);double net=std::chrono::duration<double>(std::chrono::steady_clock::now()-net_start).count();std::cout<<"step="<<step<<" remote_roundtrip_seconds="<<net<<"\\n";bytes+=12+(t+1)*d*4;last=norm(last,final,1);std::vector<float> y(50257);backend_matmul({1,50257,d},last.data(),embedding.data(),y.data(),candidate_backend(t));
 double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(step)decode+=sec;else prefill=sec;
 for(size_t j=0;j<y.size();++j){double e=std::abs(double(y[j])-ref[j]);maxerr=std::max(maxerr,e);if(!std::isfinite(y[j])||e>0.02+0.001*std::abs(ref[j]))return 1;}int next=int(std::max_element(y.begin(),y.end())-y.begin());if(next!=expected[4+step])return 3;pos+=t;ids={next};}
 std::cout<<"split="<<split<<" pipeline prefill_seconds="<<prefill<<" decode_tokens_per_second="<<4/decode<<" max_abs="<<maxerr<<" wire_application_bytes="<<bytes<<" matched_tokens=5\n";
 }close(fd);}
