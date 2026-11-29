#define main pipeline_replay_main
#include "replay_gpt2_pipeline_partition.cpp"
#undef main
#include <iomanip>
int main(int argc,char** argv){
 if(argc!=2)return 2;bool server=std::string(argv[1])=="server";if(!server&&std::string(argv[1])!="client")return 2;
 int fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0)return 2;sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(28744);a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
 if(server){int yes=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));if(bind(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))||listen(fd,1))return 2;std::cout<<"ready"<<std::endl;int c=accept(fd,nullptr,nullptr);close(fd);fd=c;if(fd<0)return 2;}else if(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a)))return 2;
 int yes=1;if(setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes)))return 2;timeout(fd);
 std::vector<double> med;
 for(size_t n:{size_t(1),size_t(3080),size_t(12296),size_t(1048576)}){size_t response=n==1?1:n==1048576?n:3076;std::vector<char> req(n,42),res(response,17);std::vector<double> samples;
 for(int i=0;i<21;++i){auto start=std::chrono::steady_clock::now();if(server){transfer(fd,req.data(),n,false);transfer(fd,res.data(),response,true);}else{transfer(fd,req.data(),n,true);transfer(fd,res.data(),response,false);if(res.front()!=17||res.back()!=17)return 3;if(i)samples.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}}
 if(!server){std::sort(samples.begin(),samples.end());double ms=(samples[9]+samples[10])/2;med.push_back(ms);std::cerr<<"request_bytes="<<n<<" response_bytes="<<response<<" rtt_ms="<<ms<<" effective_MBps="<<(n+response)/ms/1000<<"\n";}}
 if(!server)std::cout<<std::setprecision(17)<<med[2]<<" "<<med[1]<<"\n";close(fd);
}
