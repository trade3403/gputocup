#include <cblas.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>
#include <thread>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void transfer(int fd,void* ptr,size_t n,bool send_data){
 auto p=static_cast<char*>(ptr);
 while(n){ssize_t k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<=0)throw std::runtime_error("TCP transfer failed");p+=k;n-=k;}
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 int rank=std::stoi(argv[1]),n=std::stoi(argv[2]);if(n<2||n>4096||n%2||rank<0||rank>1)return 2;
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28821);
 if(inet_pton(AF_INET,argv[3],&addr.sin_addr)!=1)return 2;
 std::vector<float>a(size_t(n)*n),b(a.size()),c(a.size()),ref(a.size());
 for(size_t i=0;i<a.size();++i){a[i]=float(int(i%127)-63)/128;b[i]=float(int(i%113)-56)/128;}
 int fd=-1,listener=-1;
 if(rank==0){listener=socket(AF_INET,SOCK_STREAM,0);int yes=1;setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));if(bind(listener,(sockaddr*)&addr,sizeof(addr))||listen(listener,1))return 3;fd=accept(listener,nullptr,nullptr);}
 else {for(int i=0;i<120;++i){fd=socket(AF_INET,SOCK_STREAM,0);if(connect(fd,(sockaddr*)&addr,sizeof(addr))==0)break;close(fd);fd=-1;std::this_thread::sleep_for(std::chrono::seconds(1));}}
 if(fd<0)return 3;
 auto gemm=[&](int rows,const float* x,float* y){cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,n,n,1,x,n,b.data(),n,0,y,n);};
 // Warm up both nodes with identical local work.
 size_t half=a.size()/2;gemm(n/2,a.data()+rank*half,c.data()+rank*half);
 double baseline=0;
 if(rank==0){auto t=Clock::now();for(int i=0;i<3;++i)gemm(n,a.data(),ref.data());baseline=elapsed(t)/3;}
 double total=0,compute=0;
 // Keep row shards resident during repeated independent row-local GEMMs.
 double resident=0; for(int trial=0;trial<3;++trial){char token=1; auto t=Clock::now(); if(rank==0)transfer(fd,&token,1,true);else transfer(fd,&token,1,false); for(int k=0;k<16;++k)gemm(n/2,a.data()+rank*half,c.data()+rank*half); if(rank==0)transfer(fd,&token,1,false);else transfer(fd,&token,1,true); resident+=elapsed(t);}
 if(rank==0)std::cout<<"resident_batch_seconds="<<resident/3<<" resident_speedup="<<16*baseline/(resident/3)<<" (excludes final gather)\n";
 for(int i=0;i<3;++i){char token=1;auto t=Clock::now();if(rank==0)transfer(fd,&token,1,true);else transfer(fd,&token,1,false);
 auto ct=Clock::now();gemm(n/2,a.data()+rank*half,c.data()+rank*half);compute+=elapsed(ct);
 if(rank==0)transfer(fd,c.data()+half,half*sizeof(float),false);else transfer(fd,c.data()+half,half*sizeof(float),true);
 total+=elapsed(t);}
 std::cout<<"rank="<<rank<<" compute_seconds="<<compute/3<<" round_seconds="<<total/3<<"\n";
 if(rank==0){double maxerr=0;for(size_t i=0;i<c.size();++i){if(!std::isfinite(c[i])||!std::isfinite(ref[i]))return 4;maxerr=std::max(maxerr,double(std::abs(c[i]-ref[i])));if(std::abs(c[i]-ref[i])>1e-4+1e-4*std::abs(ref[i]))return 4;}
 std::cout<<"baseline_seconds="<<baseline<<" distributed_seconds="<<total/3<<" speedup="<<baseline/(total/3)<<" max_abs="<<maxerr<<" result_bytes="<<half*sizeof(float)<<" PASS\n";}
 // A genuine dependent chain: row partition stays valid across right multiplications.
 std::vector<float> x(a.size()),y(a.size()),u(a.size()),v(a.size());
 for(float &z:b)z/=n;
 constexpr int layers=16;
 double serial=0,parallel=0,gather=0;
 for(int trial=0;trial<3;++trial){
 if(rank==0){u=a;auto t=Clock::now();for(int k=0;k<layers;++k){gemm(n,u.data(),v.data());u.swap(v);}serial+=elapsed(t);}
 std::copy_n(a.data()+rank*half,half,x.data());
 char token=1;auto t=Clock::now();
 if(rank==0)transfer(fd,&token,1,true);else transfer(fd,&token,1,false);
 for(int k=0;k<layers;++k){gemm(n/2,x.data(),y.data());x.swap(y);}
 if(rank==0)transfer(fd,&token,1,false);else transfer(fd,&token,1,true);
 parallel+=elapsed(t);auto g=Clock::now();
 if(rank==0){transfer(fd,x.data()+half,half*sizeof(float),false);for(size_t i=0;i<x.size();++i)if(!std::isfinite(x[i])||std::abs(x[i]-u[i])>1e-5+1e-4*std::abs(u[i]))return 5;}
 else transfer(fd,x.data(),half*sizeof(float),true);
 gather+=elapsed(g);
 }
 if(rank==0)std::cout<<"chain_layers="<<layers<<" serial_seconds="<<serial/3<<" resident_seconds="<<parallel/3<<" gather_seconds="<<gather/3<<" resident_speedup="<<serial/parallel<<" end_to_end_speedup="<<serial/(parallel+gather)<<" PASS\n";
 // Head-parallel scaled dot-product attention, FP32, independent heads.
 constexpr int H=8,S=512,D=64;
 constexpr size_t HS=S*D, N=H*HS;
 std::vector<float> q(N),k(N),val(N),out(N),oracle(N);
 for(size_t i=0;i<N;++i){q[i]=std::sin(float(i)*.017f);k[i]=std::cos(float(i)*.013f);val[i]=std::sin(float(i)*.023f);}
 auto attention=[&](int first,int last,float* dst){
 std::vector<float> scores(S*S);
 for(int h=first;h<last;++h){
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,S,S,D,1/std::sqrt(float(D)),q.data()+h*HS,D,k.data()+h*HS,D,0,scores.data(),S);
 for(int row=0;row<S;++row){float* p=scores.data()+row*S;float m=*std::max_element(p,p+S),sum=0;for(int j=0;j<S;++j){p[j]=std::exp(p[j]-m);sum+=p[j];}for(int j=0;j<S;++j)p[j]/=sum;}
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,S,D,S,1,scores.data(),S,val.data()+h*HS,D,0,dst+h*HS,D);
 }};
 attention(rank*H/2,(rank+1)*H/2,out.data());
 double att_serial=0,att_parallel=0,att_gather=0;
 for(int trial=0;trial<3;++trial){
 if(rank==0){auto t=Clock::now();attention(0,H,oracle.data());att_serial+=elapsed(t);}
 char token=1;auto t=Clock::now();if(rank==0)transfer(fd,&token,1,true);else transfer(fd,&token,1,false);
 attention(rank*H/2,(rank+1)*H/2,out.data());
 if(rank==0)transfer(fd,&token,1,false);else transfer(fd,&token,1,true);
 att_parallel+=elapsed(t);auto g=Clock::now();
 transfer(fd,out.data()+N/2,N/2*sizeof(float),rank==1);
 att_gather+=elapsed(g);
 if(rank==0)for(size_t i=0;i<N;++i)if(!std::isfinite(out[i])||std::abs(out[i]-oracle[i])>1e-5+1e-4*std::abs(oracle[i]))return 6;
 }
 if(rank==0)std::cout<<"attention_heads="<<H<<" sequence="<<S<<" serial_seconds="<<att_serial/3<<" resident_seconds="<<att_parallel/3<<" gather_seconds="<<att_gather/3<<" resident_speedup="<<att_serial/att_parallel<<" end_to_end_speedup="<<att_serial/(att_parallel+att_gather)<<" PASS\n";
 close(fd);if(listener>=0)close(listener);
}
