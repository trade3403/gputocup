#define main d2_3_baseline_main
#include "d1_qwen_generic_hybrid_gpucompact.cpp"
#undef main
#include <future>
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("usage: d2_4a cubin");
 std::cout<<std::unitbuf<<std::setprecision(10);
 D1CudaFull gpu;gpu.load_module(argv[1]);auto kernel=gpu.function("compact_project");
 RowPool pool(12);
 for(auto shape: {std::pair<int,int>{2048,2048},{2048,11008},{11008,2048}}){
 int k=shape.first,n=shape.second;
 std::vector<uint16_t> w(size_t(k)*n); V x(k),ref(n),y(n);
 uint32_t seed=12345;auto rnd=[&](){seed=1664525u*seed+1013904223u;return seed;};
 for(auto& a:w)a=uint16_t(0x3b00+(rnd()>>25))|uint16_t((rnd()>>31)<<15);
 for(auto& a:x)a=float(int(rnd()>>24)-128)/128;
 for(int i=0;i<n;i++){double s=0;for(int j=0;j<k;j++){uint32_t b=uint32_t(w[size_t(i)*k+j])<<16;float f;std::memcpy(&f,&b,4);s+=double(f)*x[j];}ref[i]=float(s);}
 P dw=gpu.device_alloc(w.size()*2),dx=gpu.device_alloc(k*4),dy=gpu.device_alloc(n*4);
 gpu.upload(dw,w.data(),w.size()*2);
 for(int pct:{0,10,25,50,75,90,100}){
 int c=n*pct/100,g=n-c,t=1;P tail=dw+size_t(c)*k*2;
 double cpu=0,up=0,launch=0,sync=0,down=0,join=0,wall=0,err=0;
 for(int rep=0;rep<55;rep++){
 auto begin=Clock::now();double ct=0,ut=0,lt=0,st=0,dt=0,jt=0;
 std::future<void> job;
 if(c)job=std::async(std::launch::async,[&]{auto a=Clock::now();pool.run([&](int worker){for(int row=c*worker/12;row<c*(worker+1)/12;row++)y[row]=compact_dot(w.data()+size_t(row)*k,x.data(),k);});ct=elapsed(a);});
 if(g){auto a=Clock::now();gpu.upload(dx,x.data(),k*4);ut=elapsed(a);
 a=Clock::now();void* args[]={&tail,&dx,&dy,&t,&k,&g};if(gpu.launch(kernel,(g+3)/4,1,1,128,1,1,0,nullptr,args,nullptr))throw std::runtime_error("launch");
 lt=elapsed(a);a=Clock::now();gpu.synchronize();st=elapsed(a);a=Clock::now();gpu.download(y.data()+c,dy,g*4);dt=elapsed(a);}
 if(c){auto a=Clock::now();job.get();jt=elapsed(a);}
 double wt=elapsed(begin);
 for(int i=0;i<n;i++){if(!std::isfinite(y[i]))throw std::runtime_error("nonfinite");err=std::max(err,std::abs(double(y[i])-ref[i]));}
 if(rep>=5){cpu+=ct;up+=ut;launch+=lt;sync+=st;down+=dt;join+=jt;wall+=wt;}
 }
 if(err>.001)throw std::runtime_error("reference mismatch");
 std::cout<<"D2_4A_PASS k="<<k<<" n="<<n<<" cpu_pct="<<pct<<" cpu_rows="<<c<<" gpu_rows="<<g<<" wall_s="<<wall/50<<" cpu_s="<<cpu/50<<" upload_s="<<up/50<<" launch_s="<<launch/50<<" gpu_wait_s="<<sync/50<<" download_s="<<down/50<<" cpu_join_s="<<join/50<<" max_abs="<<err<<"\n";
 }
 }
 gpu.full_report();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
