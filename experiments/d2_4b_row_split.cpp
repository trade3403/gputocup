#define main d2_3_baseline_main
#include "d1_qwen_generic_hybrid_gpucompact.cpp"
#undef main

struct Dispatcher {
 std::mutex mu;std::condition_variable cv;std::function<void(int)> fn;bool pending=false,stop=false;std::thread worker;
 Dispatcher():worker([this]{std::unique_lock<std::mutex> l(mu);for(;;){cv.wait(l,[&]{return stop||pending;});if(stop)return;l.unlock();fn(0);l.lock();pending=false;cv.notify_all();}}){}
 void start(std::function<void(int)> f){std::lock_guard<std::mutex> l(mu);fn=std::move(f);pending=true;cv.notify_all();}
 void finish(){std::unique_lock<std::mutex> l(mu);cv.wait(l,[&]{return !pending;});}
 ~Dispatcher(){finish();{std::lock_guard<std::mutex> l(mu);stop=true;}cv.notify_all();worker.join();}
};
struct AsyncTransfer {
 using H=void*; HMODULE dll=GetModuleHandleW(L"nvcuda.dll"); H stream{},e[4]{}; float *input{},*output{};
 using Create=int(WINAPI*)(H*,unsigned);using Destroy=int(WINAPI*)(H);using Host=int(WINAPI*)(void**,size_t,unsigned);using HostFree=int(WINAPI*)(void*);
 using Up=int(WINAPI*)(P,const void*,size_t,H);using Down=int(WINAPI*)(void*,P,size_t,H);using Record=int(WINAPI*)(H,H);using Time=int(WINAPI*)(float*,H,H);
 template<class T>T sym(const char* n){auto p=reinterpret_cast<T>(GetProcAddress(dll,n));if(!p)throw std::runtime_error(n);return p;}
 static void check(int x){if(x)throw std::runtime_error("CUDA async status "+std::to_string(x));}
 Up up=sym<Up>("cuMemcpyHtoDAsync_v2");Down down=sym<Down>("cuMemcpyDtoHAsync_v2");Record record=sym<Record>("cuEventRecord");Time time=sym<Time>("cuEventElapsedTime");Destroy wait=sym<Destroy>("cuStreamSynchronize");
 AsyncTransfer(){check(sym<Create>("cuStreamCreate")(&stream,1));for(auto& a:e)check(sym<Create>("cuEventCreate")(&a,0));check(sym<Host>("cuMemHostAlloc")(reinterpret_cast<void**>(&input),11008*4,0));check(sym<Host>("cuMemHostAlloc")(reinterpret_cast<void**>(&output),11008*4,0));}
 ~AsyncTransfer(){wait(stream);for(auto a:e)sym<Destroy>("cuEventDestroy_v2")(a);sym<HostFree>("cuMemFreeHost")(input);sym<HostFree>("cuMemFreeHost")(output);sym<Destroy>("cuStreamDestroy_v2")(stream);}
 void mark(int i){check(record(e[i],stream));}
 double seconds(int i){float ms=0;check(time(&ms,e[i],e[i+1]));return ms*.001;}
};

int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("usage: d2_4b cubin");
 std::cout<<std::unitbuf<<std::setprecision(10);
 D1CudaFull gpu;gpu.load_module(argv[1]);auto kernel=gpu.function("compact_project");
 RowPool pool(12); Dispatcher dispatch; AsyncTransfer async;
 for(auto shape: {std::pair<int,int>{2048,2048},{2048,11008},{11008,2048}}){
 int k=shape.first,n=shape.second;
 std::vector<uint16_t> w(size_t(k)*n); V x(k),ref(n),y(n);
 uint32_t seed=12345;auto rnd=[&](){seed=1664525u*seed+1013904223u;return seed;};
 for(auto& a:w)a=uint16_t(0x3b00+(rnd()>>25))|uint16_t((rnd()>>31)<<15);
 for(auto& a:x)a=float(int(rnd()>>24)-128)/128;
 for(int i=0;i<n;i++){double s=0;for(int j=0;j<k;j++){uint32_t b=uint32_t(w[size_t(i)*k+j])<<16;float f;std::memcpy(&f,&b,4);s+=double(f)*x[j];}ref[i]=float(s);}
 P dw=gpu.device_alloc(w.size()*2),dx=gpu.device_alloc(k*4),dy=gpu.device_alloc(n*4);
 gpu.upload(dw,w.data(),w.size()*2);
 for(int pct:{0,5,10,15,20,25,30,35,40,50,75,90,100}){
 int c=n*pct/100,g=n-c,t=1;P tail=dw+size_t(c)*k*2;
 double cpu=0,up=0,launch=0,sync=0,down=0,join=0,wall=0,err=0,kernel_s=0; std::vector<double> samples;
 for(int rep=0;rep<55;rep++){
 auto begin=Clock::now();double ct=0,ut=0,lt=0,st=0,dt=0,jt=0,kt=0;
 
 if(c)dispatch.start([&](int){auto a=Clock::now();pool.run([&](int worker){for(int row=c*worker/12;row<c*(worker+1)/12;row++)y[row]=compact_dot(w.data()+size_t(row)*k,x.data(),k);});ct=elapsed(a);});
 try {if(g){std::copy(x.begin(),x.end(),async.input);async.mark(0);async.check(async.up(dx,async.input,k*4,async.stream));async.mark(1);
 auto a=Clock::now();void* args[]={&tail,&dx,&dy,&t,&k,&g};if(gpu.launch(kernel,(g+3)/4,1,1,128,1,1,0,async.stream,args,nullptr))throw std::runtime_error("launch");
 lt=elapsed(a);async.mark(2);async.check(async.down(async.output,dy,g*4,async.stream));async.mark(3);a=Clock::now();async.check(async.wait(async.stream));st=elapsed(a);std::copy_n(async.output,g,y.data()+c);ut=async.seconds(0);dt=async.seconds(2);kt=async.seconds(1);}}catch(...){if(c)dispatch.finish();throw;}
 if(c){auto a=Clock::now();dispatch.finish();jt=elapsed(a);}
 double wt=elapsed(begin);
 for(int i=0;i<n;i++){if(!std::isfinite(y[i]))throw std::runtime_error("nonfinite");err=std::max(err,std::abs(double(y[i])-ref[i]));}
 if(rep>=5){cpu+=ct;up+=ut;launch+=lt;sync+=st;down+=dt;join+=jt;wall+=wt;kernel_s+=kt;samples.push_back(wt);}
 }
 std::sort(samples.begin(),samples.end()); if(err>.001)throw std::runtime_error("reference mismatch");
 std::cout<<"D2_4B_PASS k="<<k<<" n="<<n<<" cpu_pct="<<pct<<" cpu_rows="<<c<<" gpu_rows="<<g<<" wall_s="<<wall/50<<" median_s="<<samples[25]<<" p95_s="<<samples[47]<<" kernel_s="<<kernel_s/50<<" cpu_s="<<cpu/50<<" upload_s="<<up/50<<" launch_s="<<launch/50<<" gpu_wait_s="<<sync/50<<" download_s="<<down/50<<" cpu_join_s="<<join/50<<" max_abs="<<err<<"\n";
 }
 }
 gpu.full_report();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
