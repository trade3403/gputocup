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

int main(int argc,char**argv){try{
 if(argc!=4)throw std::runtime_error("usage: d2_4c cubin index model");
 std::cout<<std::unitbuf<<std::setprecision(10);
 D1CudaFull gpu;gpu.load_module(argv[1]);auto kernel=gpu.function("compact_project");
 RowPool pool(12); Dispatcher dispatch; D1ModelIndex model(argv[2],argv[3]); Mapping mapping(argv[3]); if(model.L!=36||model.D!=2048||model.context<4096)throw std::runtime_error("3B config");
 for(const std::string name: {"model.layers.0.self_attn.q_proj.weight","model.layers.0.self_attn.k_proj.weight","model.layers.0.mlp.gate_proj.weight","model.layers.0.mlp.down_proj.weight"}){
 const auto& tensor=model.tensors.at(name);int n=int(tensor.dims[0]),k=int(tensor.dims[1]);std::cout<<"D2_4C_TENSOR "<<name<<" k="<<k<<" n="<<n<<"\n";
 std::vector<uint16_t> w(size_t(k)*n); V x(k),ref(n),y(n);
 uint32_t seed=12345;auto rnd=[&](){seed=1664525u*seed+1013904223u;return seed;};
 const float* mapped=reinterpret_cast<const float*>(mapping.base+tensor.offset);for(size_t i=0;i<w.size();i++){uint32_t bits;std::memcpy(&bits,mapped+i,4);if(bits&65535u)throw std::runtime_error("nonexact BF16");w[i]=uint16_t(bits>>16);}
 for(auto& a:x)a=float(int(rnd()>>24)-128)/128;
 for(int i=0;i<n;i++){double s=0;for(int j=0;j<k;j++){uint32_t b=uint32_t(w[size_t(i)*k+j])<<16;float f;std::memcpy(&f,&b,4);s+=double(f)*x[j];}ref[i]=float(s);}
 P dw=gpu.device_alloc(w.size()*2),dx=gpu.device_alloc(k*4),dy=gpu.device_alloc(n*4);
 double best=1e99;int chosen=-1;
 for(int pct:{0,10,20,25,30,40,50,100}){
 int c=n*pct/100,g=n-c,t=1;P tail=dw; if(g)gpu.upload(dw,w.data()+size_t(c)*k,size_t(g)*k*2);
 double cpu=0,up=0,launch=0,sync=0,down=0,join=0,wall=0,err=0;
 for(int rep=0;rep<55;rep++){
 auto begin=Clock::now();double ct=0,ut=0,lt=0,st=0,dt=0,jt=0;
 
 if(c)dispatch.start([&](int){auto a=Clock::now();pool.run([&](int worker){for(int row=c*worker/12;row<c*(worker+1)/12;row++)y[row]=compact_dot(w.data()+size_t(row)*k,x.data(),k);});ct=elapsed(a);});
 try{if(g){auto a=Clock::now();gpu.upload(dx,x.data(),k*4);ut=elapsed(a);
 a=Clock::now();void* args[]={&tail,&dx,&dy,&t,&k,&g};if(gpu.launch(kernel,(g+3)/4,1,1,128,1,1,0,nullptr,args,nullptr))throw std::runtime_error("launch");
 lt=elapsed(a);a=Clock::now();gpu.synchronize();st=elapsed(a);a=Clock::now();gpu.download(y.data()+c,dy,g*4);dt=elapsed(a);}}catch(...){if(c)dispatch.finish();throw;}
 if(c){auto a=Clock::now();dispatch.finish();jt=elapsed(a);}
 double wt=elapsed(begin);
 for(int i=0;i<n;i++){if(!std::isfinite(y[i]))throw std::runtime_error("nonfinite");err=std::max(err,std::abs(double(y[i])-ref[i]));}
 if(rep>=5){cpu+=ct;up+=ut;launch+=lt;sync+=st;down+=dt;join+=jt;wall+=wt;}
 }
 if(wall<best){best=wall;chosen=pct;} if(err>.001)throw std::runtime_error("reference mismatch");
 std::cout<<"D2_4C_PASS k="<<k<<" n="<<n<<" cpu_pct="<<pct<<" cpu_rows="<<c<<" gpu_rows="<<g<<" wall_s="<<wall/50<<" cpu_s="<<cpu/50<<" upload_s="<<up/50<<" launch_s="<<launch/50<<" gpu_wait_s="<<sync/50<<" download_s="<<down/50<<" cpu_join_s="<<join/50<<" max_abs="<<err<<"\n";
 }
 std::cout<<"D2_4C_SELECTED tensor="<<name<<" cpu_pct="<<chosen<<" wall_s="<<best/50<<"\n";
 }
 gpu.full_report();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
