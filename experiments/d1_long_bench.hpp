#pragma once
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <cstdint>
// A greedy continuation is defined by the untimed comparison outside forward timing.
// EOS is deliberately not a stop condition: fixed-length sustained benchmark.
template<class Reset,class Forward>
void d1_long(const char* path,bool produce,const std::vector<int>& original,int vocab,Reset reset,Forward forward){
 if(original.size()<6)throw std::runtime_error("long input fixture");
 const int plen0=int(original.size())-5;
 auto root=std::filesystem::path(path);
 for(auto shape: {std::pair<int,int>{32,128},std::pair<int,int>{128,256}}){
  int plen=shape.first,decode=shape.second;std::vector<int> prompt(plen);
  for(int i=0;i<plen;i++)prompt[i]=original[i%plen0];
  auto file=root/("trace-"+std::to_string(plen)+"-"+std::to_string(decode)+".bin");
  std::vector<double> rates,prefills;double overall=0;std::string mode=produce?"llama":"native_gpu";
  for(int trial=0;trial<4;trial++){
   bool write=produce&&trial==0;
   if(write&&std::filesystem::exists(file))throw std::runtime_error("trace exists");
   std::ofstream out;std::ifstream in;
   if(write){out.open(file,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("trace write");}
   else{in.open(file,std::ios::binary);if(!in)throw std::runtime_error("trace read");}
   reset();int next=0;double total=0,prefill=0,maxerr=0;std::vector<float> expected(vocab);
   for(int step=0;step<=decode;step++){
    auto t0=std::chrono::steady_clock::now();
    auto y=forward(step?&next:prompt.data(),step?1:plen,step?plen+step-1:0);
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    if(y.size()!=size_t(vocab)||!std::isfinite(elapsed)||elapsed<=0)throw std::runtime_error("forward output");
    if(step)total+=elapsed;else prefill=elapsed;
    for(float z:y)if(!std::isfinite(z))throw std::runtime_error("nonfinite logits");
    int32_t token=int32_t(std::max_element(y.begin(),y.end())-y.begin());
    if(write){out.write(reinterpret_cast<const char*>(&token),4);out.write(reinterpret_cast<const char*>(y.data()),vocab*4);if(!out)throw std::runtime_error("trace output");}
    else{
     int32_t refid=-1;if(!in.read(reinterpret_cast<char*>(&refid),4)||!in.read(reinterpret_cast<char*>(expected.data()),vocab*4)||refid<0||refid>=vocab)throw std::runtime_error("trace input");
     for(int i=0;i<vocab;i++){if(!std::isfinite(expected[i]))throw std::runtime_error("trace nonfinite");maxerr=std::max(maxerr,std::abs(double(y[i])-expected[i]));}
     if(token!=refid||maxerr>.001){std::cout<<"D1_LONG_MISMATCH mode="<<mode<<" prompt="<<plen<<" decode="<<decode<<" trial="<<trial<<" step="<<step<<" max_abs="<<maxerr<<" token="<<token<<" expected="<<refid<<"\n";throw std::runtime_error("long logits/token mismatch");}
    }
    next=token;
   }
   if(write){out.flush();if(!out)throw std::runtime_error("trace flush");out.close();}
   else if(in.peek()!=EOF)throw std::runtime_error("trace trailing bytes");
   if(trial){rates.push_back(decode/total);prefills.push_back(prefill);}overall=std::max(overall,maxerr);
   std::cout<<"D1_LONG_TRIAL mode="<<mode<<" prompt="<<plen<<" decode="<<decode<<" trial="<<trial<<" matched="<<decode+1<<" decode_tok_s="<<decode/total<<" prefill_s="<<prefill<<" max_abs="<<maxerr<<"\n";
  }
  std::sort(rates.begin(),rates.end());std::sort(prefills.begin(),prefills.end());
  std::cout<<"D1_LONG_PASS mode="<<mode<<" prompt="<<plen<<" decode="<<decode<<" matched="<<decode+1<<" median_decode_tok_s="<<rates[1]<<" median_prefill_s="<<prefills[1]<<" max_abs="<<overall<<"\n";
 }
}
