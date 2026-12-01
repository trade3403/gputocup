#pragma once
#include "registry.hpp"
#include <charconv>
#include <string_view>
namespace dashboard {
// Only the authenticated coordinator may call this adapter.
// v1 inventory has no node ID or OS: these must come from trusted enrollment.
inline bool accept_verified_inventory(Registry& registry,const std::string& enrolled_id,
 const std::string& enrolled_os,std::string_view payload,Clock::time_point now){
 if(payload.empty()||payload.size()>128)return false;
 std::uint64_t values[3]{};
 for(unsigned i=0;i<3;++i){
  auto end=payload.find(' ');
  if(i==2){if(end!=std::string_view::npos)return false;end=payload.size();}
  else if(end==std::string_view::npos)return false;
  if(!end)return false;
  auto p=std::from_chars(payload.data(),payload.data()+end,values[i]);
  if(p.ec!=std::errc{}||p.ptr!=payload.data()+end)return false;
  payload.remove_prefix(end+(i<2?1:0));
 }
 if(values[0]>4096)return false;
 return registry.record_verified({enrolled_id,enrolled_os,static_cast<unsigned>(values[0]),values[1],values[2]},now);
}
}
