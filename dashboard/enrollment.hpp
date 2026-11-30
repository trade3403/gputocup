#pragma once
#include <string>
#include <vector>
#include <set>
#include <sstream>
#include <arpa/inet.h>
namespace dashboard {
struct Enrollment {std::string address,id,os,key;};
inline bool parse_enrollments(std::istream& input,std::vector<Enrollment>& output){
 std::vector<Enrollment> next;std::set<std::string> ips,ids,keys;
 std::string line;
 while(std::getline(input,line)){
  if(line.empty())continue;
  if(line.size()>512||next.size()>=1024)return false;
  Enrollment e;std::string extra;std::istringstream row(line);in_addr addr{};
  if(!(row>>e.address>>e.id>>e.os>>e.key)||row>>extra||inet_pton(AF_INET,e.address.c_str(),&addr)!=1||e.id.size()>128||(e.os!="linux"&&e.os!="windows")||e.key.size()!=64)return false;
  if(!ips.insert(e.address).second||!ids.insert(e.id).second||!keys.insert(e.key).second)return false;
  next.push_back(e);
 }
 if(input.bad()||next.empty())return false;
 output=std::move(next);return true;
}
inline const Enrollment* enrolled_peer(const std::vector<Enrollment>& entries,const std::string& address){
 for(const auto& e:entries)if(e.address==address)return &e;
 return nullptr;
}
}
