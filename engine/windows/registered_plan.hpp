#pragma once
#include "../native/multinode_planner.hpp"
#include <string>
#include <sstream>
#include <set>
namespace cpu_native {
struct RegisteredNode {std::string id;uint64_t cores,total,available;};
inline RegisteredNode parse_registered_inventory(const std::string& id,const std::string& payload){
 if(id.empty()||payload.size()>128)throw std::invalid_argument("inventory");
 std::istringstream in(payload);std::string a,b,c,extra;
 if(!(in>>a>>b>>c)||(in>>extra))throw std::invalid_argument("inventory shape");
 auto number=[](const std::string& s)->uint64_t{
 if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("inventory number");
 return std::stoull(s);};
 RegisteredNode n{id,number(a),number(b),number(c)};
 if(!n.cores||!n.total||!n.available||n.available>n.total)throw std::invalid_argument("inventory bounds");
 return n;
}
struct RegisteredAssignment {std::string id;size_t rank,begin,end;};
inline std::vector<RegisteredAssignment> plan_registered(const std::vector<RegisteredNode>& nodes,std::vector<NodeProfile> profiles,const std::vector<double>& links){
 if(nodes.size()!=profiles.size())throw std::invalid_argument("profile count");
 std::set<std::string> ids;
 for(size_t i=0;i<nodes.size();++i){const auto& n=nodes[i];
 if(n.id.empty()||!ids.insert(n.id).second||!n.cores||!n.available||n.available>n.total)throw std::invalid_argument("node");
 profiles[i].budget=n.available/4*3;}
 auto plan=plan_nodes(profiles,links);
 std::vector<RegisteredAssignment> out;
 for(size_t i=0;i<nodes.size();++i)out.push_back({nodes[i].id,i,i?plan.ends[i-1]:0,plan.ends[i]});
 return out;
}
}
