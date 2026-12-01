#include "inventory_adapter.hpp"
#include "node_state.hpp"
#include <iostream>
int main(){
 using namespace dashboard;using namespace std::chrono;
 Registry r;auto t=Clock::now();const auto g=1ULL<<30;
 if(!r.record_verified({"a","linux",4,8*g,6*g},t))return 1;
 if(!r.record_verified({"b","windows",8,16*g,10*g},t))return 2;
 auto s=r.totals(t);if(s.nodes!=2||s.threads!=12||s.total!=24*g||s.available!=16*g)return 3;
 if(!r.record_verified({"a","linux",4,8*g,5*g},t+seconds(3)))return 4;
 if(r.record_verified({"a","linux",4,8*g,9*g},t+seconds(4)))return 5;
 if(r.record_verified({"a","linux",4,8*g,6*g},t))return 6;
 s=r.totals(t+seconds(15));if(s.nodes!=1||s.available!=5*g)return 7;
 r.expire(t+seconds(18));if(r.totals(t+seconds(18)).nodes)return 8;
 Registry adapter;
 if(!accept_verified_inventory(adapter,"enrolled-win","windows","8 17179869184 10737418240",t))return 9;
 for(auto bad:{"8 100 101","8 100 50 extra","-8 100 50","8  100 50","4294967297 100 50","8 18446744073709551616 50"})if(accept_verified_inventory(adapter,"enrolled-win","windows",bad,t))return 10;
 if(accept_verified_inventory(adapter,"","windows","8 100 50",t))return 11;
 if(adapter.totals(t).total!=17179869184ULL)return 12;
 auto views=r.snapshot(t+seconds(18));if(views.size()!=2||views[0].online||views[1].online||views[0].age_seconds!=15)return 13;
 r.expire(t+hours(2));if(!r.snapshot(t+hours(2)).empty())return 14;
 Registry controls;Inventory n{"node","linux",4,8*g,6*g};
 if(!controls.record_verified(n,t)||!controls.set_enabled("node",false)||controls.totals(t).nodes||controls.record_verified(n,t)||controls.snapshot(t)[0].enabled)return 15;
 if(!controls.set_enabled("node",true)||!controls.record_verified(n,t)||controls.totals(t).nodes!=1)return 16;
 if(!controls.remove("node")||!controls.snapshot(t).empty()||controls.record_verified(n,t))return 17;
 if(!controls.set_enabled("node",true)||!controls.record_verified(n,t))return 18;
 char dir[]="/tmp/dashboard-state-XXXXXX";if(!mkdtemp(dir))return 19;
 std::string path=std::string(dir)+"/policy";Registry persistent;
 persistent.configure_state({},[&](const auto& ids){return save_node_state(path,ids);});
 if(!persistent.record_verified(n,t)||!persistent.set_enabled("node",false))return 20;
 std::set<std::string> restored;if(!load_node_state(path,restored)||!restored.count("node"))return 21;
 Registry restarted;restarted.configure_state(restored,[](const auto&){return false;});
 if(restarted.record_verified(n,t)||restarted.set_enabled("node",true)||restarted.record_verified(n,t))return 22;
 unlink(path.c_str());rmdir(dir);
 std::cout<<"registry tests passed\n";
}
