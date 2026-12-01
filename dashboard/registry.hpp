#pragma once
#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <set>
namespace dashboard {
using Clock=std::chrono::steady_clock;
struct Inventory {std::string id,os; unsigned threads; std::uint64_t total,available;};
struct Totals {std::size_t nodes=0;std::uint64_t threads=0,total=0,available=0;};
struct NodeView {Inventory inventory; bool online; long long age_seconds; bool enabled;};
class Registry {
 struct Entry {Inventory inventory;Clock::time_point seen;};
 std::map<std::string,Entry> entries;
 mutable std::mutex mutex;
 std::set<std::string> disabled;
public:
 // Caller MUST verify peer identity and message integrity before invoking.
 bool record_verified(const Inventory& n,Clock::time_point now){
  std::lock_guard<std::mutex> lock(mutex);
  if(disabled.count(n.id)||n.id.empty()||n.id.size()>128||(n.os!="linux"&&n.os!="windows")||!n.threads||n.threads>4096||!n.total||n.total>(1ULL<<50)||n.available>n.total)return false;
  if(entries.find(n.id)==entries.end()&&entries.size()>=1024)return false;
  auto it=entries.find(n.id);if(it!=entries.end()&&now<it->second.seen)return false;
  entries.insert_or_assign(n.id,Entry{n,now});return true;
 }
 Totals totals(Clock::time_point now)const{
  std::lock_guard<std::mutex> lock(mutex);
  Totals t;for(const auto& pair:entries){const auto& e=pair.second;if(disabled.count(pair.first)||now<e.seen||now-e.seen>=std::chrono::seconds(15))continue;
   ++t.nodes;t.threads+=e.inventory.threads;t.total+=e.inventory.total;t.available+=e.inventory.available;
  }return t;
 }
 std::vector<NodeView> snapshot(Clock::time_point now)const{
  std::lock_guard<std::mutex> lock(mutex);std::vector<NodeView> out;
  for(const auto& pair:entries){const auto& e=pair.second;auto age=std::chrono::duration_cast<std::chrono::seconds>(now-e.seen).count();out.push_back({e.inventory,now>=e.seen&&age<15,age<0?0:age,!disabled.count(pair.first)});}return out;
 }
 bool set_enabled(const std::string& id,bool enabled){
  std::lock_guard<std::mutex> lock(mutex);
  if(!entries.count(id)&&!disabled.count(id))return false;
  if(enabled)disabled.erase(id);else {if(disabled.size()>=1024&&!disabled.count(id))return false;disabled.insert(id);}return true;
 }
 bool remove(const std::string& id){
  std::lock_guard<std::mutex> lock(mutex);
  if(!entries.count(id))return false;
  if(disabled.size()>=1024&&!disabled.count(id))return false;
  disabled.insert(id);entries.erase(id);return true;
 }
 // Retain offline inventory for one hour; never count it as online.
 void expire(Clock::time_point now){std::lock_guard<std::mutex> lock(mutex);for(auto it=entries.begin();it!=entries.end();){if(now>=it->second.seen&&now-it->second.seen>=std::chrono::hours(1))it=entries.erase(it);else ++it;}}
};
}
