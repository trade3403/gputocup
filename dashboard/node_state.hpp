#pragma once
#include <set>
#include <string>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
namespace dashboard {
inline bool valid_state_id(const std::string& id){return !id.empty()&&id.size()<=128&&id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")==std::string::npos;}
inline bool load_node_state(const std::string& path,std::set<std::string>& out){
 int fd=open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);if(fd<0)return errno==ENOENT;
 struct stat st{};if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_uid!=geteuid()||(st.st_mode&077)||st.st_size>132096){close(fd);return false;}
 std::string data;char buf[4096];ssize_t n;while((n=read(fd,buf,sizeof buf))>0){data.append(buf,n);if(data.size()>132096){close(fd);return false;}}close(fd);if(n<0)return false;
 std::set<std::string> next;size_t pos=0;while(pos<data.size()){auto end=data.find('\n',pos);if(end==std::string::npos)return false;auto id=data.substr(pos,end-pos);if(!valid_state_id(id)||!next.insert(id).second||next.size()>1024)return false;pos=end+1;}out.swap(next);return true;
}
inline bool save_node_state(const std::string& path,const std::set<std::string>& ids){
 std::string data;for(const auto& id:ids){if(!valid_state_id(id))return false;data+=id+"\n";}
 std::string tmp=path+".tmp.XXXXXX";int fd=mkstemp(tmp.data());if(fd<0)return false;
 size_t pos=0;bool ok=true;while(pos<data.size()){auto n=write(fd,data.data()+pos,data.size()-pos);if(n<0&&errno==EINTR)continue;if(n<=0){ok=false;break;}pos+=n;}
 if(fsync(fd))ok=false;if(close(fd))ok=false;
 if(ok&&rename(tmp.c_str(),path.c_str())==0)return true;
 unlink(tmp.c_str());return false;
}
}
