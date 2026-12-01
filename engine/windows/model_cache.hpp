#pragma once
#include <filesystem>
#include <fstream>
#include <array>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <algorithm>
namespace cpu_native {
namespace fs=std::filesystem;
inline bool valid_weight_name(const std::string& name){
 return !name.empty()&&name.size()<180&&name.front()!='.'&&name.find("..")==std::string::npos&&name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._")==std::string::npos;
}
// Caller supplies a cryptographic verifier bound to an authenticated manifest.
template<class Receive,class Verify>
bool cache_weight(const fs::path& root,const std::string& name,uint64_t bytes,Receive receive,Verify verify){
 if(!valid_weight_name(name)||!bytes||bytes>(1ULL<<34))throw std::invalid_argument("weight manifest");
 fs::create_directories(root);auto dest=root/name;auto temp=root/(name+".partial");
 if(fs::is_symlink(dest)||fs::is_symlink(temp))throw std::runtime_error("cache symlink");
 if(fs::is_regular_file(dest)&&fs::file_size(dest)==bytes&&verify(dest))return false;
 if(fs::space(root).available<bytes)throw std::runtime_error("cache disk budget");
 try{
 std::ofstream out(temp,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("cache open");
 std::array<char,65536> buffer{};uint64_t left=bytes;
 while(left){size_t n=static_cast<size_t>(std::min<uint64_t>(left,buffer.size()));if(!receive(buffer.data(),n)||!out.write(buffer.data(),n))throw std::runtime_error("cache transfer");left-=n;}
 out.close();if(!out||!verify(temp))throw std::runtime_error("cache integrity");
 #ifdef _WIN32
 if(fs::exists(dest))fs::remove(dest);
 #endif
 fs::rename(temp,dest);return true;
 }catch(...){std::error_code ec;fs::remove(temp,ec);throw;}
}
}
