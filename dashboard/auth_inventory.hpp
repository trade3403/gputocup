#pragma once
#include "inventory_adapter.hpp"
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/crypto.h>
#include <array>
#include <sys/socket.h>
namespace dashboard {
using Mac=std::array<unsigned char,32>;
inline bool io_exact(int fd,void* data,size_t n,bool send_data){
 auto p=static_cast<char*>(data);
 while(n){auto k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<=0)return false;p+=k;n-=static_cast<size_t>(k);}return true;
}
inline bool mac(const std::string& key,const std::string& message,Mac& out){
 unsigned n=0;return HMAC(EVP_sha256(),key.data(),static_cast<int>(key.size()),reinterpret_cast<const unsigned char*>(message.data()),message.size(),out.data(),&n)!=nullptr&&n==out.size();
}
// Dedicated enrolled peer session. Caller supplies identity from trusted enrollment,
// not from the untrusted payload or IP. No task execution in this inventory-only endpoint.
inline bool inventory_session(int fd,const std::string& key,const std::string& id,const std::string& os,Registry& registry){
 if(key.size()!=64||id.empty())return false;
 timeval timeout{3,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof timeout);setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof timeout);
 std::string a(32,'\0'),b(32,'\0');Mac proof{},received{};
 if(!io_exact(fd,a.data(),32,false)||RAND_bytes(reinterpret_cast<unsigned char*>(b.data()),32)!=1)return false;
 if(!mac(key,"GPUCPU/1 server "+a+b,proof)||!io_exact(fd,b.data(),32,true)||!io_exact(fd,proof.data(),32,true)||!io_exact(fd,received.data(),32,false)||!mac(key,"GPUCPU/1 worker "+a+b,proof))return false;
 unsigned char ack=CRYPTO_memcmp(proof.data(),received.data(),32)==0?1:0;
 if(!io_exact(fd,&ack,1,true)||!ack)return false;
 unsigned char len=0;if(!io_exact(fd,&len,1,false)||!len||len>128)return false;
 std::string payload(len,'\0');
 if(!io_exact(fd,payload.data(),len,false)||!io_exact(fd,received.data(),32,false)||!mac(key,"GPUCPU/1 inventory "+a+b+payload,proof)||CRYPTO_memcmp(proof.data(),received.data(),32)!=0)return false;
 if(!accept_verified_inventory(registry,id,os,payload,Clock::now()))return false;
 return mac(key,"GPUCPU/1 receipt "+a+b+payload,proof)&&io_exact(fd,proof.data(),32,true);
}
}
