#include "../engine/native/loopback_channel.hpp"
#include <cassert>
using namespace cpu_native;
int main(){
    auto h=header(1,1024);assert(h[11]==1&&h[18]==4&&h[19]==0);
    validate(h,1,1024);
    for(int i:{0,11,19,51}){
        auto bad=h;bad[i]^=1;bool rejected=false;
        try{validate(bad,1,1024);}catch(const std::runtime_error&){rejected=true;}
        assert(rejected);
    }
    for(std::size_t n:{std::size_t(0),max_frame+1}){
        bool rejected=false;try{header(0,n);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    }
    int fd[2];assert(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0);
    bool rejected=false;try{Channel ch(fd[0],false);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
    close(fd[0]);unsigned char b=0;rejected=false;
    try{read_exact(fd[1],&b,1,Clock::now()+std::chrono::seconds(1));}catch(const std::runtime_error&){rejected=true;}
    assert(rejected);close(fd[1]);
}
