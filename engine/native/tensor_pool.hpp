#pragma once
// CPU tensor storage prototype. Budget covers owned payload capacities only,
// not allocator metadata, process RSS, model weights outside the pool or kernel memory.
// Uninitialized memory: caller must write before reading/exporting.
// A lease is exclusive and may outlive the pool; no raw pointer may outlive its lease.
#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cpu_native {
class TensorPool {
public:
    static constexpr std::size_t alignment=64;
    struct Stats {
        std::size_t live=0,owned=0,peak_live=0,peak_owned=0;
        std::size_t allocations=0,reuses=0,evictions=0,rejections=0;
    };
private:
    struct Block {unsigned char* ptr=nullptr;std::size_t capacity=0;};
    struct State {
        const std::size_t budget,cache_slots;
        std::mutex mutex;
        std::vector<Block> idle;
        Stats stats{};
        State(std::size_t b,std::size_t slots):budget(b),cache_slots(slots){
            if(b<alignment||slots>4096)throw std::invalid_argument("pool limits");
            idle.reserve(slots);
        }
        ~State(){for(auto b:idle)std::free(b.ptr);}
        void drop(std::size_t i) noexcept{
            const auto b=idle[i];
            std::free(b.ptr);stats.owned-=b.capacity;
            idle[i]=idle.back();idle.pop_back();++stats.evictions;
        }
        void release(Block b) noexcept{
            std::lock_guard<std::mutex> lock(mutex);
            stats.live-=b.capacity;
            if(idle.size()<cache_slots)idle.push_back(b);
            else {std::free(b.ptr);stats.owned-=b.capacity;}
        }
    };
public:
    class Lease {
        friend class TensorPool;
        std::shared_ptr<State> state_;
        Block block_{};
        std::size_t size_=0;
        Lease(std::shared_ptr<State> s,Block b,std::size_t n) noexcept:
            state_(std::move(s)),block_(b),size_(n){}
    public:
        Lease()=default;
        Lease(const Lease&)=delete;Lease& operator=(const Lease&)=delete;
        Lease(Lease&& other) noexcept:
            state_(std::move(other.state_)),block_(std::exchange(other.block_,{})),
            size_(std::exchange(other.size_,0)){}
        Lease& operator=(Lease&& other) noexcept{
            if(this!=&other){reset();state_=std::move(other.state_);
                block_=std::exchange(other.block_,{});size_=std::exchange(other.size_,0);}
            return *this;
        }
        ~Lease(){reset();}
        void reset() noexcept{
            if(block_.ptr){state_->release(block_);block_={};size_=0;}
            state_.reset();
        }
        unsigned char* data() noexcept{return block_.ptr;}
        const unsigned char* data()const noexcept{return block_.ptr;}
        std::size_t size()const noexcept{return size_;}
        std::size_t capacity()const noexcept{return block_.capacity;}
        explicit operator bool()const noexcept{return block_.ptr!=nullptr;}
    };
private:
    std::shared_ptr<State> state_;
public:
    explicit TensorPool(std::size_t budget,std::size_t cache_slots=32):
        state_(std::make_shared<State>(budget,cache_slots)){}
    TensorPool(const TensorPool&)=delete;TensorPool& operator=(const TensorPool&)=delete;
    Lease acquire(std::size_t n){
        auto s=state_;
        std::lock_guard<std::mutex> lock(s->mutex);
        if(n==0)throw std::invalid_argument("empty tensor");
        if(n>std::numeric_limits<std::size_t>::max()-(alignment-1)){
            ++s->stats.rejections;throw std::bad_alloc();
        }
        const auto cap=(n+alignment-1)&~(alignment-1);
        if(cap>s->budget-s->stats.live){++s->stats.rejections;throw std::bad_alloc();}
        // Best fit among whole idle allocations, with at most 25% slack.
        // Avoid pinning a very large cached tensor for a small request.
        std::size_t best=s->idle.size();
        for(std::size_t i=0;i<s->idle.size();++i){
            const auto c=s->idle[i].capacity;
            if(c>=cap&&c-cap<=cap/4&&(best==s->idle.size()||c<s->idle[best].capacity))
                best=i;
        }
        Block b{};
        if(best<s->idle.size()){
            b=s->idle[best];s->idle[best]=s->idle.back();s->idle.pop_back();
            ++s->stats.reuses;
        }else{
            while(cap>s->budget-s->stats.owned){
                const auto i=static_cast<std::size_t>(std::max_element(s->idle.begin(),s->idle.end(),
                    [](Block a,Block b){return a.capacity<b.capacity;})-s->idle.begin());
                s->drop(i);
            }
            void* p=nullptr;
            if(posix_memalign(&p,alignment,cap)!=0){++s->stats.rejections;throw std::bad_alloc();}
            b={static_cast<unsigned char*>(p),cap};s->stats.owned+=cap;
            ++s->stats.allocations;
        }
        s->stats.live+=b.capacity;
        s->stats.peak_live=std::max(s->stats.peak_live,s->stats.live);
        s->stats.peak_owned=std::max(s->stats.peak_owned,s->stats.owned);
        return Lease(std::move(s),b,n);
    }
    void trim(){
        std::lock_guard<std::mutex> lock(state_->mutex);
        while(!state_->idle.empty())state_->drop(state_->idle.size()-1);
    }
    Stats stats()const{
        std::lock_guard<std::mutex> lock(state_->mutex);return state_->stats;
    }
};
}
