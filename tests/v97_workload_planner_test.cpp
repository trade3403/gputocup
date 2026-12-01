#include "../engine/native/v97_workload_planner.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
using namespace cpu_native;
int main(int argc,char**argv){
    try{
        if(argc==1){
            std::vector<WorkloadPlan> p={{"local",1,1,.103,true},{"head",2,1,.1,true},{"bad",5,1,.001,false},{"serial",1,2,.3,true},{"data",2,2,.2,true}};
            if(select_workload(p,1).name!="local"||select_workload(p,2).name!="data")return 1;
            p[0].seconds=.104;if(select_workload(p,1).name!="head")return 2;
            bool rejected=false;try{select_workload(p,3);}catch(const std::runtime_error&){rejected=true;}
            if(!rejected)return 3;
            std::cout<<"V97_PLANNER_PASS\n";return 0;
        }
        if(argc!=2)return 2;
        std::ifstream f(argv[1]);if(!f)return 2;std::vector<WorkloadPlan> p;WorkloadPlan x;int ok;
        while(f>>x.name>>x.nodes>>x.requests>>x.seconds>>ok){if(ok!=0&&ok!=1)return 2;x.feasible=ok;p.push_back(x);}
        if(!f.eof()||p.empty())return 2;
        for(size_t q:{1u,2u}){auto b=select_workload(p,q);std::cout<<std::setprecision(10)<<"V97_SELECTED requests="<<q<<" plan="<<b.name<<" nodes="<<b.nodes<<" seconds="<<b.seconds<<"\n";}
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
