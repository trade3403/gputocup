#include "enrollment.hpp"
int main(){
 using namespace dashboard;
 std::string a="127.0.0.2 linux1 linux "+std::string(64,'A')+"\n",b="127.0.0.3 win1 windows "+std::string(64,'B')+"\n";
 std::vector<Enrollment> e;std::istringstream good(a+b);
 if(!parse_enrollments(good,e)||e.size()!=2||!enrolled_peer(e,"127.0.0.3")||enrolled_peer(e,"127.0.0.4"))return 1;
 for(auto bad:{a+a,a+"127.0.0.3 linux1 windows "+std::string(64,'B'),a+"127.0.0.3 win1 windows "+std::string(64,'A')}){std::istringstream s(bad);if(parse_enrollments(s,e))return 2;}
 return 0;
}
