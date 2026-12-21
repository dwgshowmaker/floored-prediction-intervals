#include <array>
#include <cstdint>
using R=std::array<double,3>;
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void simulate(int n,int length,int burn,int sub,double dt,double param,const double* x,double* out) {
    auto f=[=](R u){return R{-u[1]-u[2],u[0]+.2*u[1],.2+u[2]*(u[0]-param)};};
    auto add=[](R a,R v,double b){for(int j=0;j<3;j++)a[j]+=v[j]*b;return a;};
    for(int i=0;i<n;i++){
        R u={x[3*i],x[3*i+1],x[3*i+2]};
        for(int s=1;s<=burn+length*sub;s++){
            R k=f(u),l=f(add(u,k,dt/2)),m=f(add(u,l,dt/2)),r=f(add(u,m,dt));
            for(int j=0;j<3;j++)u[j]+=dt/6*(k[j]+2*l[j]+2*m[j]+r[j]);
            if(s>burn&&(s-burn)%sub==0)
                for(double a:u)*out++=a;
        }
    }
}
