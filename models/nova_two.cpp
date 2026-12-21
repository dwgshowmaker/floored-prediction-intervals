#include <array>
#include <algorithm>
using S=std::array<double,72>;
inline S f(const S& x,double forcing){
    S z;
    for(int k=0;k<8;k++){
        double t=0;
        for(int j=0;j<8;j++) t+=x[8+8*k+j];
        z[k]=(x[(k+1)%8]-x[(k+6)%8])*x[(k+7)%8]-x[k]+forcing-t;
    }
    for(int j=0;j<64;j++)
        z[8+j]=-100*x[8+(j+1)%64]*(x[8+(j+2)%64]-x[8+(j+63)%64])-10*x[8+j]+x[j/8];
    return z;
}
inline S add(S x,const S& v,double dt){
    for(int j=0;j<72;j++) x[j]+=dt*v[j];
    return x;
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void simulate(int n,int length,int burn,int sub,double dt,double param,const double* x,double* out) {
    for(int i=0;i<n;i++){
        S u;
        std::copy_n(x+72*i,72,u.begin());
        for(int s=1;s<=burn+length*sub;s++){
            S k=f(u,param),l=f(add(u,k,dt/2),param),m=f(add(u,l,dt/2),param),r=f(add(u,m,dt),param);
            for(int j=0;j<72;j++)u[j]+=dt/6*(k[j]+2*l[j]+2*m[j]+r[j]);
            if(s>burn&&(s-burn)%sub==0)
                for(double a:u)*out++=a;
        }
    }
}
