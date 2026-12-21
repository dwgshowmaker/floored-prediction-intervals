#include <cmath>
#include <algorithm>
#include <immintrin.h>
using namespace std;
using V=double __attribute__((vector_size(64)));
static inline V load8(double *p){return _mm512_loadu_pd(p);}
static inline V bc(double x){return _mm512_set1_pd(x);}
template<int d,int L> static inline void ls(V (&a)[L][L],int& err,bool reg){
 V tr={};for(int i=0;i<d;i++)tr+=a[i][i];
 if(reg)for(int i=0;i<d;i++)a[i][i]+=1e-9*tr/d;
 for(int i=0;i<d;i++){
  if(_mm512_cmp_pd_mask(a[i][i],1e-14*tr,_CMP_LE_OQ))err++;
  for(int k=i+1;k<=d;k++)a[i][k]/=a[i][i];
  for(int j=i+1;j<d;j++)
   for(int k=i+1;k<=d;k++)a[j][k]-=a[j][i]*a[i][k];
 }
 for(int i=d-1;i>=0;i--)for(int j=i+1;j<d;j++)a[i][d]-=a[i][j]*a[j][d];
}
template<int h> static inline V ma(V*y,int&err){
 constexpr int p=max(8,h+4),q=h-1;
 V mean={},e[256],z[256],a[p+1][p+1],b[h+1][h+1];
 for(int i=0;i<256;i++)mean+=y[i]/256;
 for(int i=0;i<256;i++)z[i]=y[i]-mean;
 for(int i=0;i<=p;i++)a[0][i]=V{};
 for(int k=0;k<256-p;k++) {
  #pragma GCC unroll 21
  for(int i=0;i<=p;i++) a[0][i]+=z[k]*z[k+i];
 }
 for(int i=1;i<=p;i++){
  a[i][0]=a[0][i];
  for(int j=1;j<=p;j++)a[i][j]=a[i-1][j-1]+z[255-p+i]*z[255-p+j]-z[i-1]*z[j-1];
 }
 ls<p>(a,err,true);
 for(int i=p;i<256;i++){
  V v=z[i];
  #pragma GCC unroll 20
  for(int j=0;j<p;j++)v-=a[j][p]*z[i-p+j];
  e[i]=v;
 }
 constexpr int n=256-p-q;
 for(int i=0;i<q;i++) b[0][i]=b[i][q]=b[i][h]=V{};
 V avg={};
 for(int k=p;k<p+n;k++){
   avg+=z[k+q]/n;
   #pragma GCC unroll 15
   for(int i=0;i<q;i++){
    b[0][i]+=e[k+i]*e[k];b[i][q]+=e[k+i];b[i][h]+=e[k+i]*z[k+q];
   }
 }
 for(int i=1;i<q;i++){
   b[i][0]=b[0][i];
   for(int j=1;j<q;j++)b[i][j]=b[i-1][j-1]+e[255-q+i]*e[255-q+j]-e[p+i-1]*e[p+j-1];
 }
 V s[q];for(int j=0;j<q;j++)b[q][j]=b[j][q];
 for(int i=0;i<q;i++){
  s[i]=b[i][q]/n;
  for(int j=0;j<q;j++)b[i][j]-=s[i]*b[q][j];
  b[i][q]=b[i][h]-s[i]*avg*n;
 }
 ls<q>(b,err,true);
 for(int i=0;i<q;i++)avg-=s[i]*b[i][q];
 return mean+avg;
}
template<int j,int h> static void one(int B,int T,int J,int N,int n,int l,double*hist,double*x,double*past,int&err){
 V y[810],a[5][5]={},mu={},coef[j+2][j+2]={};
 int stride=N*T*J;
 for(int b=0;b<B;b++){
  auto at=[&](int k,int i){return load8(k<256?hist+(k*4+i)*J+l:x+(((b*N+n)*T+k-256)*4+i)*J+l);};
  auto update=[&](int k,int sign){
   V w[5];w[0]=bc(1);for(int i=0;i<=j;i++)w[i+1]=at(k,i);
   for(int i=0;i<=j;i++)for(int m=0;m<=j+1;m++)a[i][m]+=sign*w[i]*w[m];
  };
  for(auto&row:a)for(auto&v:row)v=V{};
  for(int i=0;i<256;i++){y[i]=at(i,j);update(i,1);}
  for(int t=0;t<T;t++){
   int k=max(0,t-h+1),ix=(b*4)*stride+(n*T+t)*J+l;
   if(k){y[255+k]=at(255+k,j);update(k-1,-1);update(k+255,1);}
   if(b&&t<T-15)continue;
   if(!t||k||b&&t==T-15){
    if constexpr(j==0)mu=a[0][1]/256;
    else{
      mu=ma<h>(y+k,err);
      for(int i=0;i<=j;i++)for(int m=0;m<=j+1;m++)coef[i][m]=a[i][m];
      ls<j+1>(coef,err,false);
    }
   }
   V v=mu;
   if constexpr(j!=0){v=coef[0][j+1];for(int i=0;i<j;i++)v+=load8(past+i*stride+ix)*coef[i+1][j+1];}
   _mm512_storeu_pd(past+j*stride+ix,(v+mu)/2);
  }
 }
}
#ifdef _WIN32
#define SCAN_EXPORT extern "C" __declspec(dllexport)
#else
#define SCAN_EXPORT extern "C"
#endif
SCAN_EXPORT int ac(int B,int N,int T,int J,double*hist,double*x,double*past){
 int err=0;
 #pragma omp parallel for collapse(2) reduction(+:err) schedule(static)
 for(int n=0;n<N;n++)for(int l=0;l<J;l+=8){
  one<0,1>(B,T,J,N,n,l,hist,x,past,err);
  one<1,4>(B,T,J,N,n,l,hist,x,past,err);
  one<2,8>(B,T,J,N,n,l,hist,x,past,err);
  one<3,16>(B,T,J,N,n,l,hist,x,past,err);
 }
 return err;
}
