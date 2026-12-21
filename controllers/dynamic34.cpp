#include <algorithm>
#include <cmath>
using namespace std;
// Rolling HR. Regularize innovation normal equations only, relative to trace.
static bool solve(double a[][62],int d,bool reg){
 double tr=0;
 for(int i=0;i<d;i++)tr+=a[i][i];
 if(reg)for(int i=0;i<d;i++)a[i][i]+=1e-9*tr/d;
 for(int i=0;i<d;i++){
  if(a[i][i]<=1e-14*tr)return false;
  for(int k=i+1;k<=d;k++)a[i][k]/=a[i][i];
  for(int j=i+1;j<d;j++)
   for(int k=i+1;k<=d;k++)a[j][k]-=a[j][i]*a[i][k];
 }
 for(int i=d-1;i>=0;i--)for(int j=i+1;j<d;j++)a[i][d]-=a[i][j]*a[j][d];
 return true;
}
static double hr(double*y,int h,bool &ok){
 int p=max(8,h+4),q=h-1;
 double mean=0,e[256],z[256],a[61][62]={},b[61][62]={};
 for(int i=0;i<256;i++)mean+=y[i]/256;
 for(int i=0;i<256;i++)z[i]=y[i]-mean;
 // All lagged cross products from shifted neighboring windows.
 for(int i=0;i<=p;i++)for(int j=0;j<=p;j++){
  if(i&&j)a[i][j]=a[i-1][j-1]+z[255-p+i]*z[255-p+j]-z[i-1]*z[j-1];
  else for(int k=0;k<256-p;k++)a[i][j]+=z[k+i]*z[k+j];
 }
 if(!solve(a,p,true)){ok=false;return mean;}
 for(int i=p;i<256;i++){
  e[i]=z[i];for(int j=0;j<p;j++)e[i]-=a[j][p]*z[i-p+j];
 }
 int n=256-p-q;
 for(int i=0;i<q;i++){
  for(int j=0;j<q;j++){
   if(i&&j)b[i][j]=b[i-1][j-1]+e[255-q+i]*e[255-q+j]-e[p+i-1]*e[p+j-1];
   else for(int k=p;k<p+n;k++)b[i][j]+=e[k+i]*e[k+j];
  }
  for(int k=p;k<p+n;k++){b[i][q]+=e[k+i];b[i][h]+=e[k+i]*z[k+q];}
  b[q][i]=b[i][q];
 }
 // center for unpenalized intercept
 double avg=0,s[60];for(int k=p+q;k<256;k++)avg+=z[k]/n;
 for(int i=0;i<q;i++){
  s[i]=b[i][q]/n;
  for(int j=0;j<q;j++)b[i][j]-=s[i]*b[q][j];
  b[i][q]=b[i][h]-s[i]*avg*n;
 }
 if(!solve(b,q,true)){ok=false;return mean;}
 for(int i=0;i<q;i++)avg-=s[i]*b[i][q];
 return mean+avg;
}
#ifdef _WIN32
#define DYN_EXPORT extern "C" __declspec(dllexport)
#else
#define DYN_EXPORT extern "C"
#endif
DYN_EXPORT void dyn(int N,int T,int J,int h,int j,int step,double*hist,double*x,double*past,double*out){
 #pragma omp parallel for num_threads(6) if(N*J>8) collapse(2)
 for(int n=0;n<N;n++)for(int l=0;l<J;l++){
  double y[1024],a[61][62]={},mu=0;
  auto at=[&](int k,int i){return k<256?hist[(k*4+i)*J+l]:x[((n*T+k-256)*4+i)*J+l];};
  auto update=[&](int k,int sign){
   double w[5]={1};for(int i=0;i<=j;i++)w[i+1]=at(k,i);
   for(int i=0;i<=j;i++)for(int m=0;m<=j+1;m++)a[i][m]+=sign*w[i]*w[m];
  };
  for(int i=0;i<256;i++){y[i]=at(i,j);update(i,1);}
  double b[61][62]={};bool good=true;
  for(int t=0;t<T;t++){
   int k=max(0,t-h+1),ix=(n*T+t)*J+l;
   if(k){y[255+k]=at(255+k,j);update(k-1,-1);update(k+255,1);}
   bool refresh=!t||(k&&((k-1)%step==0)),ok=true;
   if(h==1)mu=a[0][1]/256;
   else if(refresh)mu=hr(y+k,h,ok);
   if(!t||k){
    for(int i=0;i<=j;i++)for(int m=0;m<=j+1;m++)b[i][m]=a[i][m];
    good=solve(b,j+1,false);
   }
   double v=mu;
   if(good&&j){v=b[0][j+1];for(int i=0;i<j;i++)v+=past[i*N*T*J+ix]*b[i+1][j+1];}
   auto u=out+ix*5;
   u[0]=(v+mu)/2;u[1]=mu;u[2]=v;u[3]=good;u[4]=ok;
  }
 }
}
