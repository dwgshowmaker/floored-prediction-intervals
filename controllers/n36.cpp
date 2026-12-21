#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
#ifdef _WIN32
#define EX extern "C" __declspec(dllexport)
#else
#define EX extern "C"
#endif
constexpr int K=24;
EX void ctl(int N,int T,int h,int lag,int dl,int reset,int rule,int path,int tau,int J,
 double rate,double floor,double*src,double*x,double*D,double*ref,double*out){
 #pragma omp parallel for num_threads(6) collapse(2) if(N*J>8)
 for(int a=0;a<N;a++)for(int j=0;j<J;j++){
  vector<double>w;
  for(int i=0;i<256;i++)w.push_back(src[i*J+j]);
  sort(w.begin(),w.end());
  double p[]={-w[12],w[243]},I[]={0.,0.};
  for(int t=0;t<T;t++){
   int ix=(a*T+t)*J+j,s=t-h-dl,k=t-h-lag;
   if(s>=0){
    double last=s<256?src[s*J+j]:x[ix-(h+dl+256)*J],z=x[ix-(h+dl)*J];
    w.erase(lower_bound(w.begin(),w.end(),last));w.insert(lower_bound(w.begin(),w.end(),z),z);
   }
   if(t<reset)continue;
   double *r=out+K*ix;
   r[14]=rate*max(abs(w.front()),abs(w.back()));
   if(k>=reset){
    int loc=K*(ix-(h+lag)*J);
    bool own=path<0||(k+h<=tau?path/2:k<tau?path%2:path!=4);
    if(path==4&&k<tau)own=true;
    for(int b=0;b<2;b++){
     double miss=(own?out:ref)[loc+12+b],d=miss-.05;
     if(rule==3&&out[loc+16+b]&&miss==0){d=0;r[18+b]=1;}
     p[b]+=r[14]*d;I[b]+=d;
    }
   }
   int n=256+max(0,k-reset+1);
   double g[2],b[2];
   for(int l=0;l<2;l++){
    double arg=I[l]*log(n)/(n*(2/3.141592653589793*(1-1/log(5000.))));
    g[l]=2*tan(clamp(arg,-1.56,1.56));b[l]=p[l]+g[l];
    if(abs(arg)>1.56)r[4]=1;
    if(abs(arg)>=3.141592653589793/2)r[9]=1;
    r[5+l]=p[l];r[7+l]=I[l];
   }
   double d=D[ix],L=d-b[0],U=d+b[1];r[10]=L;r[11]=U;r[20]=b[0]+b[1];
   r[3]=L>U;
   if(rule>=2){
    double kappa=max(0.,-r[20]/2);r[15]=kappa;
    p[0]+=kappa;p[1]+=kappa;
    L=d-(p[0]+g[0]);U=d+(p[1]+g[1]);
    if(L>U){r[21]=1;if(L-U>1e-10)r[21]=2;else L=U=(L+U)/2;}
    if(r[3]&&max(abs(L-(r[10]+r[11])/2),abs(U-(r[10]+r[11])/2))>1e-10)r[21]=2;
   }else if(L>U)L=U=rule?(L+U)/2:d;
   r[22]=U-L<=1e-10;r[23]=U==L;
   if(floor>0){
    r[16]=L>-floor;r[17]=U<floor;r[2]=r[16]||r[17];L=min(L,-floor);U=max(U,floor);
   }
   r[0]=L;r[1]=U;r[12]=x[ix]<L;r[13]=x[ix]>U;
  }
 }
}
// Site-level joint events, physical losses, and state means. No feedback here.
EX int reduce36(int N,int T,int J,double q,double*X,double*P,double*z,double*l,double*u,double*y,double*D,double*met,double*state,double*joint,double*runs){
 int err=0;
 #pragma omp parallel for num_threads(6) reduction(+:err)
 for(int i=0;i<N;i++){
  vector<int> cnt(J);
  for(int t=0;t<T;t++){
   int ix=i*T+t;auto a=met+16*ix;auto hist=joint+16*ix;
   for(int j=0;j<J;j++){
    int k=ix*J+j;auto x=X+k*K;auto p=P+k*K;double e=y[k];
    bool hits[4];
    for(int m=0;m<4;m++){
     double L=m==0?-q:m==1?x[0]:m==2&&q?min(x[0],-q):m==2?x[0]:p[0];
     double U=m==0?q:m==1?x[1]:m==2&&q?max(x[1],q):m==2?x[1]:p[1];
     if(!isfinite(U-L)||U<L)err++;
     double left=L*(L<0?l[k]:u[k]),right=U*(U<0?l[k]:u[k]);
     hits[m]=e>=left&&e<=right;
     a[4*m]+=hits[m];a[4*m+1]+=right-left;a[4*m+2]+=max({0.,left-e,e-right});a[4*m+3]+=e<left;
    }
    if((hits[1]&&!hits[2])||(q&&hits[0]&&(!hits[2]||!hits[3]))||(!q&&(hits[1]!=hits[3])))err++;
    for(int b=0;b<2;b++){
     auto v=b?p:x;auto st=state+(ix*2+b)*36;
     if(v[21]>1||!isfinite(v[20])||v[12]+v[13]+hits[1+2*b]!=1)err++;
     for(int r=0;r<K;r++)st[r]+=v[r];
     st[24]+=q&&v[0]==-q&&v[1]==q;
     st[25]+=q&&max(abs(v[0]+q),abs(v[1]-q))<=1e-10;
     st[26]+=v[5]+v[15];st[27]+=v[6]+v[15];
     st[28]+=v[20]<0;st[29]+=D[k]-z[k];st[30]+=v[15]>0;
     for(int r=0;r<4;r++)st[31+r]+=v[5+r]<0;
     st[35]+=v[1]-v[0]<=1e-10;
    }
    int E=q&&p[0]==-q&&p[1]==q;
    hist[(hits[2]+2*hits[3])*4+2*int(p[3])+E]++;
    cnt[j]=E?cnt[j]+1:0;runs[i*J+j]=max(runs[i*J+j],double(cnt[j]));
   }
  }
 }
 return err;
}
