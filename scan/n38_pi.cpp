#include <cmath>
#include <algorithm>
using namespace std;
struct Band{
 double a,b;
 Band hull(double q)const{return {min(-q,a),max(q,b)};}
 bool hit(double y)const{return y>=a&&y<=b;}
};
struct State{
 double p[2],I[2],k;
 Band issue(double d,double logn,double den,bool B,double &width,double &integ,bool&cross){
   double g[2];
   for(int i=0;i<2;i++)g[i]=2*tan(clamp(I[i]*logn/den,-1.56,1.56));
   double l=p[0]+g[0],u=p[1]+g[1];width=l+u;integ=g[0]+g[1];
   Band z={d-l,d+u};cross=z.a>z.b;
   if(B){
      double corr=max(0.,-width/2);k+=corr;p[0]+=corr;p[1]+=corr;
      z={d-(p[0]+g[0]),d+(p[1]+g[1])};
      if(z.a>z.b)z.a=z.b=(z.a+z.b)/2;
   }else if(cross)z.a=z.b=d;
   return z;
 }
};
struct Iss {Band x,p;bool stop[2];};
constexpr int M=21,D=21;
#ifdef _WIN32
#define SCAN_EXPORT extern "C" __declspec(dllexport)
#else
#define SCAN_EXPORT extern "C"
#endif
SCAN_EXPORT double simulate(int nb,int N,int TT,int H,int B,int fine,int which,
 double rho,double*hist,double*par,double*q,double*x,double*e,double*l,double*u,double*ac,
 double*out,double*info,double*site){
 const int J=64,T=H+16;
 const double c=2/3.141592653589793*(1-1/log(5000.));
 double error=0;
 #pragma omp parallel for collapse(3) schedule(static) reduction(max:error)
 for(int m=0;m<2;m++)for(int j=0;j<2;j++)for(int i=0;i<N;i++){
  int h=8<<j;
  double ln[532],den[532];
  for(int t=0;t<H+h;t++){int n=256+max(0,t-h+1);ln[t]=log(n);den[t]=n*c;}
  for(int a=0;a<J;a++){
   double w[256],suffix[257]={},peak=0,sy=0,sty=0;
   for(int k=255;k>=0;k--){
    w[k]=hist[(k*4+j+2)*J+a];suffix[k]=max(suffix[k+1],abs(w[k]));
   }
   for(int k=0;k<256;k++){sy+=w[k];sty+=k*w[k];}
   sort(w,w+256);
   State A={{-w[12],w[243]},{0.,0.},0},P=A;
   double*pa=par+((j+2)*J+a)*2;
   double g=pa[0],lv=pa[1],f=q[j+2],rawS[2]={},rawW[2]={},effS[2]={},effW[2]={};
   Iss old[513];double pre[9]={};
   auto step=[&](int b,int t,State &xx, State &pp,double &mx,double &sum,double&timeSum,double&level,
                 double*S,double*W,double*Se,double*We){
    int s=t-h,k=max(0,s+1),n=256+k;
    int ix=((b*N+i)*TT+TT-T+t);
    int loc=(ix*4+j+2)*J+a;
    if(s>=0){
     auto z=old[s];double y=x[loc-h*4*J];
     if(s>=256){mx=0;for(int j0=0;j0<256;j0++)mx=max(mx,abs(x[loc-(h+j0)*4*J]));}
     else mx=max(mx,abs(y));
     double eta=rho*max(s>=256?0.:suffix[s+1],mx);
     for(int r=0;r<2;r++){
       double ex=(r?y>z.x.b:y<z.x.a),ep=(r?y>z.p.b:y<z.p.a);
       double dx=ex-.05,dp=B&&z.stop[r]&&!ep?0.:ep-.05;
       xx.p[r]+=eta*dx;xx.I[r]+=dx;pp.p[r]+=eta*dp;pp.I[r]+=dp;
       if(fine){S[r]+=ex-ep;W[r]+=eta*(ex-ep);Se[r]+=dx-dp;We[r]+=eta*(dx-dp);}
     }
     if(m){level+=g*(y-level);sum+=y;timeSum+=(255+k)*y;}
    }
    double d;
    if(m){
     double slope=(timeSum-(n-1)*sum/2)*12/(n*(n*n-1));
     d=level+slope*.5*(h-1+(1-pow(1-g,n))/g);
    }else d=ac[(((b*2+j)*N+i)*T+t)*J+a];
    double wx,wp,gx,gp;bool cx,cp;double prev=xx.k-pp.k;
    Band X=xx.issue(d,ln[t],den[t],B,wx,gx,cx);
    Band U=pp.issue(d,ln[t],den[t],B,wp,gp,cp);
    Band F=U.hull(f),V=X.hull(f),O={-f,f};
    int ix2=(ix*2+j)*J+a;double L=l[ix2],R=u[ix2],target=e[ix2],z=x[loc];
    auto inv=[&](double v){return v*(v<0?L:R);};
    auto wid=[&](Band r){return inv(r.b)-inv(r.a);};
    if(t<H){
     old[t]={X,F,{U.a>-f,U.b<f}};
     if(t<=H-h){
       pre[6]+=wid(X);pre[7]+=wid(V);pre[8]+=wid(F);
       if(t>H-2*h){
          pre[0]+=X.hit(z);pre[1]+=F.hit(z);
          pre[2]+=wid(O);pre[3]+=wid(X);pre[4]+=wid(V);pre[5]+=wid(F);
       }
     }
    }else{
      int jx=((b*2+m)*2+j)*N+i;
      double *res=out+jx*M;
      Band bands[]={O,X,V,F};
      for(int v=0;v<4;v++){
         auto r=bands[v];double low=inv(r.a),up=inv(r.b);
         res[v]+=r.hit(z);res[4+v]+=up-low;res[8+v]+=max({0.,low-target,target-up});
         if(fine&&which){auto ss=site+((jx*16+t-H)*J+a)*8;ss[2*v]=low;ss[2*v+1]=up;}
      }
    }
    if(fine){
      double tol=1e-10;
      bool contain=F.a>=V.a-tol&&F.b<=V.b+tol;
      bool raw=true,eff=true;
      for(int k=0;k<2;k++){
       raw&=S[k]>=-1e-12&&W[k]>=-1e-12;
       eff&=Se[k]>=-1e-12&&We[k]+prev>=-1e-12;
       error=max({error,abs(xx.I[k]-pp.I[k]-Se[k]),abs(xx.p[k]-pp.p[k]-We[k]-xx.k+pp.k)});
      }
      bool suff=eff&&(B?!cp&&!cx:!cp||(d>=V.a&&d<=V.b));
      double wt=We[0]+We[1],delta=wt+2*prev+gx-gp;
      error=max(error,abs(wx-wp-delta));if(suff&&!contain)error=1;
      bool v=V.hit(z),p=F.hit(z),wonly=v&&!p,ponly=p&&!v;
      int jx=(((b*2+m)*2+j)*N+i)*2+(t>=H);
      double *rec=info+jx*D;
      double vals[D]={double(contain),double(raw),double(eff),double(suff),double(cx),double(cp),
        double(wonly),double(ponly),double(!suff&&wonly),double(!suff&&ponly),
        double(!contain&&wonly),double(!contain&&ponly),W[0]+W[1],wt,wt+2*prev,wx-wp,
        (X.b-X.a)-(U.b-U.a),wid(V)-wid(F),double(v)-double(p),double(raw&&!contain),double(!suff)};
      for(int r=0;r<D;r++)rec[r]+=vals[r];
    }
   };
   for(int t=0;t<H;t++)step(0,t,A,P,peak,sy,sty,lv,rawS,rawW,effS,effW);
   for(int b=0;b<nb;b++){
    auto X=A,F=P;double mx=peak,sum=sy,ts=sty,level=lv,s[2],w0[2],se[2],we[2];
    for(int k=0;k<2;k++){s[k]=rawS[k];se[k]=effS[k];w0[k]=rawW[k];we[k]=effW[k];}
    auto res=out+(((b*2+m)*2+j)*N+i)*M;
    for(int r=0;r<9;r++)res[12+r]+=pre[r];
    for(int t=H;t<H+h;t++)step(b,t,X,F,mx,sum,ts,level,s,w0,se,we);
   }
  }
 }
 return error;
}
