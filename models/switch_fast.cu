// One block per forecast lead, one thread per origin and physical switch.
extern "C" __global__ void solve(const float *z, float *out, float *grad, int n) {
    int i=threadIdx.x, h=blockIdx.x;
    __shared__ float p[336],dp[336],a,left,right,norm;
    __shared__ int which[48],done;
    if(i==0){a=0;left=-16;right=16;done=0;}
    __syncthreads();
    const int base=(i*4+h)*n;
    for(int it=0;it<40;it++){
        float sum=0,ds=0;
        for(int j=0;j<n;j++){
            float w=1.f/(1.f+__expf((z[base+j]-a)/.12f));
            sum+=w;ds+=w*(1-w);
        }
        p[i]=sum;dp[i]=ds;
        __syncthreads();
        if(i<32){
            float f=0,g=0;
            for(int t=i;t<48;t+=32){
                int best=t*7;
                #pragma unroll
                for(int j=1;j<7;j++)if(p[t*7+j]<p[best])best=t*7+j;
                which[t]=best;
                f+=p[best];g+=dp[best];
            }
            for(int k=16;k;k>>=1){
                f+=__shfl_down_sync(0xffffffff,f,k);
                g+=__shfl_down_sync(0xffffffff,g,k);
            }
            if(i==0){
                float err=f-0.9f*(48*n);
                float step=.12f*err/fmaxf(g,1e-12f);
                if((fabsf(step)<1e-6f && fabsf(err)<.000001f*(48*n)) || it==39 || right-left<2e-6f){
                    done=1; norm=fmaxf(g,1e-12f); out[h]=a;out[4+h]=it+1;
                }else{
                    if(err<0) left=a; else right=a;
                    float b=a-step;
                    a=(it<12 && b>left && b<right && b!=a)?b:.5f*(left+right);
                }
            }
        }
        __syncthreads();
        if(done)break;
        __syncthreads();
    }
    for(int j=0;j<n;j++){
        float w=1.f/(1.f+__expf((z[base+j]-a)/.12f));
        grad[base+j]=(which[i/7]==i)?w*(1.f-w)/norm:0.f;
    }
}
