// Runtime Qwen dimensions. FP32 weights, activations and KV; no fast math.
extern "C" __global__ void gather(const float* emb,const int* ids,float* x,int t,int d){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<t*d)x[i]=emb[(long long)ids[i/d]*d+i%d];
}
extern "C" __global__ void rms(const float* x,const float* w,float* y,int t,int d,float eps){
 int row=blockIdx.x,lane=threadIdx.x;__shared__ float a[128];float s=0;
 for(int j=lane;j<d;j+=128){float v=x[row*d+j];s+=v*v;}a[lane]=s;__syncthreads();
 for(int k=64;k;k>>=1){if(lane<k)a[lane]+=a[lane+k];__syncthreads();}
 float scale=1.0f/sqrtf(a[0]/float(d)+eps);for(int j=lane;j<d;j+=128)y[row*d+j]=x[row*d+j]*scale*w[j];
}
extern "C" __global__ void bias_rope(float* x,const float* b,const float* angles,int t,int heads,int a,int pos){
 int half=a/2,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t*heads*half)return;
 int j=i%half,h=(i/half)%heads,r=i/(heads*half),z=(r*heads+h)*a+j;
 float u=x[z]+b[h*a+j],v=x[z+half]+b[h*a+j+half];
 float c=angles[(pos+r)*a+j],s=angles[(pos+r)*a+j+half];x[z]=u*c-v*s;x[z+half]=v*c+u*s;
}
extern "C" __global__ void kv_store(const float* k,const float* v,const float* vb,float* K,float* V,int t,int width,int pos){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<t*width){K[pos*width+i]=k[i];V[pos*width+i]=v[i]+vb[i%width];}
}
// a must be 64 or 128 (power of two); launch a lanes. Context <=4096.
extern "C" __global__ void attention(const float* q,const float* K,const float* V,float* out,int t,int pos,int heads,int kvheads,int a){
 int group=blockIdx.x,r=group/heads,h=group%heads,lane=threadIdx.x,kh=h/(heads/kvheads),n=pos+r+1;
 __shared__ float score[4096]; int warp=lane/32, wlane=lane%32, nw=a/32;
 for(int j=warp;j<n;j+=nw){float s=0;for(int d=wlane;d<a;d+=32)s+=q[(r*heads+h)*a+d]*K[(j*kvheads+kh)*a+d];for(int d=16;d;d>>=1)s+=__shfl_down_sync(0xffffffff,s,d);if(!wlane)score[j]=s/sqrtf(float(a));}
 __syncthreads();
 __shared__ float reduce[128];
 float mx=-3.402823466e38f;for(int j=lane;j<n;j+=a)mx=fmaxf(mx,score[j]);
 reduce[lane]=mx;__syncthreads();
 for(int k=a/2;k;k>>=1){if(lane<k)reduce[lane]=fmaxf(reduce[lane],reduce[lane+k]);__syncthreads();}
 mx=reduce[0];__syncthreads();
 float den=0;for(int j=lane;j<n;j+=a){float e=expf(score[j]-mx);score[j]=e;den+=e;}
 reduce[lane]=den;__syncthreads();
 for(int k=a/2;k;k>>=1){if(lane<k)reduce[lane]+=reduce[lane+k];__syncthreads();}
 den=reduce[0];for(int j=lane;j<n;j+=a)score[j]/=den;
 __syncthreads();float z=0;for(int j=0;j<n;j++)z+=score[j]*V[(j*kvheads+kh)*a+lane];out[(r*heads+h)*a+lane]=z;
}
extern "C" __global__ void add(float* x,const float* y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=y[i];}
extern "C" __global__ void swiglu(float* g,const float* u,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=g[i];g[i]=v/(1.0f+expf(-v))*u[i];}}

// One warp per output row; exact BF16 bit expansion, FP32 arithmetic.
extern "C" __global__ void compact_project(const unsigned short* w,const float* x,float* y,int t,int k,int n){
 int lane=threadIdx.x&31, row=blockIdx.x*4+(threadIdx.x>>5), token=blockIdx.y;
 if(row>=n||token>=t)return;float sum=0;
 for(int j=lane;j<k;j+=32)sum+=__uint_as_float(unsigned(w[(long long)row*k+j])<<16)*x[(long long)token*k+j];
 for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);
 if(lane==0)y[(long long)token*n+row]=sum;
}
