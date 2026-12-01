// All arithmetic uses FP32; compile without fast math or FMA contraction.
extern "C" __global__ void gather(const float* emb,const int* ids,float* x,int t){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<t*896)x[i]=emb[(long long)ids[i/896]*896+i%896];
}
extern "C" __global__ void rms(const float* x,const float* w,float* y,int t,float eps){
 int row=blockIdx.x,lane=threadIdx.x;__shared__ float a[128];float s=0;
 for(int j=lane;j<896;j+=128){float v=x[row*896+j];s+=v*v;}a[lane]=s;__syncthreads();
 for(int k=64;k;k>>=1){if(lane<k)a[lane]+=a[lane+k];__syncthreads();}
 float scale=1.0f/sqrtf(a[0]/896.0f+eps);for(int j=lane;j<896;j+=128)y[row*896+j]=x[row*896+j]*scale*w[j];
}
extern "C" __global__ void bias_rope(float* x,const float* b,const float* angles,int t,int heads,int pos){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t*heads*32)return;
 int j=i%32,h=(i/32)%heads,r=i/(heads*32),z=(r*heads+h)*64+j;
 float u=x[z]+b[h*64+j],v=x[z+32]+b[h*64+j+32];
 float c=angles[(pos+r)*64+j],s=angles[(pos+r)*64+j+32];
 x[z]=u*c-v*s;x[z+32]=v*c+u*s;
}
extern "C" __global__ void kv_store(const float* k,const float* v,const float* vb,float* K,float* V,int t,int pos){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<t*128){K[pos*128+i]=k[i];V[pos*128+i]=v[i]+vb[i%128];}
}
extern "C" __global__ void attention(const float* q,const float* K,const float* V,float* out,int t,int pos){
 int group=blockIdx.x,r=group/14,h=group%14,lane=threadIdx.x,kh=h/7,n=pos+r+1;
 __shared__ float part[64],score[2048];float qv=q[(r*14+h)*64+lane];
 for(int j=0;j<n;j++){
  part[lane]=qv*K[(j*2+kh)*64+lane];__syncthreads();
  for(int k=32;k;k>>=1){if(lane<k)part[lane]+=part[lane+k];__syncthreads();}
  if(lane==0)score[j]=part[0]*0.125f;__syncthreads();
 }
 if(lane==0){float mx=-3.402823466e38f;for(int j=0;j<n;j++)mx=fmaxf(mx,score[j]);float den=0;for(int j=0;j<n;j++){score[j]=expf(score[j]-mx);den+=score[j];}for(int j=0;j<n;j++)score[j]/=den;}
 __syncthreads();float z=0;for(int j=0;j<n;j++)z+=score[j]*V[(j*2+kh)*64+lane];out[(r*14+h)*64+lane]=z;
}
extern "C" __global__ void add(float* x,const float* y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=y[i];}
extern "C" __global__ void swiglu(float* g,const float* u,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=g[i];g[i]=v/(1.0f+expf(-v))*u[i];}}
