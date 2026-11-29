/* Matched-size two-rank byte-exact ping-pong. No model or GPU. */
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp(const void *a,const void *b) {
    double x=*(const double*)a,y=*(const double*)b;
    return (x>y)-(x<y);
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    int rank,world;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&world);
    if(world!=2 || argc!=3) MPI_Abort(MPI_COMM_WORLD,2);
    int sizes[]={1024,1048576,8388608,33554432};
    for(int j=0;j<4;j++) {
        int n=sizes[j];
        unsigned char *a=malloc(n), *b=malloc(n);
        if(!a || !b) MPI_Abort(MPI_COMM_WORLD,3);
        uint32_t state=42;
        for(int i=0;i<n;i++) {state^=state<<13;state^=state>>17;state^=state<<5;a[i]=(unsigned char)state;}
        memset(b,0,n);
        double t[5];
        MPI_Barrier(MPI_COMM_WORLD);
        for(int i=0;i<7;i++) {
            double start=MPI_Wtime();
            if(rank==0) {
                MPI_Send(a,n,MPI_BYTE,1,0,MPI_COMM_WORLD);
                MPI_Recv(b,n,MPI_BYTE,1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(b,n,MPI_BYTE,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
                MPI_Send(b,n,MPI_BYTE,0,1,MPI_COMM_WORLD);
            }
            double dt=MPI_Wtime()-start;
            if(memcmp(a,b,n)!=0) MPI_Abort(MPI_COMM_WORLD,4);
            if(i>=2) t[i-2]=dt;
        }
        if(rank==0) {
            qsort(t,5,sizeof(double),cmp);
            printf("{\"mode\":\"%s\",\"trial\":%d,\"bytes_each_direction\":%d,\"median_rtt_seconds\":%.12g,\"min_rtt_seconds\":%.12g,\"max_rtt_seconds\":%.12g,\"roundtrip_payload_mib_per_second\":%.9g,\"all_roundtrips_exact\":true}\n",argv[1],atoi(argv[2]),n,t[2],t[0],t[4],2.0*n/1048576/t[2]);
            fflush(stdout);
        }
        free(a);free(b);
    }
    MPI_Finalize();
    return 0;
}
