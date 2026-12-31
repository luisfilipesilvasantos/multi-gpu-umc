#include <stdio.h>
#include <cuda.h>
int main(){
    cuInit(0);
    int n=0; cuDeviceGetCount(&n);
    printf("Device count: %d\n",n);
    for(int i=0;i<n;i++){
        CUdevice d; char name[256];
        cuDeviceGet(&d,i);
        cuDeviceGetName(name,256,d);
        size_t tot=0,free=0;
        cuMemGetInfo(&free,&tot);
        printf("  [%d] %s  total=%zu free=%zu\n",i,name,tot,free);
    }
    return 0;
}
