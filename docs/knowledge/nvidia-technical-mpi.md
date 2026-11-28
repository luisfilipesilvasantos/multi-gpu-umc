# CUDA-Aware MPI - NVIDIA Technical Blog
**Source:** An Introduction to CUDA-Aware MPI _ NVIDIA Technical Blog.pdf

## Overview
CUDA-Aware MPI enables direct GPU-to-GPU communication without staging through host memory, providing significant performance benefits for multi-GPU applications.

## CUDA-Aware MPI Fundamentals

### Traditional MPI vs CUDA-Aware MPI

#### Traditional MPI Communication
```c
// Traditional approach - staging through host
float* h_data = malloc(size);
float* d_data;
cudaMalloc(&d_data, size);

// CPU as intermediary
cudaMemcpy(h_data, d_data, size, cudaMemcpyDeviceToHost);
MPI_Send(h_data, size, MPI_FLOAT, dest, tag, MPI_COMM_WORLD);

// Receive and copy to GPU
MPI_Recv(h_data, size, MPI_FLOAT, src, tag, MPI_COMM_WORLD);
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);
```

#### CUDA-Aware MPI Communication
```c
// Direct GPU-to-GPU communication
float* d_data;
cudaMalloc(&d_data, size);

// Direct GPU communication - no CPU staging
MPI_Send(d_data, size, MPI_FLOAT, dest, tag, MPI_COMM_WORLD);
MPI_Recv(d_data, size, MPI_FLOAT, src, tag, MPI_COMM_WORLD);
```

### Performance Benefits
| Communication Type | Bandwidth | Latency | Notes |
|-------------------|-----------|---------|-------|
| Traditional MPI | 2-4 GB/s | High | CPU staging bottleneck |
| CUDA-Aware MPI | 20-100 GB/s | Low | Direct P2P when NVLink |
| CPU staging (PCIe) | 4-5 GB/s | High | IOH bottleneck |

## Implementation Requirements

### Library Support
1. **OpenMPI 4.0+** with CUDA support
2. **MVAPICH2-GDR** for InfiniBand GPU Direct RDMA
3. **NVIDIA NCCL** for collective operations

### Environment Setup
```bash
# Enable CUDA support in MPI
export OMPI_MCA_btl_vader_use_cuda=1
export UCX_TLS=sm,cuda,sm cuda_copy,rdma

# GPU-aware communication
mpirun --mca btl_vader_use_cuda 1 ./application
```

### Memory Registration
CUDA-Aware MPI requires explicit memory registration:
```c
// Register GPU memory for direct transfer
int flag;
cudaPointerGetAttributes(&attrs, d_data);
MPI_Win_create(d_data, size, size, info, MPI_INFO_NULL, &win);
```

## UMC v4 Integration Concepts

### Model Sharding with MPI
```c
// UCT (Unified Communication Transport) pattern
typedef struct {
    void* device_ptr;
    int device_id;
    size_t size;
} UMC_GPU_BUFFER;

// Direct GPU-to-GPU communication
int umc_mpi_send(UMC_GPU_BUFFER* buf, int dest_rank) {
    return MPI_Send(buf->device_ptr, buf->size, MPI_BYTE, 
                    dest_rank, 0, MPI_COMM_WORLD);
}

int umc_mpi_recv(UMC_GPU_BUFFER* buf, int src_rank, int device_id) {
    // Ensure target GPU is set
    cudaSetDevice(device_id);
    return MPI_Recv(buf->device_ptr, buf->size, MPI_BYTE,
                    src_rank, 0, MPI_COMM_WORLD);
}
```

### Memory Pool Integration
```c
// Per-GPU memory pools with MPI support
typedef struct {
    cudaMemPool_t pool;
    int device_id;
    MPI_Win win;          // One-sided communication window
    void* registered_base; // Base pointer for RMA
} UMC_MPI_POOL;

// Create pooled memory with RMA support
UMC_MPI_POOL* create_mpi_pool(int device, size_t total_size) {
    cudaSetDevice(device);
    UMC_MPI_POOL* pool = malloc(sizeof(UMC_MPI_POOL));
    
    cudaMemPoolCreate(&pool->pool, 0);
    pool->device_id = device;
    
    // Register memory for direct access
    void* base;
    cudaMalloc(&base, total_size);
    MPI_Win_create(base, total_size, 1, MPI_INFO_NULL, 
                   MPI_COMM_WORLD, &pool->win);
    
    return pool;
}
```

## Collective Operations

### NCCL Integration for UMC
NCCL provides optimized collectives for multi-GPU:

```c
// UMC-wide model synchronization
int umc_broadcast_model(void* model_data, size_t size, int root, 
                        cudaStream_t stream) {
    // Use NCCL for high-performance broadcast
    ncclResult_t result = ncclBroadcast(model_data, model_data, size, 
                                        root, comm, stream);
    return (result == ncclSuccess) ? 0 : -1;
}

// Distributed memory pooling
int umc_allreduce_gradients(float** gradients, int n_tensors, 
                            size_t* sizes, int num_gpus) {
    ncclComm_t comms[MAX_GPUS];
    // Initialize NCCL communicator
    ncclCommInitRank(comms + current_gpu, num_gpus, id, socket);
    
    for (int i = 0; i < n_tensors; i++) {
        ncclAllReduce(gradients[i], gradients[i], sizes[i]/sizeof(float),
                      ncclFloat, comms[current_gpu], stream);
    }
    return 0;
}
```

## Peer Communication Patterns

### Point-to-Point with Buffer Management
```c
// UMC-style buffer manager for MPI
typedef struct {
    cudaStream_t stream;
    cudaEvent_t events[MAX_BUFFERS];
    int buffer_ids[MAX_BUFFERS];
    size_t buffer_sizes[MAX_BUFFERS];
} UMC_MPI_BUFFERS;

// Async send with buffer reuse
int umc_mpi_isend(void* data, size_t size, int dest, 
                  UMC_MPI_BUFFERS* buf_mgr) {
    // Wait for buffer availability
    cudaEventSynchronize(buf_mgr->events[buf_mgr->buffer_ids[0]]);
    
    // Copy to GPU buffer (if host data)
    cudaMemcpyAsync(buf_mgr->gpu_buffers[0], data, size,
                    cudaMemcpyHostToDevice, buf_mgr->stream);
    
    // Initiate direct GPU communication
    MPI_Isend(buf_mgr->gpu_buffers[0], size/sizeof(char), MPI_CHAR,
              dest, TAG_MODEL_CHUNK, MPI_COMM_WORLD, 
              &buf_mgr->requests[0]);
    
    return 0;
}
```

## Performance Optimization

### Overlap Communication and Computation
```c
// UMC prefetching with communication overlap
void umc_overlapping_comm_comp(cudaStream_t compute_stream,
                               cudaStream_t comm_stream,
                               void* compute_data,
                               void* comm_data,
                               size_t comp_size,
                               size_t comm_size) {
    // Communication stream
    MPI_Isend(comm_data, comm_size, MPI_BYTE, dest, TAG, 
              MPI_COMM_WORLD, &req);
    
    // Compute stream (overlaps with communication)
    kernel<<<blocks, threads, 0, compute_stream>>>(compute_data);
    
    // Synchronize when needed
    cudaStreamSynchronize(compute_stream);
    MPI_Wait(&req, &status);
}
```

### Memory Registration Optimization
```c
// Batch registration for performance
#define REGISTRATION_BATCH_SIZE 1024

typedef struct {
    void* batch_ptrs[REGISTRATION_BATCH_SIZE];
    size_t batch_sizes[REGISTRATION_BATCH_SIZE];
    int batch_count;
} UMC_REG_BATCH;

// Register multiple buffers at once
int umc_register_batch(MPI_Win* window, UMC_REG_BATCH* batch) {
    void* total_size = 0;
    for (int i = 0; i < batch->batch_count; i++) {
        total_size += batch->batch_sizes[i];
    }
    
    void* base = batch->batch_ptrs[0];
    size_t disp_unit = 1;
    MPI_Info info;
    MPI_Info_create(&info);
    
    return MPI_Win_create(base, total_size, disp_unit, info,
                           MPI_COMM_WORLD, window);
}
```

## Key Takeaways for UMC v4

### CUDA-Aware Integration
1. **Direct GPU communication** - eliminates CPU staging bottleneck
2. **Memory registration required** - explicit setup for GPU pointers
3. **Stream affinity matters** - assign comm streams to source GPU

### Memory Management
1. **Pooled buffers for MPI** - reduce registration overhead
2. **Overlap compute/communication** - hide latency behind useful work
3. **Batch operations** - minimize system call overhead

### Multi-GPU Orchestration
1. **NCCL for collectives** - optimized all-reduce, broadcast, reduce-scatter
2. **Per-GPU windows** - one-sided RMA for asynchronous updates
3. **Topology-aware routing** - prefer NVLink paths over PCIe

### UMC-Specific Applications
1. **Model shard distribution** - use CUDA-Aware MPI for tensor sharding
2. **Gradient synchronization** - NCCL all-reduce for training
3. **Memory budget coordination** - shared memory pools across ranks
4. **Device placement hints** - communicate preferred GPU assignments