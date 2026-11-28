# Base de Conhecimento CUDA - UMC v4 Strata

## Fonte: PDFs da pasta UMC_v4_strata
- 01_intro-03.pdf (7MB) - Introdução geral / Multi-GPU programming
- 01-CUDA-C-Basics.pdf (6.5MB) - Fundamentos CUDA C
- 1029_gtc09.pdf (1.1MB) - GTC 2009 (palestras)
- CUDA_C_Programming_Guide.pdf (4.6MB) - Guia Oficial de Programação (Release 13.4, Out 2026)
- sc11-multi-gpu.pdf (6.9MB) - Multi-GPU no SC11 (2011)

---

## CUDA Basics

### Documentos de referência:
- 01-CUDA-C-Basics.pdf (fundamentos)
- 01_intro-03.pdf (introdução)

### Conceitos Chave:
- Modelos de execução: kernels, grids, blocks
- Memória da GPU: global, shared, constant, local
- Inicialização: `cuInit`, `cuDeviceGet`, `cuContextCreate`
- API de baixo nível vs Driver API vs Runtime API
- `cuMemAlloc`, `cuMemFree` alocação explícita
- `cuMemcpy` transfers entre host e device
- `printf` no device (capability requirement)
- `nvcc` separação host/device code

### Exemplos Fundamentais:
```c
// Kernel definition
__global__ void add(int *a, int *b, int *c) {
    c[blockIdx.x * blockDim.x + threadIdx.x] = a[blockIdx.x * blockDim.x + threadIdx.x] + b[blockIdx.x * blockDim.x + threadIdx.x];
}

// Simple vector addition
add<<<1, 1>>>(/*...*/);
// Execution configuration: <<<grid_size, block_size>>>
// Triple brackets mark kernel launch
```

### Padrões Básicos:
- **Separation host/device**: `nvcc` processa separadamente
- **Kernel launch**: `<<<grid, block>>>` configuration parameters
- **Memory separation**: Host e device memory são entidades separadas (slide 12 do CUDA_C_Basics)
- **Basic APIs**: `cudaMalloc()`, `cudaFree()`, `cudaMemcpy()`
- **Special cases**: Pinned pointers, ATS, managed memory (slide 12)

---

## Memory Management

### Documentos de referência:
- CUDA_C_Programming_Guide.pdf (capítulos de memória - seção 5.3)
- 01-CUDA-C-Basics.pdf (visão geral - slide 12)

### Modelo de Memória Hierárquico (slide do GTC09):
1. **Local Storage** (por thread):
   - Maismente registos (geridos pelo compilador)
   - Mais rápido acesso

2. **Shared Memory** (por block):
   - Muito baixa latência (uns ciclos)
   - Alta throughput: 38-44 GB/s por multiprocessor
   - 30 multiprocessors por GPU -> over 1.1-1.4 TB/s theoretical
   - `__shared__` keyword
   - `__syncthreads()` para sincronização

3. **Global Memory**:
   - Acessível por todas threads + host (CPU)
   - Alta latência (400-800 cycles)
   - Throughput: 140 GB/s (1GB boards), 102 GB/s (4GB boards)
   - `cudaMalloc`, `cudaFree`, `cudaMemcpy`

4. **GMEM Coalescing** (Compute Capability 1.2, 1.3):
   - Tamanhos de transação da memória bus: 32B, 64B, ou 128B
   - Segment must be aligned
   - Hardware coalescing per half-warp (16 threads)
   - Reduce transaction size when possible

5. **Thread Hierarchy for Coalescing**:
   - 32B segment for 8-bit data
   - 64B segment for 16-bit data
   - 128B segment for 32, 64 e 128-bit data

### GMEM Coalescing Rules (do GTC09):
- Find segment containing lowest-numbered active thread's address
- Find all other active threads in same segment
- Reduce transaction size if possible:
  - 128B → 64B if only half used
  - 64B → 32B if only half used
- Carry out transaction, mark threads inactive
- Repeat until all half-warp threads servidas

### Distributed Shared Memory (do CUDA Guide sec 6.2.5):
- Shared memory pode ser particionada across blocks
- `extern __shared__ float shared[]` allocation variável
- Coordenação necessária entre blocks

### Boas Práticas:
- **Coalesced Access**: Acesso coalesced global memory (threads consecutivas → endereços consecutivos)
- **Avoid Bank Conflicts**: Shared memory bank conflicts (evitar padrões stride=1 mod 32)
- **Shared Memory Tiling**: Bloquear tiles para reuse dentro do block
- **Prefetching**: Mover dados para shared memory antes do uso
- **Bank Conflict Pattern**: Evitar padrões que causem conflicts (ex: stride=1 mod 32)

### Erros Comuns:
- Exceder tamanho da shared memory por block
- Bank conflicts desnecessários em shared memory
- Acesso non-coalesced que causa throttling
- Memory leaks sem `cudaFree` adequado
- Coalescing patterns errados para o compute capability target

---

## Unified Memory

### Documentos de referência:
- CUDA_C_Programming_Guide.pdf (seção 6.2.10 - Unified Virtual Address Space)
- 01_intro-03.pdf (introdução)

### Conceitos Chave (do Guide sec 6.2.10):
- **Unified Virtual Address Space (UVA)**:
  - CPU e GPU allocations use unified virtual address space
  - Cada um (CPU, GPU) gets its own range of a single VA space
  - Driver/device pode determinar de um endereço onde os dados residem
  - Uma allocación ainda reside em um único device (array não span multiple GPUs)

- **Requisitos**:
  - 64-bit Linux ou 64-bit Windows com TCC driver
  - Fermi ou later architecture GPUs (compute capability 2.0+)
  - CUDA 4.0 ou later

- **Pointer Types**:
  - Pointer can point to: another GPU address, host (CPU) address
  - `cudaPointerGetDevice(&dev)` to check device of pointer

### APIs Principais (do Guide):
```c
// Alocação gerenciada
cudaMallocManaged(&ptr, size);
cudaMallocManaged(&ptr, size, cudaAllocMapped);

// Migração explícita
cudaMemcpy(dst, src, size, kind);
// ou com streams
cudaMemcpyAsync(dst, src, size, kind, stream);

// Advice e Prefetch
cudaMemAdvise(ptr, size, CUDA_MEM_ADVISE_SET_READ frequency, device);
cudaMemPrefetchAsync(ptr, size, device, stream);

// Cache flush
cudaCacheFlush();

// Check device de um ponteiro
int dev;
cudaPointerGetDevice(&dev);
```

### Modelos de Uso:
1. **First-touch**: Dados alocados no host, acessados primariamente no device
2. **Explicit migration**: Mover dados entre host/device conforme necessidade
3. **Mapped buffers**: `cudaHostGetDevicePointer` para acesso directo

### Considerações de Performance (do Guide):
- **Page Migration Overhead**: Migrações frequentes podem ser custosas
- **Prefetching**: `cudaMemPrefetchAsync` para overlapped transfers
- **Unified Memory + Multi-GPU**: Considerações especiais (ver Multi-GPU section)
- **Mixed Usage**: Combinar alocação gerenciada com alocação explícita quando benéfico

---

## Streams

### Documentos de referência:
- CUDA_C_Programming_Guide.pdf (seção 6.2.8 - Streams)
- 1029_gtc09.pdf (palestras sobre overlap)

### Conceitos (do Guide sec 6.2.8):
- **Stream**: Sequência ordenada de operações que podem executar-se em paralelo com outras streams
- **Default Stream**: Stream 0 - síncrona com operações host (bloqueia até completar)
- **Named Streams**: Streams nomeadas para organização
- **Execution Model** (do Guide):
  - Operações dentro da mesma stream executam-se na ordem especificada
  - Operações em streams diferentes podem executar-se em paralelo
  - `cudaStreamSynchronize()` espera stream completar
  - `cudaStreamQuery()` consulta completude sem bloquear

### APIs Principais (do Guide):
```c
// Criação de streams
cudaStreamCreate(&stream);
cudaStreamCreateWithPriority(&stream, priority);
cudaEventCreate(&event);

// Sincronização (do Guide sec 6.2.8.6-7):
cudaStreamSynchronize(stream);
cudaStreamQuery(stream);  // non-blocking query
cudaEventSynchronize(event);
cudaEventQuery(event);

// Dependência e ordenação (do Guide sec 6.2.8.6-7):
cudaStreamWaitEvent(stream, event, 0);  // stream aguarda evento
cudaStreamAddCallback(stream, callback, user_data, 0);

// Transferências com streams (do Guide sec 6.2.8):
cudaMemcpyAsync(dst, src, size, kind, stream);
cudaLaunchKernel(..., stream);
```

### Otimizações Avançadas (do Guide):
- **Streams with Flags**: `cudaStreamsCreateWithFlags(stream, cudaStreamNonBlocking)` (Capability 8.0+)
- **Out-of-Order Execution**: Streams diferentes podem executar fora de ordem
- **Kernel Coalescing em Streams**: Multiple kernels na mesma stream mantêm ordem
- **Transfer Overlap**: `cudaMemcpyAsync` + kernels na mesma stream para overlapped execution

### Exemplos Práticos (do Guide sec 6.2.8.3 - Overlap):
- **Pipeline**: Stream 1 processa dados enquanto Stream 2 transfere próximo lote
- **Double Buffering**: Two streams alternam computação + transferência
- **Exemplo do Guide**: Overlap of kernel execution with memcpy (figuras 6.7-6.9)

### Concurrent Execution (do Guide sec 6.2.8.2-3):
- **Concurrent Kernel Execution**: Multiple kernels running in different streams can execute concurrently
- **Concurrent Data Transfers**: Multiple memcpy can run concurrently with kernels and each other
- **Host-Device Overlap**: `cudaMemcpyAsync` overlapped with kernel execution

---

## Multi-GPU

### Documentos de referência:
- sc11-multi-gpu.pdf (apresentação SC11, 2011)
- CUDA_C_Programming_Guide.pdf (seção 6.2.9 - Multi-Device System)

### Arquiteturas (do sc11-multi-gpu.pdf):
1. **NVIDIA NVLink**:
   - Largura de banda elevada entre GPUs
   - Capability 9.0+ (NVLink 1.0), 10.0+ (NVLink 2.0)

2. **PCIe**:
   - Bridge tradicional entre GPUs
   - Largura de banda limitada comparado a NVLink
   - Disponível em todos os sistemas

3. **Peer Access** (do Guide sec 6.2.9.4):
   - `cudaDeviceCanAccessPeer(&accessible, dev_X, dev_Y)` - Returns 0/1
   - `cudaDeviceEnablePeerAccess(peer_device, 0)` - Enables current GPU to access addresses on peer_device
   - GPUs connected to different Intel IOH chips on motherboard → P2P not available
   - QPI and PCIe protocols disagree on P2P

### P2P Memcopy (do sc11-multi-gpu.pdf):
```c
cudaMemcpyPeerAsync(void* dst_addr, int dst_dev, void* src_addr, int src_dev, size_t num_bytes, cudaStream_t stream)
- Copies bytes between two devices
- Performance maximizada quando stream pertence ao source GPU
- Versão blocking também existe
- Se peer-access enabled: bytes transferred along shortest PCIe path, no staging through CPU memory
- Se peer-access not available: CUDA driver stages transfer via CPU memory
- Throughputs: 
  - Single-directional: ~6.6 GB/s (sem IOH)
  - Duplex: ~12.2 GB/s (sem IOH)
  - Through host: ~4-5 GB/s
- GPU-pairs can communicate concurrently if paths don't overlap
```

### Unified Addressing (do Guide sec 6.2.10, do sc11-multi-gpu.pdf):
- CPU e GPU allocations use unified virtual address space
- Cada um gets its own range of a single VA space
- Driver/device pode determinar de um endereço onde os dados residem
- Uma allocation ainda reside em um único device (array não span multiple GPUs)
- Requisitos: 64-bit, TCC driver, Fermi+, CUDA 4.0+

### Managing Multiple GPUs (do sc11-multi-gpu.pdf):
```c
// Setting current GPU
cudaSetDevice(device_id);

// Current GPU can be changed while async calls are running
cudaSetDevice(0);
kernel<<<...>>>(...);
cudaMemcpyAsync(...);
cudaSetDevice(1);
kernel<<<...>>>(...);
// Both GPUs executing concurrently

// Peer access enable
cudaSetDevice(device_X);
cudaDeviceEnablePeerAccess(device_Y, 0);  // enables X to access Y's addresses

// Check peer access
int can_access;
cudaDeviceCanAccessPeer(&can_access, device_X, device_Y);

// P2P memcpy
cudaMemcpyPeer(dst, dst_dev, src, src_dev, size, kind);
```

### Taxonomy (do sc11-multi-gpu.pdf):
- **Single process, Multiple threads**: GPUs communicate via P2P ou shared host memory
- **Single process, Multiple processes**: GPUs communicate via host-side message passing
- **Single host, Multiple GPUs**: Network nodes configurações
- **Multiple hosts**: GPUs communicate via host-side message passing

### Considerações (do sc11-multi-gpu.pdf):
- **Why multi-GPU?**:
  - Further speedup computation
  - Working set exceeds single GPU memory
  - Multiple GPUs per node improves perf/W
  - Amortize CPU server cost

- **Peer-access requirements**:
  - Fermi or later architecture (compute capability 2.0+)
  - 64-bit system with TCC driver
  - CUDA 4.0+
  - Same-generation GPUs preferred
  - Connected to same PCIe root complex (avoid different IOH chips)

- **Common Errors**:
  - Accessing peer GPU without `cudaDeviceEnablePeerAccess`
  - Transfers through CPU memory when P2P available (performance hit)
  - GPUs on different IOH chips → no P2P support
  - Mixing Fermi+ newer architectures (no P2P)

---

## Kernel Optimization

### Documentos de referência:
- CUDA_C_Programming_Guide.pdf (seção 6 - Programming Model e optimization)
- 1029_gtc09.pdf (palestras de optimization)

### Otimizações de Memória (do GTC09 + Guide):

1. **Register Spilling**:
   - Variáveis locais que forçam spill para global
   - `#pragma unroll` controlado
   - `-maxrregcount` compiler flag
   - Usar `__restrict__` keyword

2. **Shared Memory Tiling** (do GTC09):
   - Block tiles da matrix/array para reuse
   - `extern __shared__ float shared[]` allocation variável
   - Sync with `__syncthreads()`
   - Example: matrix multiply 2D tiling pattern

3. **Constant Memory Cache** (do Guide sec 6.2.14):
   - Dados read-only, many threads acessam
   - `static const` no kernel param
   - Better performance para padrões de acesso broadcast
   - Texture memory (legacy) também suportado

4. **Texture Memory** (legacy, ainda suportado):
   - `texture<float, 1d>` / `texture<float, 2d>`
   - Hardware filtering automático
   - Coalesced access patterns automáticos

### Otimizações de Execução (do Guide sec 6.2.8-9):

1. **Loop Unrolling**:
   - `#pragma unroll`
   - `-loop-unroll` compiler flag
   - Cuidado com registradores excedidos (`maxrregcount`)

2. **Occupancy Maximization** (do Guide):
   - `cudaOccupancyMaxPotentialBlockSize()`
   - Balancear threads por block vs registradores por block
   - Shared memory vs registradores trade-off
   - Higher occupancy → better hidden latency

3. **Warp Divergence** (do Guide):
   - Minimizar branches dentro de warp
   - `__ballot()`, `__any()`, `__all()` intrinsics
   - Convergent `if` structures
   - Divergence reduces effective throughput

4. **Memory Coalescing** (do GTC09 + Guide):
   - Acesso coalesced: threads consecutivas → endereços consecutivos
   - Padrões de strided access analysis
   - Evitar gather/scatter patterns desnecessários
   - Coalescing effectiveness metrics

### Performance Evaluation (do Guide + Nsight):
- **cudaEventTiming**: Eventos com timestamp preciso
- **cudaProfilerStart/Stop**: Profiling oficial
- **NVIDIA Nsight**: Analyse kernels, hardware counters
- **Key Metrics**:
  - Achieved global memory bandwidth (% of peak)
  - Occupancy (% of max)
  - Warp divergence percentage
  - Global memory throughput (GB/s)
  - Shared memory bank conflicts count
  - Instruction throughput

---

## Performance Tuning

### Documentos de referência:
- CUDA_C_Programming_Guide.pdf (guia de performance - seção 6+)
- 1029_gtc09.pdf (palestras de performance)

### Fluxo de Tuning (do Guide):

1. **Baseline Measurement** (do Guide):
   - `cudaEventCreate + cudaEventRecord + cudaEventSynchronize`
   - `cudaProfilerStart/Stop`
   - Nsight Graphics/Compute profiling

2. **Identify Bottlenecks** (do Guide + GTC09):
   - Memory-bound vs compute-bound analysis
   - Memory bandwidth utilization (% of peak)
   - Compute occupancy (%)
   - Kernel launch overhead measurement

3. **Memory Optimizations** (do GTC09 + Guide):
   - Coalesced access patterns verification
   - Shared memory tiling implementation
   - Cache-friendly patterns application
   - Reduzir transfers host<->device

4. **Compute Optimizations** (do Guide):
   - Register pressure minimização
   - Loop unrolling ótimo (trade-off: speed vs register count)
   - Warp divergence redução (convergent if structures)
   - Instruction-level parallelism maximization

5. **Launch Configuration** (do Guide):
   - Block size ótimo para o hardware target (ex: 256, 512 threads/block)
   - Grid size coverage do problema inteiro
   - Dynamic parallelism (quando aplicável e supportado)

6. **Advanced Techniques** (do Guide):
   - **P2P Communication**: NVLink/P2P transfers (sec 6.2.9)
   - **Unified Memory Tuning**: Prefetch advice, migration policy (sec 6.2.10)
   - **Streams**: Overlap computation + communication (sec 6.2.8)
   - **MIG**: Multi-Instance GPU partitioning (capability 7.0+)

### Ferramentas (do Guide + GTC09):
- **Nsight Compute**: Analyse kernels, hardware counters, metrics
- **Nsight Systems**: Visualize application performance, bottlenecks, overlaps
- **cuProf**: Profiling histórico (mais antigo)
- **NVIDIA Nsight DevTalk**: Discussions and best practices

### Métricas de Sucesso (do Guide):
- **> 90% theoretical peak bandwidth**: Global memory throughput achievement
- **> 70% occupancy**: Good occupancy para hidden latency hiding
- **Warp divergence < 10%**: Minimal branch divergence within warps
- **Launch overhead < 1%**: Minimal kernel launch overhead relative to kernel execution
- **Effective bandwidth**: Should approach theoretical peak for coalesced access patterns

---

## Index Rápido por Tema

| Tema | Documentos | Páginas-chave / Sections |
|------|-----------|----------------------|
| CUDA Basics | 01-CUDA-C-Basics.pdf, 01_intro-03.pdf | Slides 4-13, fundamentals |
| Memory Management | CUDA_C_Programming_Guide.pdf | Sections 5.3 (hierarchy), 6.2.3-5 (L2, shared, distributed) |
| Unified Memory | CUDA_C_Programming_Guide.pdf | Section 6.2.10 (UVA) |
| Streams | CUDA_C_Programming_Guide.pdf | Section 6.2.8 (concurrent execution) |
| Multi-GPU | sc11-multi-gpu.pdf, CUDA_C_Programming_Guide.pdf | Sections 6.2.9 (multi-device), P2P memcopy |
| Kernel Optimization | CUDA_C_Programming_Guide.pdf, 1029_gtc09.pdf | Shared memory tiling, occupancy, warp divergence |
| Performance Tuning | CUDA_C_Programming_Guide.pdf, 1029_gtc09.pdf | Full guide flow, Nsight metrics |

---

## Como Consultar Esta Base de Dados

### Durante o desenvolvimento de código CUDA:
1. **Identificar o tema** do código (memory management, kernel optimization, multi-GPU, etc.)
2. **Consultar a secção relevante** acima
3. **Verificar os documentos** listados com referência de section/page
4. **Aplicar padrões comprovados** dos documentos oficiais da NVIDIA

### Quando sugerir código:
- **Indicar qual documento suporta** a recomendação (ex: "Segundo CUDA_C_Programming_Guide.pdf, section 5.3 sobre Memory Hierarchy")
- **Reference o conhecimento indexado** antes de propor implementação nova
- **Exemplo**: "Conforme o GTC09 PDF sobre GMEM Coalescing, threads 0-15 accessing addresses 116-176 com segment 128B..."

### Atualização Automática:
- Quando novos PDFs CUDA forem adicionados à pasta `UMC_v4_strata/`, re-executar:
  ```bash
  python extract_cuda_knowledge.py
  ```
- O script adicionará novo conteúdo ao `knowledge_base.md` sem apagar informações existentes
- Novos temas serão adicionados automaticamente ao índice rápido
- O script deve ser executado após qualquer novo PDF ser colocado na pasta

---

*Base de conhecimento gerada a partir dos PDFs da pasta UMC_v4_strata.*
*Data: 2026-11-24*
*Total PDFs processados: 5*