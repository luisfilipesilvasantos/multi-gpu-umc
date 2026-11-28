# Advanced CUDA Programming

**Autor:** Dr. Timo Stich (tstich@nvidia.com)
**© NVIDIA Corporation 2010**

> *Descrição visual (slide de título):* Fundo preto com uma textura em relevo escuro (padrão tipo malha/tecido). Ao centro-esquerda, o logótipo estilizado da NVIDIA em metal escovado prateado/preto (forma angular tipo "olho"/garra). Título "Advanced CUDA Programming" a verde, por baixo o nome e email do autor a cinzento. Canto inferior direito com o logótipo oficial NVIDIA (verde).

---

## Outline (Sumário)

- SIMT Architecture, Warps
- Kernel optimizations
  - Global memory throughput
  - Launch configuration
  - Shared memory access
  - Instruction throughput / control flow
- Optimization of CPU-GPU interaction
  - Maximizing PCIe throughput
  - Overlapping kernel execution with memory copies
- Next-Gen GPUs – The Fermi Architecture

---

## SIMT Architecture

- GPU estruturado em MPs (multiprocessadores) com múltiplos cores
- Threads executam em grupos de 32 threads (*warps*)
  - Threads partilham o mesmo PC (program counter)
- Threads dentro de um warp podem divergir
  - Threads divergentes dentro de um warp serializam
- Melhor performance quando o warp executa o mesmo caminho de código
  - Nota: as threads de um warp executam de forma síncrona

> *Descrição do diagrama:* À direita, esquema de um multiprocessador (MP) da GPU. Bloco superior "Instruction Cache", por baixo dois blocos "Scheduler" lado a lado, depois dois blocos "Dispatch". Segue-se um bloco grande "Registers". Abaixo, uma grelha de 8 linhas de "Core" (4 cores por linha) com unidades "L/S" (Load/Store) à direita de cada linha, e à direita da grelha inteira três blocos "SFU" (Special Function Units) alinhados verticalmente, cobrindo pares de linhas de cores. Na base, um bloco "L1 Cache / Shared Memory", seguido de blocos "Uniform" e "Texture". À esquerda do diagrama há uma ilustração maior de vários MPs lado a lado (representando a GPU completa), com uma linha a apontar para um MP específico que é ampliado no diagrama detalhado à direita.

---

## Global Memory Throughput (secção)

> *Slide separador:* Fundo preto com a silhueta subtil do logótipo NVIDIA a verde muito escuro no canto inferior esquerdo. Texto "Global Memory Throughput" a verde, centrado.

### Memory Hierarchy Review (Revisão da Hierarquia de Memória)

- **Local storage**
  - Cada thread tem o seu próprio armazenamento local
  - Maioritariamente registos (geridos pelo compilador)
- **Shared memory**
  - Cada thread block tem a sua própria memória partilhada
  - Latência muito baixa (poucos ciclos)
  - Throughput muito elevado: 38-44 GB/s por multiprocessador
    - 30 multiprocessadores por GPU → mais de 1.1-1.4 TB/s
- **Global memory**
  - Acessível por todas as threads e também pelo host (CPU)
  - Latência elevada (400-800 ciclos)
  - Throughput: 140 GB/s (placas de 1GB), 102 GB/s (placas de 4GB)

### GMEM Coalescing: Compute Capability 1.2, 1.3

- Tamanhos possíveis de transação do barramento de memória da GPU: **32B, 64B ou 128B**
- O segmento de transação deve estar alinhado
  - Primeiro endereço = múltiplo do tamanho do segmento
- Coalescing por hardware para cada **half-warp** (16 threads):
  - Os acessos de memória são tratados por half-warps
  - Realiza-se o menor número possível de transações
  - Reduz-se o tamanho da transação quando possível

### HW Steps when Coalescing for half-warp (Passos do Hardware no Coalescing)

1. Encontrar o segmento de memória que contém o endereço pedido pela thread ativa de menor numeração:
   - Segmento de 32B para dados de 8 bits
   - Segmento de 64B para dados de 16 bits
   - Segmento de 128B para dados de 32, 64 e 128 bits
2. Encontrar todas as outras threads ativas cujo endereço pedido está no mesmo segmento
3. Reduzir o tamanho da transação, se possível:
   - Se tamanho == 128B e só a metade inferior ou superior é usada → reduzir para 64B
   - Se tamanho == 64B e só a metade inferior ou superior é usada → reduzir para 32B (aplicado mesmo que 64B já fosse uma redução de 128B)
4. Executar a transação, marcar as threads servidas como inativas
5. Repetir até todas as threads do half-warp serem servidas

> *Descrição do diagrama (exemplo de segmentação):* Conjunto de quatro diagramas lado a lado ilustrando como diferentes conjuntos de threads (Thread 0 a Thread 15) mapeiam para endereços de memória consecutivos (de 96 a 256+, em incrementos de 4 bytes), organizados em colunas coloridas a laranja (dados) e verde (threads), com chavetas a marcar segmentos de 32B, 64B e 128B à direita de cada coluna. O diagrama mostra como o mesmo conjunto de 16 threads pode ser servido por um único segmento de 128B, ou por dois segmentos de 64B, ou por vários segmentos de 32B, dependendo do alinhamento dos endereços pedidos.

### Exemplo passo-a-passo: Threads 0-15 acedem a palavras de 4 bytes nos endereços 116-176

> *Descrição:* Uma linha horizontal representando o espaço de endereços de 0 a 288, dividida em blocos de 32 bytes (0, 32, 64, 96, 128, 160, 192, 224, 256, 288). Setas verticais indicam onde cada thread (t0, t1, t2, t3, ..., t15) aponta dentro desse espaço.

1. **Thread 0 é a mais baixa ativa**, acede ao endereço 116 → segmento de 128 bytes: 0-127 (transação completa de 128B, realçada a verde claro de 0 a 128).
2. Mesma situação, mas reduzida para 64B — o segmento de 64B (64-127) é realçado a azul, cobrindo os acessos reais.
3. Reduzida ainda mais para 32B — apenas o segmento de 96-127 é realçado a azul (transação de 32B), já que só essa faixa contém acessos.
4. **Thread 3 passa a ser a mais baixa ativa** (acede ao endereço 128) → novo segmento de 128 bytes: 128-255 (realçado a azul, de 128 a 256).
5. Reduzido para 64B — dois blocos de 64B consecutivos (128-191 e 192-255... realçados a azul) cobrindo os acessos restantes das threads 3 a 15.

### Comparing Compute Capabilities (Comparação de Capacidades de Computação)

- **Compute capability < 1.2**
  - Exige que as threads num half-warp:
    - Acedam a um único segmento alinhado de 64B, 128B ou 256B
    - Emitam endereços em sequência
  - Se os requisitos não forem cumpridos: transação separada de 32B por cada thread
- **Compute capability 1.2 e 1.3**
  - Não exige endereçamento sequencial pelas threads
  - A performance degrada-se graciosamente quando um half-warp acede a múltiplos segmentos

### Experiment: Impact of Address Alignment (Impacto do Alinhamento de Endereços)

- Assume-se que o half-warp acede a uma região contígua
- O throughput é maximizado quando a região está alinhada ao seu próprio tamanho de fronteira (100% dos bytes da transação são úteis)
- Impacto do endereçamento desalinhado (palavras de 32 bits, código em streaming, Quadro FX5800, 102 GB/s teórico):
  - Offset de 0 palavras: **76 GB/s** (alinhamento perfeito, performance típica)
  - Offset de 8 palavras: **57 GB/s** (75% do caso alinhado)
  - Todos os outros offsets: **46 GB/s** (61% do caso alinhado)

### Address Alignment, 32-bit words — offset de 8 palavras (32B)

- Observado 75% da performance com alinhamento perfeito
- Segmentos a começar em múltiplo de 32B → uma transação de 128B (50% de eficiência)
- Segmentos a começar em múltiplo de 96B → duas transações de 32B (100% de eficiência)

> *Descrição do diagrama:* Duas barras horizontais idênticas (0 a 160, em intervalos de 32), cada uma dividida em 5 blocos. Na primeira barra, os blocos centrais (32-128) estão destacados a laranja com uma chaveta por cima rotulada "128B transaction". Na segunda barra, dois blocos mais pequenos (96-128 e 128-160) estão destacados a laranja, cada um com a sua própria chaveta rotulada "32B" e "32B".

### Address Alignment, 32-bit words — offset de 4 palavras (16B, outros offsets têm a mesma performance)

- Observado 61% da performance com alinhamento perfeito
- Dois tipos de segmentos, consoante o endereço inicial:
  - Uma transação de 128B (50% de eficiência)
  - Uma transação de 64B e uma de 32B (67% de eficiência)

> *Descrição do diagrama:* Semelhante ao anterior: primeira barra com uma secção larga destacada a laranja (0-128, "128B transaction"); segunda barra com duas secções destacadas — uma de 64B e outra de 32B, com chavetas distintas por cima.

### Address Alignment, 64-bit words (palavras de 64 bits)

- Pode ser analisado de forma semelhante ao caso de 32 bits:
  - Offset 0B: **80 GB/s** (perfeitamente alinhado)
  - Offset 8B: **62 GB/s** (78% do alinhado)
  - Offset 16B: **62 GB/s** (78% do alinhado)
  - Offset 32B: **68 GB/s** (85% do alinhado)
  - Offset 64B: **76 GB/s** (95% do alinhado)
- Comparação entre performance de offset 0 e offset 64B:
  - Ambos consomem 100% dos bytes
  - 64B: duas transações de 64B
  - 0B: uma única transação de 128B, ligeiramente mais rápida

### GMEM Optimization Guidelines (Diretrizes de Otimização de Memória Global)

- Procurar o coalescing perfeito
  - Alinhar o endereço inicial (pode exigir padding)
  - O warp deve aceder dentro de uma região contígua
- Processar vários elementos por thread
  - Múltiplas leituras são "pipelined"
  - Cálculos de indexação podem frequentemente ser reutilizados
- Lançar threads suficientes para cobrir a latência de acesso
  - Os acessos a GMEM não são cacheados
  - A latência é escondida trocando entre threads (warps)

---

## Launch Configuration (secção)

> *Slide separador:* mesmo estilo visual — fundo preto, logótipo NVIDIA subtil, título "Launch Configuration" a verde.

### Launch Configuration

- Quantas threads/threadblocks lançar?
- Chave para compreender:
  - As instruções são emitidas por ordem
  - Uma thread bloqueia quando um dos operandos não está pronto:
    - A leitura de memória não bloqueia
    - A latência é escondida trocando de threads
    - A latência da GMEM é de 400-800 ciclos
- Conclusão: são necessárias threads suficientes para esconder a latência

### Hiding Latency (Esconder a Latência)

- **Aritmética:** necessários pelo menos 6 warps (192 threads) por SM
- **Memória:** depende do padrão de acesso
  - Para a GT200, 50% de ocupação (512 threads por SM) é frequentemente suficiente
  - Ocupação = fração do número máximo de threads por multiprocessador

> *Descrição dos gráficos (streaming de 16M palavras, cada thread lê, incrementa e escreve 1 elemento):* Dois gráficos de linha lado a lado, com eixo X "Threads Per Multiprocessor" (0 a 1024) e eixo Y "GB/s" (0 a 100). O da esquerda, "Throughput, 32-bit words", mostra uma curva que sobe rapidamente de ~8 GB/s (em poucas threads) até cerca de 78-80 GB/s por volta das 512-640 threads, estabilizando depois (ligeira queda para ~78 GB/s até 1024). O da direita, "Throughput, 64-bit words", mostra padrão semelhante mas atinge ~82 GB/s já por volta das 384-512 threads, mantendo-se estável até 1024.

### Occupancy Calculator (Calculadora de Ocupação)

> *Descrição:* Captura de ecrã de uma folha de cálculo Excel chamada "CUDA_Occupancy_calculator.xls", intitulada "CUDA GPU Occupancy Calculator". Contém secções: (1) seleção da GPU (ex. G80); (2) introdução dos recursos usados — threads por bloco, registos por thread, memória partilhada por bloco; (3) dados de ocupação calculados — threads ativas por multiprocessador, warps ativos, blocos ativos, percentagem de ocupação (mostra 50% no exemplo), número máximo de blocos simultâneos; limites físicos da GPU listados por baixo. À direita, três gráficos: "Varying Block Size" (ocupação de warps por multiprocessador vs. threads por bloco, com um ponto vermelho marcando a configuração escolhida — 192 threads), "Varying Register Count" (ocupação vs. registos por thread) e "Varying Shared Memory Usage" (ocupação vs. memória partilhada usada em KB).

### Launch Configuration: Summary (Resumo)

- É necessário um número total de threads suficiente para manter a GPU ocupada
  - Atualmente (GT200), 512+ threads por SM é o ideal
  - Menos de 192 threads por SM **NÃO** esconderá a latência aritmética
- Configuração do threadblock:
  - Threads por bloco devem ser múltiplo do tamanho do warp (32)
  - Um SM pode executar simultaneamente até 8 threadblocks
  - Threadblocks muito pequenos impedem uma boa ocupação
  - Threadblocks muito grandes são menos flexíveis
  - O autor geralmente usa 128-256 threads/bloco, mas recomenda usar o que for melhor para a aplicação

---

## Memory Throughput as Performance Metric (secção)

### Global Memory Throughput Metric

- Muitas aplicações são limitadas pelo throughput de memória
- Ao programar de raiz:
  - Começar pelas operações de memória, atingir bom throughput
  - Adicionar a aritmética, medindo a performance à medida que se avança
- Ao otimizar:
  - Medir o throughput efetivo de memória
  - Comparar com a largura de banda teórica: 70-80% é muito bom, ~50% é bom se a aritmética for não-trivial
- Medir throughput:
  - Do ponto de vista da aplicação ("bytes úteis")
  - Do ponto de vista do hardware (bytes reais movidos pelo barramento)
  - Os dois são provavelmente diferentes, devido ao coalescing e aos tamanhos discretos das transações do barramento

### Measuring Memory Throughput (Medir o Throughput de Memória)

- O Visual Profiler mais recente reporta o throughput de memória
  - Do ponto de vista do hardware
  - Baseado em contadores de um TPC (3 multiprocessadores)
  - Necessita de GPU com compute capability 1.2 ou superior

> *Descrição das capturas de ecrã:* Duas janelas de diálogo "Session settings" do Visual Profiler. A da esquerda mostra o separador "Profiler Counters" com uma lista de checkboxes (gld uncoalesced, gld coalesced, gst uncoalesced, gst coalesced, **gld_32/64/128b** ✓, **gst_32/64/128b** ✓, gld_req, gst_req) e à direita opções "Multiple Run" (branch, divergent branch, local load, local store, instructions, warp serialize, **cta launched** ✓). A da direita mostra o separador "Other Options" com checkboxes (Timestamp, stream id, Kernel Options: **grid size** ✓, **thread block size** ✓, **dynamic shared memory per block** ✓, **static shared memory per block** ✓, **registers per thread** ✓; Memcopy Options: mem transfer dir, mem transfer size).

> *Descrição da tabela de resultados:* Tabela "Profiler Output / Summary Table" com colunas: Method, GPU usec, %GPU time, glob mem read throughput (GB/s), glob mem write throughput (GB/s), glob mem overall throughput (GB/s), instruction throughput. Três linhas: "fwd_3D_16x16_order8" (3.09382e+06 µs, 82.15%, 46.9465 GB/s leitura, 11.6771 GB/s escrita, 58.6236 GB/s total, 0.763973 throughput de instruções), "memcpyHtoD" (503094 µs, 13.35%), "memcpyDtoH" (168906 µs, 4.48%).

- Como o throughput é calculado:
  - Contar transações de barramento de load/store de cada tamanho (32, 64, 128B) no TPC
  - Extrapolar de um TPC para toda a GPU
  - Multiplicar por (total de threadblocks / threadblocks no TPC), ou seja (grid size / cta launched)

---

## Shared Memory (secção)

### Shared Memory

- **Usos:**
  - Comunicação inter-thread dentro de um bloco
  - Cache de dados para reduzir acessos à memória global
  - Usar para evitar acessos não-coalescidos
- **Organização:**
  - 16 bancos, bancos de 32 bits de largura
  - Palavras de 32 bits sucessivas pertencem a bancos diferentes
- **Performance:**
  - 32 bits por banco por 2 clocks por multiprocessador
  - Os acessos a smem são feitos por grupos de 16 threads (half-warp)
  - **Serialização:** se *n* threads (de 16) acedem ao mesmo banco, *n* acessos são executados em série
  - **Broadcast:** *n* threads acedem à mesma palavra numa única busca

### Example of Using Shared Memory (Exemplo: Stencil 1D)

- Aplicar um stencil 1D:
  - Dados 1D
  - Para cada elemento de saída, somar todos os elementos dentro de um raio
  - Exemplo, raio = 3 → somar 7 elementos de entrada

> *Descrição do diagrama:* Fila de 7 cubos 3D verdes alinhados horizontalmente; o cubo central está destacado a laranja (o elemento de saída). Por baixo, chavetas rotuladas "radius" apontam para os 3 cubos à esquerda e os 3 cubos à direita do elemento central.

### Implementation with Shared Memory (Implementação com Memória Partilhada)

- Threadblocks 1D (particionam a saída)
- Cada threadblock produz BLOCK_DIMX elementos
  - Ler a entrada de gmem para smem (precisa de BLOCK_DIMX + 2*RADIUS elementos de entrada)
  - Calcular
  - Escrever a saída em gmem

> *Descrição do diagrama:* Fila horizontal de cubos: 3 cubos verdes à esquerda rotulados "halo", seguidos por uma longa sequência de cubos laranja (tantos quantas threads no threadblock, rotulados "Input elements corresponding to output"), terminando com 3 cubos verdes à direita também rotulados "halo".

### Kernel code (Código do Kernel)

```c
__global__ void stencil( int *output, int *input, int dimx, int dimy )
{
    __shared__ int s_a[BLOCK_DIMX+2*RADIUS];

    int global_ix = blockIdx.x*blockDim.x + threadIdx.x;
    int local_ix  = threadIdx.x + RADIUS;

    s_a[local_ix] = input[global_ix];

    if ( threadIdx.x < RADIUS ) {
        s_a[local_ix - RADIUS]                   = input[global_ix - RADIUS];
        s_a[local_ix + BLOCK_DIMX + RADIUS]       = input[global_ix + RADIUS];
    }
    __syncthreads();

    int value = 0;
    for( offset = -RADIUS; offset <= RADIUS; offset++ )
        value += s_a[ local_ix + offset ];

    output[global_ix] = value;
}
```

> *Nota visual:* ao lado do código há três pequenas barras retangulares coloridas (laranja/verde) que ilustram esquematicamente as três fases de acesso do código: declaração do array partilhado, leitura central, e leitura dos elementos de halo (com as extremidades a verde a indicar os elementos extra de halo).

### Thread Synchronization Function

- `void __syncthreads( void )`
- Sincroniza todas as threads num threadblock
  - Como as threads são escalonadas em tempo de execução, assim que todas chegam a este ponto, a execução continua normalmente
  - Usado para evitar hazards RAW/WAR/WAW ao aceder à memória partilhada
- Deve ser usado em código condicional apenas se a condição for uniforme em todo o thread block

### Bank Addressing Examples (Exemplos de Endereçamento de Bancos)

> *Descrição dos diagramas (dois exemplos "No Bank Conflicts"):*
> - **Exemplo 1:** Mapeamento linear direto — Thread 0 → Bank 0, Thread 1 → Bank 1, ..., Thread 15 → Bank 15 (linhas retas, sem cruzamentos).
> - **Exemplo 2:** Mapeamento permutado mas ainda sem conflitos — as linhas cruzam-se (ex. Thread 0 → Bank 2, Thread 2 → Bank 0, etc.) mas cada thread ainda acede a um banco distinto, por isso continua sem conflitos.

> *Descrição dos diagramas (dois exemplos de conflitos):*
> - **2-way Bank Conflicts:** Threads 0-4 e Threads 8-11 (mostrados em dois grupos) mapeiam de forma cruzada para os mesmos bancos 0-2, de modo que pares de threads acedem ao mesmo banco (conflito de grau 2).
> - **8-way Bank Conflicts:** Um grande conjunto de threads (0 a 15) converge, com múltiplas linhas marcadas "x8", todas para os mesmos poucos bancos (0, 2, 7, 8, 9, 15), indicando que 8 threads acedem ao mesmo banco em simultâneo (conflito de grau 8, serialização em 8 passos).

### Trick to Assess Impact On Performance (Truque para Avaliar o Impacto na Performance)

- Mudar todas as leituras de SMEM para o mesmo valor
  - Todos os broadcasts = sem conflitos
  - Mostra quanto a performance poderia melhorar eliminando conflitos de banco
- O mesmo não funciona para escritas em SMEM
  - Então, substituir os índices do array SMEM por `threadIdx.x`
  - Pode também ser feito nas leituras

### Additional "memories" (Memórias Adicionais)

- **Texture e constant**
- Apenas leitura
- Os dados residem na memória global
- Caminho de leitura diferente: inclui caches (ao contrário do acesso atual à memória global)

### Constant Memory

- Dados armazenados na memória global, lidos através de um caminho de cache de constantes
- Qualificador `__constant__` nas declarações
- Só pode ser lida por kernels da GPU
- Limitada a 64KB
- Deve ser usada quando todas as threads de um warp leem o mesmo endereço (caso contrário serializa)
- Throughput: 32 bits por warp por clock por multiprocessador

---

## Instruction Throughput / Control Flow (secção)

### Runtime Math Library and Intrinsics (Biblioteca Matemática em Tempo de Execução e Intrínsecos)

- Dois tipos de funções da biblioteca matemática em tempo de execução:
  - **`__func()`**: muitas mapeiam diretamente para a ISA do hardware — rápidas mas com menor precisão (ver CUDA Programming Guide para detalhes completos). Exemplos: `__sinf(x)`, `__expf(x)`, `__powf(x, y)`
  - **`func()`**: compilam para múltiplas instruções — mais lentas mas com maior precisão (5 ulp ou menos). Exemplos: `sin(x)`, `exp(x)`, `pow(x, y)`
- Vários intrínsecos adicionais: `__sincosf()`, `__frcp_rz()`, ...
- Modos de arredondamento IEEE explícitos (rz, rn, ru, rd)

### Control Flow (Fluxo de Controlo)

- As instruções são emitidas por grupos de 32 threads (warp)
- Branches divergentes: threads dentro de um único warp seguem caminhos diferentes (if-else, ...)
  - Caminhos de execução diferentes dentro de um warp são serializados
- Warps diferentes podem executar código diferente sem impacto na performance
- Evitar divergência dentro de um warp
  - **Exemplo com divergência:** `if (threadIdx.x > 2) {...} else {...}` — granularidade do branch < tamanho do warp
  - **Exemplo sem divergência:** `if (threadIdx.x / WARP_SIZE > 2) {...} else {...}` — granularidade do branch é um múltiplo inteiro do tamanho do warp

### Profiler and Instruction Throughput (Profiler e Throughput de Instruções)

- O Profiler conta por multiprocessador:
  - Branches divergentes
  - Serialização de warps
  - Instruções emitidas
- O Visual Profiler deriva:
  - **Throughput de instruções:** fração de instruções aritméticas fp32 que poderiam ter sido emitidas no mesmo intervalo de tempo (não é uma boa métrica para código com aritmética fp64 ou funções transcendentais)
  - Extrapolado de um multiprocessador para toda a GPU

> *Descrição da tabela (repetida do slide anterior sobre throughput de memória, com destaque adicional):* A mesma tabela "Profiler Output / Summary Table" é mostrada novamente, desta vez com a coluna "instruction throughput" (valor 0.763973 na linha "fwd_3D_16x16_order8") destacada com um círculo vermelho.

### Tricks with Code Comments (Truques com Comentários no Código)

- Comentar a aritmética → para avaliar a performance apenas da memória (válido desde que o acesso à memória não dependa dos dados)
- Comentar os acessos a gmem → para avaliar a performance apenas da aritmética (válido desde que a computação não dependa dos dados)
  - Eliminar leituras é simples
  - Eliminar escritas é mais complicado: o compilador descarta todo o código que considera não contribuir para a saída
  - Solução: preceder as escritas com uma condição `if` que falha sempre — por exemplo: `if( threadIdx.x == -2 )`

---

## CPU-GPU Interaction (secção)

### Pinned (non-pageable) memory (Memória Fixa/Não-Paginável)

- A memória pinned permite:
  - Cópias PCIe mais rápidas (~6 GB/s com PCIe 2.0)
  - Memcopies assíncronas com a CPU
  - Memcopies assíncronas com a GPU
- Utilização: `cudaHostAlloc` / `cudaFreeHost` em vez de `malloc` / `free`
- Implicação: a memória pinned é essencialmente removida da memória virtual do host

### Streams and Async API (Streams e API Assíncrona)

- API por defeito:
  - Os lançamentos de kernel são assíncronos com a CPU
  - Memcopies (D2H, H2D) bloqueiam a thread da CPU
  - As chamadas CUDA são serializadas pelo driver
- Streams e funções assíncronas fornecem:
  - Memcopies (D2H, H2D) assíncronas com a CPU
  - Capacidade de executar concorrentemente um kernel e uma memcopy
- Stream = sequência de operações que executam pela ordem de emissão na GPU
  - Operações de streams diferentes podem ser intercaladas
  - Um kernel e uma memcopy de streams diferentes podem sobrepor-se

### Overlap kernel and memory copy (Sobrepor Kernel e Cópia de Memória)

- **Requisitos:**
  - Memcopy D2H ou H2D a partir de memória pinned
  - Dispositivo com compute capability ≥ 1.1 (G84 e posteriores)
  - Kernel e memcopy em streams diferentes, não-0

```c
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

cudaMemcpyAsync( dst, src, size, dir, stream1 );
kernel<<<grid, block, 0, stream2>>>(...);     // potencialmente sobreposto
```

### Call Sequencing for Optimal Overlap (Sequenciamento de Chamadas para Sobreposição Ótima)

- As chamadas CUDA são despachadas para o hardware pela ordem em que foram emitidas
- Um kernel e uma memcopy podem ser executados concorrentemente
- Uma chamada é despachada se ambas as condições se verificarem:
  - Os recursos estão disponíveis
  - As chamadas precedentes no mesmo stream já terminaram
- **Nota:** se uma chamada bloqueia, bloqueia todas as outras chamadas do mesmo tipo atrás dela, mesmo noutros streams (tipo = {kernel, memcopy})

### Stream Examples (current HW) — Exemplos de Streams (Hardware Atual)

> *Descrição do diagrama (linha do tempo horizontal, eixo "Time" da esquerda para a direita):*
> - **K1,M1,K2,M2:** K1 executa, depois K2 (sequencial, blocos laranja); em paralelo por baixo M1 depois M2 (blocos verdes), com alguma sobreposição parcial entre K2 e M1/M2.
> - **K1,K2,M1,M2:** K1 seguido de K2 (laranja, sequenciais), com M1 e M2 (verde) a executarem por baixo, começando após K1, sobrepondo-se a K2.
> - **K1,M1,M2:** K1 (laranja) executa; por baixo M1 e depois M2 (verde) executam em sequência, sobrepostos com K1.
> - **K1,M2,M1:** K1 (laranja) executa; por baixo, inverte-se a ordem — M2 primeiro, depois M1 (verde), ambos sobrepostos com K1.
> - **K1,M2,M2:** K1 (laranja, barra mais longa) executa; por baixo duas instâncias de M2 (verde) executam sequencialmente, totalmente sobrepostas dentro da duração de K1.

### Copy-Compute Overlap with Zero-Copy (Sobreposição Cópia-Computação com Zero-Copy)

- Memória pinned do host pode ser mapeada no espaço de memória da GPU
  - Leitura/Escrita via GPU traduz-se em tráfego PCIe
  - O aumento de latência ainda pode ser escondido se houver threads suficientes disponíveis
- Sobreposição de grão mais fino: sobreposição ao nível do warp em vez do nível do kernel
  - O acesso coalescido à memória é ainda mais crítico!
- Adequado para transferir pequenas quantidades de memória
- Caso de uso: solver iterativo, 1 kernel por iteração, 1 kernel para verificar a convergência e escrever o resultado de volta via memória do host mapeada

### Summary (Resumo)

- **Interação GPU-CPU:** minimizar o tempo ocioso de CPU/GPU, maximizar o throughput PCIe
- **Memória global:** maximizar o throughput (a GPU tem muita largura de banda, use-a eficazmente)
- **Configuração de lançamento do Kernel:**
  - Lançar threads suficientes por SM para esconder a latência
  - Lançar threadblocks suficientes para carregar a GPU
- **Medir!**
  - Usar o Visual Profiler ou o Parallel Nsight, com modificações simples de código
  - Comparar com os picos teóricos

---

## NEXT GENERATION ARCHITECTURE — Fermi (secção)

> *Slide separador:* fundo preto, "Fermi" a branco pequeno, por baixo "NEXT GENERATION ARCHITECTURE" em letras grandes verdes, logótipo NVIDIA no canto.

### Introducing the Fermi Architecture

- 3 mil milhões de transístores
- 512 cores
- Performance em dupla precisão (DP) = 50% da precisão simples (SP)
- ECC
- Caches L1 e L2
- Memória GDDR5
- Até 1 Terabyte de memória de GPU
- Execução concorrente de kernels, suporte a C++

> *Descrição do diagrama do chip Fermi:* Representação esquemática de um die de GPU retangular, verde-claro sobre fundo preto. Ao longo das margens esquerda e direita há vários blocos rotulados "DRAM" (6 no total, 3 de cada lado). No canto superior esquerdo, um bloco pequeno "Host Interface", por baixo "GigaThread™". A maior parte do chip é preenchida por duas fileiras de múltiplos blocos retangulares (representando os clusters de multiprocessadores/SMs, cada um com padrões internos em grelha simbolizando os cores). Ao centro, horizontalmente, um bloco grande e destacado "Unified L2 Cache".

### Fermi SM Architecture (Arquitetura do SM Fermi)

- 32 CUDA cores por SM
- Precisão dupla = 50% da precisão simples (8x mais rápido que na GT200)
- Dual Thread Scheduler (escalonador duplo de threads)
- 64 KB de RAM para memória partilhada e cache L1 (configurável)

> *Descrição do diagrama:* À esquerda, visão geral do chip Fermi (semelhante ao slide anterior, em miniatura), com uma linha a apontar para um SM específico, que é ampliado à direita. O diagrama ampliado mostra, de cima para baixo: "Instruction Cache"; dois blocos "Scheduler" lado a lado; dois blocos "Dispatch"; bloco "Registers"; depois 8 linhas, cada uma com 4 blocos "Core" seguidos de "L/S" (Load/Store), e à direita, agrupando pares de linhas, 4 blocos "SFU"; na base, "L1 Cache / Shared Memory", "Uniform" e "Texture".

### CUDA Core Architecture (Arquitetura do Core CUDA)

- Novo standard de vírgula flutuante IEEE 754-2008, superando mesmo os CPUs mais avançados
- Instrução fused multiply-add (FMA) tanto para precisão simples como dupla
- Nova ALU de inteiros desenhada de raiz, otimizada para operações de 64 bits e precisão estendida

> *Descrição do diagrama:* Semelhante ao do SM Fermi anterior, mas com uma linha tracejada a apontar especificamente para os blocos "Core" individuais dentro da grelha, realçando o foco no desenho interno de cada core CUDA.

### Cached Memory Hierarchy (Hierarquia de Memória Cacheada)

- Primeira arquitetura de GPU a suportar uma verdadeira hierarquia de cache em combinação com memória partilhada on-chip
- Cache L1 por SM (por 32 cores) — melhora a largura de banda e reduz a latência
- Cache L2 unificada (768 KB) — partilha de dados rápida e coerente entre todos os cores da GPU

> *Descrição do diagrama:* O mesmo esquema do chip Fermi completo (blocos DRAM nas margens, Host Interface, GigaThread, bloco central "Unified L2 Cache"), com a legenda por baixo "Parallel DataCache™ Memory Hierarchy".

### Larger, Faster Memory Interface (Interface de Memória Maior e Mais Rápida)

- Interface de memória GDDR5 — 2x a velocidade da GDDR3
- Até 1 Terabyte de memória ligada à GPU — para operar em grandes conjuntos de dados

> *Descrição do diagrama:* Mesmo esquema do chip Fermi completo (DRAMs nas margens, L2 Cache central), ilustrando onde a interface de memória se liga ao chip.

### ECC

- Proteção ECC para:
  - DRAM — ECC suportado para memória GDDR5
  - Todas as memórias internas principais — ficheiro de registos, cache L1, cache L2
- Deteta erros de 2 bits, corrige erros de 1 bit (por palavra)

### GigaThread™ Hardware Thread Scheduler (Escalonador de Threads por Hardware)

- Gere hierarquicamente milhares de threads ativas simultaneamente
- Troca de contexto de aplicação 10x mais rápida
- Execução concorrente de kernels

> *Descrição do diagrama:* À esquerda, um bloco vertical rotulado "HTS" (Hardware Thread Scheduler) no topo, com dois blocos vazios por baixo (representando outras unidades). Uma linha liga este bloco a uma ampliação à direita mostrando o chip completo da GPU novamente (DRAMs, Host Interface, "GigaThread™" destacado, bloco central "Unified L2 Cache").

### GigaThread™ Hardware Thread Scheduler — Concurrent Kernel Execution + Faster Context Switch

> *Descrição do diagrama comparativo:* Dois painéis cinzentos lado a lado, cada um com um eixo "Time" vertical (de cima para baixo).
> - **Painel esquerdo — "Serial Kernel Execution":** Seis blocos coloridos empilhados verticalmente em sequência estrita, sem sobreposição: Kernel 1 (azul escuro), Kernel 2 (azul claro, barra longa), Kernel 2 (azul claro, barra curta), Kernel 3 (amarelo-verde), Kernel 4 (verde), Kernel 5 (rosa/magenta, barra longa) — cada um começa só depois do anterior terminar.
> - **Painel direito — "Parallel Kernel Execution":** Os mesmos kernels, mas organizados com sobreposição: Kernel 1 e Kernel 2 começam quase ao mesmo tempo (lado a lado na mesma "linha" temporal); uma pequena barra "3" aparece a seguir; depois Kernel 3, Kernel 4 e Kernel 5 aparecem lado a lado na mesma faixa temporal (executando concorrentemente); finalmente uma barra do Kernel 5 conclui. O tempo total ocupado é visivelmente mais curto do que no painel serial.

### GigaThread Streaming Data Transfer Engine (Motor de Transferência de Dados em Streaming)

- Motores DMA duplos
  - Transferência de dados simultânea CPU→GPU e GPU→CPU
  - Totalmente sobreposta com o tempo de processamento da CPU e da GPU

> *Descrição do diagrama do chip:* À esquerda, um bloco vertical com uma caixa vazia no topo e dois blocos rotulados "SDT" (Streaming Data Transfer) por baixo, ligados por uma linha a uma ampliação à direita do chip completo (DRAMs, Host Interface, GigaThread, Unified L2 Cache).

> *Descrição do "Activity Snapshot" (instantâneo de atividade):* Um eixo horizontal "Time" com uma seta. Quatro linhas, uma por kernel (Kernel 1 a Kernel 4), cada uma mostrando uma sequência de blocos coloridos: "CPU" (azul) → "SDT0 CPU→GPU" (laranja) → "GPU" (verde) → "SDT1 GPU→CPU" (laranja). As quatro linhas estão desfasadas/escalonadas no tempo, ilustrando como a transferência de dados de um kernel se sobrepõe ao processamento de outro, mantendo a GPU e os motores DMA constantemente ocupados.

### Enhanced Software Support (Suporte de Software Melhorado)

- Suporte completo de C++
  - Funções virtuais
  - Suporte de hardware para Try/Catch
- Suporte a chamadas de sistema
  - Suporte para pipes, semáforos, printf, etc.
- Endereçamento de memória unificado de 64 bits

### Changes for Fermi from optimization POV (Mudanças na Fermi do Ponto de Vista da Otimização)

- As operações de memória são feitas por warp (32 threads) — memória global, memória partilhada
- Memória partilhada:
  - 16 ou 48KB
  - Agora 32 bancos, cada um com 32 bits de largura
- Cache L1 por multiprocessador
  - Ajuda com acessos desalinhados, acessos com stride, e algum "spilling" de registos
- Dual-issue muito melhorado:
  - Pode emitir em dual-issue pares fp32, fp32-mem, fp64-mem, etc.
- Execução concorrente de kernels
  - Múltiplos kernels podem executar simultaneamente

---

*Fim do documento. Convertido a partir do PDF original "Advanced CUDA Programming" (NVIDIA Corporation, 2010), com as descrições de diagramas e capturas de ecrã produzidas manualmente para substituir o conteúdo gráfico.*
