# UMC-MA64 --- UMC PCIe Memory Accelerator

## Especificação técnica consolidada --- Arquitetura B, 64 GB DDR4, PCIe Gen3 x8

**Estado:** especificação preliminar de engenharia --- não é um projeto
pronto para fabricação.\
**Objetivo:** acelerador FPGA PCIe com memória DDR4 própria e motores de
processamento de dados, gerido pelo software UMC.

------------------------------------------------------------------------

## 1. Objetivo e âmbito

A UMC-MA64 é uma placa PCIe com FPGA, memória DDR4 soldada, controlador
de memória, motores de processamento e interface de comunicação com o
Windows. O UMC no computador gere alocação, migração, prioridades,
integridade e utilização dos blocos.

A placa não aparece como uma GPU NVIDIA nem transforma automaticamente a
sua DDR4 em VRAM. Aparece como dispositivo PCIe próprio, com driver e
API dedicados. O acesso à memória ocorre por DMA e por uma janela BAR
limitada.

### Funções principais

-   Armazenamento de dados em 64 GB de DDR4.
-   Transferências DMA entre RAM do host e memória da placa.
-   Cópias e transformações de blocos no FPGA.
-   CRC32 e monitorização de integridade.
-   Gestão de quatro canais DDR4 independentes.
-   Interface de controlo para o software UMC.
-   Monitorização de temperatura, erros e desempenho.

## 2. Arquitetura proposta

### 2.1 Blocos funcionais

1.  Computador host: Ryzen 9 5950X, motherboard B450 e Windows 11.
2.  Interface PCIe Gen3 x8: endpoint, BARs, DMA, MSI/MSI-X.
3.  FPGA: controlador central e tecido de processamento.
4.  Memória: quatro canais DDR4 independentes de 64 bits, 16 GB por
    canal.
5.  Firmware: scheduler, descritores, motores de cópia, transformação e
    CRC.
6.  Driver Windows: KMDF, DMA e IOCTL.
7.  Software UMC: API de alocação, índice de blocos e política de tiers.

### 2.2 Diagrama lógico

``` text
COMPUTADOR HOST (Windows)
        |
        | PCIe Gen3 x8
        v
FPGA XCKU15P (candidato, sujeito a validação)
  |-- PCIe Endpoint / BAR / MSI-X
  |-- DMA Read / DMA Write
  |-- AXI Interconnect / Memory Fabric
  |-- Processing Engine
  |     |-- Block Copy
  |     |-- CRC32
  |     |-- Tensor Stream / Transform
  |-- Scheduler / Descriptor Manager
  |
  +-- DDR4 Channel 0: 16 GB
  +-- DDR4 Channel 1: 16 GB
  +-- DDR4 Channel 2: 16 GB
  +-- DDR4 Channel 3: 16 GB
        |
        v
      UMC Host Software
```

### 2.3 Organização da memória

Proposta de topologia: quatro canais de 64 bits, cada um com oito
componentes x8 de 16 Gb (2 GB por componente), totalizando 16 GB por
canal e 64 GB no conjunto.

  Canal          Organização   Capacidade
  ----------- -------------- ------------
  DDR4-0        8 × 16 Gb x8        16 GB
  DDR4-1        8 × 16 Gb x8        16 GB
  DDR4-2        8 × 16 Gb x8        16 GB
  DDR4-3        8 × 16 Gb x8        16 GB
  **Total**     **32 chips**    **64 GB**

Esta topologia é uma proposta, não uma configuração MIG já validada. A
possibilidade de quatro interfaces independentes no FPGA, a
compatibilidade da densidade dos chips e a disponibilidade dos bancos de
I/O têm de ser provadas no Vivado antes de fechar o esquema.

## 3. Seleção preliminar de componentes

### 3.1 FPGA

Candidato: **AMD Xilinx Kintex UltraScale+ XCKU15P**, encapsulamento
candidato **FFVE1517**.

A seleção definitiva depende de: - Variante exata de speed grade e
temperatura. - Disponibilidade de transceivers e localização dos GTY
para PCIe. - Número e localização de bancos HP compatíveis com DDR4. -
Recursos de clock, lógica, BRAM/URAM e routing. - Compatibilidade dos
IPs PCIe e MIG com a versão do Vivado. - Resultado de síntese,
implementação e análise de timing.

Não comprar o FPGA antes de validar o part number completo e o projeto
Vivado.

### 3.2 Memória DDR4

Componente candidato: **Micron MT40A2G8SA-062E-IT:F**, DDR4 SDRAM 16 Gb,
organização x8. A referência exata, revisão, encapsulamento,
temperatura, disponibilidade e suporte no MIG têm de ser confirmados na
ficha técnica vigente e na ferramenta AMD.

Quantidade proposta: 32 componentes, oito por canal.

**Atenção:** variantes de densidade, velocidade e encapsulamento não são
intercambiáveis sem nova validação. Confirmar também a topologia de
rank, largura de dados e sinais de comando suportada pelo controlador.

### 3.3 Outros componentes

  -----------------------------------------------------------------------
  Função                  Candidato               Observação
  ----------------------- ----------------------- -----------------------
  Flash de configuração   Micron MT25QU512ABB ou  Confirmar interface,
                          alternativa aprovada    tensão e modo de
                                                  configuração

  EEPROM identificação    Microchip 24AA02E48     Confirmar tensão e
                                                  disponibilidade

  Conversão de potência   TI TPS546D24A ou        Dimensionar rail a
                          solução equivalente     rail; não assumir um
                                                  regulador único

  Sensores térmicos       TI TMP102 ou            Confirmar endereços e
                          equivalente             ligação

  Oscilador               SiTime ou equivalente   Frequência e jitter
                                                  conforme PCIe/FPGA

  Conector                PCIe x16 mecânico       Oito lanes elétricas

  Refrigeração            Dissipador e ventoinha  Dimensionar após
                                                  estimativa térmica
  -----------------------------------------------------------------------

Todos os componentes são candidatos. A BOM de compra exige números de
peça aprovados, datasheets, footprints, disponibilidade e alternativas
verificadas.

## 4. Esquema elétrico --- folhas

O esquema deve ser dividido em oito folhas:

1.  PCIe edge connector: lanes, REFCLK, PERST#, alimentação e GND.
2.  FPGA core: FPGA, configuração, JTAG, clocks e resets.
3.  DDR4 Channel 0.
4.  DDR4 Channel 1.
5.  DDR4 Channel 2.
6.  DDR4 Channel 3.
7.  Power management: reguladores, sequenciamento e monitorização.
8.  Auxiliar: Flash, EEPROM, sensores, ventilação e interfaces de
    depuração.

### 4.1 PCIe

Conector x16 mecânico, oito lanes elétricas: - PETp/n\[0:7\]:
transmissão do endpoint para o host. - PERp/n\[0:7\]: receção do host
para o endpoint. - REFCLKp/n: relógio de referência. - PERST#: reset. -
12 V e 3,3 V: alimentação conforme especificação PCIe. - GND: retorno.

A polaridade, lane reversal, clocking, AC coupling e pinagem devem
seguir o guia AMD e o IP PCIe escolhido. Não copiar uma pinagem de outro
encapsulamento.

### 4.2 DDR4 por canal

Cada canal utiliza oito componentes x8 em paralelo para formar um bus de
dados de 64 bits. Sinais a contemplar: - DQ\[63:0\]. - DQS diferencial
por byte lane. - DM/DBI conforme configuração. - Address, Bank Address e
Bank Group. - CK diferencial. - CKE, CS#, ODT, RESET# e ALERT# conforme
topologia.

A topologia, resistências, terminação, fly-by e regras de comprimento
têm de seguir a ficha Micron e as constraints geradas pelo MIG. Não
fixar valores ou pinout antes da geração do IP.

## 5. Alimentação e integridade elétrica

A alimentação deve incluir: - Entrada 12 V PCIe e proteção. - Rails
dedicados do FPGA: VCCINT, VCCBRAM, VCCAUX, rails de transceivers e
VCCO, conforme datasheet. - DDR4 VDD/VDDQ de 1,2 V e VPP de 2,5 V,
conforme componente. - VTT/VREF quando exigidos pela topologia e
controlador. - Sequenciamento de power-good e reset. - Medição de tensão
e temperatura. - Desacoplamento e análise de impedância da rede de
alimentação (PDN).

Os valores e correntes dos rails devem ser obtidos do AMD Power Design
Manager e dos datasheets. O TPS546D24A é apenas um candidato de
regulador; a seleção final depende de corrente, eficiência,
estabilidade, frequência, layout e requisitos de cada rail.

## 6. Pinout FPGA

O pinout final deve ser produzido com o part number exato
XCKU15P-FFVE1517 e validado no Vivado e nas ferramentas de pin planning.

  Região               Função                Estado
  -------------------- --------------------- ------------------------------
  GTY quad(s)          PCIe x8               Atribuir no Vivado
  Bancos HP            DDR4-0 a DDR4-3       Compatibilidade por provar
  Configuration pins   Flash/JTAG            Conforme guia do dispositivo
  GPIO                 Sensores e controlo   A atribuir

Não atribuir nomes de bolas BGA por estimativa. Cada pin deve ser
verificado em UG575, no package file e no I/O planning do Vivado. A
atribuição deve considerar VCCO por banco, DQS byte groups,
clock-capable pins e restrições dos MIG.

Ficheiros esperados: - fpga_pin_assignment.xlsx -
fpga_bank_voltage.xlsx - pcie_transceiver_assignment.xlsx -
ddr4_channel0_pinout.xlsx - ddr4_channel1_pinout.xlsx -
ddr4_channel2_pinout.xlsx - ddr4_channel3_pinout.xlsx -
fpga_pinout_validation.txt

## 7. Arquitetura RTL

Estrutura sugerida:

``` text
umc_ma64_rtl/
├── top/
│   ├── umc_ma64_top.sv
│   ├── reset_manager.sv
│   └── clock_manager.sv
├── pcie/
│   ├── pcie_endpoint.sv
│   ├── pcie_config.sv
│   ├── pcie_bar_controller.sv
│   ├── pcie_dma_read.sv
│   ├── pcie_dma_write.sv
│   └── pcie_interrupts.sv
├── memory/
│   ├── ddr4_channel0.sv
│   ├── ddr4_channel1.sv
│   ├── ddr4_channel2.sv
│   ├── ddr4_channel3.sv
│   ├── memory_fabric.sv
│   ├── memory_scheduler.sv
│   └── memory_allocator.sv
├── processing/
│   ├── processing_engine.sv
│   ├── block_copy_engine.sv
│   ├── crc32_engine.sv
│   ├── tensor_stream_engine.sv
│   └── data_transform_engine.sv
├── control/
│   ├── command_processor.sv
│   ├── descriptor_manager.sv
│   ├── status_registers.sv
│   └── performance_monitor.sv
└── interfaces/
    ├── axi_crossbar.sv
    └── axi_stream_router.sv
```

Os módulos PCIe e DDR4 devem instanciar IPs AMD oficiais e utilizar as
interfaces geradas por esses IPs. Um top-level ilustrativo não substitui
os wrappers reais, os clocks, resets, calibração e sinais físicos
completos.

### 7.1 Motores de processamento

-   Block Copy Engine: copiar blocos entre canais ou regiões.
-   CRC32 Engine: verificar integridade de blocos.
-   Tensor Stream Engine: streaming, segmentação, padding e reordenação.
-   Data Transform Engine: transformações simples de dados.
-   Memory Scheduler: arbitragem e prioridades entre canais.
-   Descriptor Manager: filas de comandos e conclusão.

O FPGA não é um substituto direto de CUDA ou de uma GPU. O objetivo
inicial é mover e transformar dados, reduzindo trabalho do CPU.

### 7.2 Operações de comando

  Código   Operação
  -------- -----------------
  0x01     HOST_TO_DDR
  0x02     DDR_TO_HOST
  0x03     DDR_COPY
  0x04     DDR_CRC32
  0x05     DDR_FILL
  0x06     DDR_TRANSFORM
  0x07     DDR_COMPARE
  0x08     GET_STATUS
  0x09     GET_PERFORMANCE

Cada descritor deve incluir command ID, operação, endereços, tamanho,
flags, checksum e opção de interrupção. Validar limites, alinhamento,
overflow e permissões antes de executar.

## 8. Constraints Vivado (XDC)

Ficheiros previstos: - umc_ma64_top.xdc - pcie_gen3.xdc - ddr4_ch0.xdc -
ddr4_ch1.xdc - ddr4_ch2.xdc - ddr4_ch3.xdc - clock_constraints.xdc -
constraints geradas pelos IPs

As constraints DDR4 e PCIe geradas pelo IP devem ser preservadas. Não
criar clocks fictícios nos pinos de referência dos transceivers. Definir
clocks, clock groups assíncronos, CDC, false paths e delays apenas com
base na topologia e documentação real.

### Regras de PCB

-   PCIe: impedância diferencial nominal conforme especificação e guia
    de referência.
-   DDR4: impedância, skew e comprimento conforme UG583 e regras do
    componente.
-   DQ/DQS: agrupamento por byte lane.
-   CK: par diferencial.
-   Address/command: topologia recomendada pelo MIG e Micron.
-   Planos de referência contínuos.
-   Evitar stubs e vias desnecessárias.
-   Simulação/validação SI quando exigida pela stackup e velocidade.

## 9. Interface PCIe e mapa BAR

### BAR0 --- registos

  Offset   Registo            Função
  -------- ------------------ ---------------
  0x000    DEVICE_ID          Identificação
  0x004    VERSION            Firmware
  0x008    STATUS             Estado
  0x00C    CONTROL            Comandos
  0x010    ERROR              Erros
  0x014    MEMORY_SIZE        Capacidade
  0x018    MEMORY_USED        Utilização
  0x01C    DMA_STATUS         Estado DMA
  0x020    INTERRUPT_STATUS   Interrupções
  0x024    TEMPERATURE        Temperatura
  0x028    PERFORMANCE        Desempenho

BAR2 pode fornecer uma janela de acesso limitada à memória. Não mapear
os 64 GB completos no BAR; usar uma janela móvel ou buffers DMA.

## 10. DMA e driver Windows

O driver deve ser desenvolvido em KMDF e utilizar os mecanismos de DMA
do Windows: - DMA enabler e DMA transactions. - Scatter/gather. - Common
buffers quando apropriado. - MSI/MSI-X, se suportado pelo endpoint e
driver. - Mapeamento de recursos BAR. - Tratamento PnP e gestão de
energia. - Compatibilidade com DMA remapping/IOMMU.

Estrutura sugerida:

``` text
umc_ma64_driver/
├── src/
│   ├── driver.c
│   ├── device.c
│   ├── pnp.c
│   ├── power.c
│   ├── dma.c
│   ├── interrupts.c
│   ├── bar.c
│   ├── ioctl.c
│   ├── memory.c
│   └── protocol.c
├── include/
│   ├── umc_ma64.h
│   ├── umc_ioctl.h
│   ├── umc_dma.h
│   └── umc_registers.h
├── installer/
│   └── umc_ma64.inf
└── tests/
```

Os códigos IOCTL devem ser definidos com CTL_CODE(), incluindo método de
transferência e permissões adequadas. O driver deve validar buffers e
não confiar em endereços físicos fornecidos diretamente pelo processo
utilizador.

A placa aparecerá como dispositivo PCIe próprio no Gestor de
Dispositivos, não como uma terceira GPU nem como VRAM NVIDIA.

## 11. Integração com GPUs

A via inicial e previsível é:

1.  UMC pede um bloco ao FPGA.
2.  FPGA lê a DDR4.
3.  DMA transfere para buffers RAM preparados pelo driver.
4.  Aplicação/driver gráfico disponibiliza os dados à GPU.
5.  GPU processa.
6.  Resultados regressam ao host e, se necessário, à placa.

Peer-to-peer PCIe direto para VRAM não é garantido. Depende de chipset,
topologia PCIe, drivers NVIDIA, IOMMU e suporte P2P. Não deve ser
requisito da primeira revisão.

## 12. PCB e fabricação

Proposta inicial: - Formato PCIe add-in card. - Conector x16 mecânico,
oito lanes elétricas. - Stackup candidata de 16 camadas. - Material de
baixa perda adequado à velocidade. - Espessura e cobre definidos pelo
fabricante após stackup. - FPGA BGA central. - Quatro grupos DDR4
próximos dos bancos correspondentes. - Reguladores distribuídos conforme
rails. - Dissipador ativo e sensores térmicos. - Acabamento ENIG
candidato.

O desenho físico depende do pinout validado, dos bancos HP, dos GTY e
das regras de routing DDR4/PCIe. Não existe ainda uma PCB roteada.

## 13. BOM preliminar

  Referência       Descrição                          Quantidade
  ---------------- ----------------------------- ---------------
  U1               XCKU15P-FFVE1517                            1
  U101--U108       Micron MT40A2G8SA candidato                 8
  U201--U208       Micron MT40A2G8SA candidato                 8
  U301--U308       Micron MT40A2G8SA candidato                 8
  U401--U408       Micron MT40A2G8SA candidato                 8
  U2               Flash QSPI compatível                       1
  U3               EEPROM identificação                        1
  U4--U7           Conversores DC/DC               A dimensionar
  U8               Sequenciador                                1
  U9--U12          Sensores térmicos                        2--4
  Y1               Oscilador                                   1
  J1               Conector PCIe x16                           1
  J2               Conector JTAG                               1
  FAN1             Ventoinha                                   1
  HS1              Dissipador FPGA                             1
  Cxxx/Rxxx/Lxxx   Passivos e desacoplamento            A fechar

A BOM final deve incluir fabricante, MPN, descrição, quantidade,
footprint, tensão, temperatura, lado de montagem, estado de ciclo de
vida e alternativa aprovada.

## 14. Entrega à PCBWay

Estrutura final de entrega:

``` text
UMC_MA64_PROJECT/
├── 01_SPECIFICATION/
├── 02_SCHEMATIC/
├── 03_FPGA/
│   ├── rtl/
│   ├── ip/
│   ├── constraints/
│   ├── simulation/
│   └── bitstream/
├── 04_PCB/
│   ├── gerber/
│   ├── drill/
│   ├── stackup/
│   └── routing_reports/
├── 05_BOM/
├── 06_MANUFACTURING/
│   ├── GERBER/
│   ├── DRILL/
│   ├── PICK_PLACE/
│   ├── ASSEMBLY_DRAWING/
│   └── FABRICATION_NOTES/
├── 07_WINDOWS_DRIVER/
└── 08_VALIDATION/
```

Ficheiros efetivamente exigidos para produção, conforme serviço
PCBWay: - Gerber RS-274X ou formato aceite. - NC Drill. - Stackup e
notas de fabricação. - BOM com MPN. - Pick-and-Place/Centroid. - Desenho
de montagem superior/inferior. - Instruções de montagem e polaridade. -
Ficheiros de teste, se aplicável.

A PCBWay fabrica a partir dos dados de engenharia. Não cria nem valida
por conta própria a arquitetura FPGA, pinout ou integridade de sinal.

## 15. Validação e critérios de aceitação

  Teste             Critério
  ----------------- ---------------------------------------
  Power rails       Dentro das tolerâncias dos datasheets
  JTAG              Identificação correta
  Flash             Configuração repetível
  PCIe              Enumeração e negociação Gen3 x8
  DDR4 canal 0--3   Calibração e teste integral sem erros
  Capacidade        64 GB utilizáveis após reservas
  DMA host→board    Dados corretos
  DMA board→host    Dados corretos
  CRC32             Resultado coincidente
  Processamento     Testes de referência aprovados
  Temperatura       Dentro dos limites
  Estabilidade      Teste prolongado sem erros

Testes de memória: walking ones/zeros, March tests, endereçamento,
concorrência entre canais, padrões pseudoaleatórios e teste prolongado.

## 16. Riscos e bloqueios técnicos

### Bloqueio principal: quatro canais DDR4

A compatibilidade de quatro controladores MIG de 64 bits no
XCKU15P-FFVE1517 não está demonstrada nesta especificação. É
obrigatório: 1. Criar as quatro instâncias MIG no Vivado. 2. Confirmar
bancos HP e pinos DQS compatíveis. 3. Confirmar a densidade e
organização dos chips Micron. 4. Verificar utilização de recursos e
clocks. 5. Executar síntese e implementação. 6. Confirmar timing e
constraints. 7. Validar alimentação e routing.

Se falhar, considerar: - FPGA com mais bancos de I/O e recursos
adequados. - Dois canais mais largos, se suportados e fisicamente
viáveis. - Memória de menor capacidade na primeira revisão. - Uma placa
de memória/controlador separada, se a arquitetura justificar.

### Outros riscos

-   A referência exata da DDR4 pode não ser suportada pela versão MIG
    selecionada.
-   O encapsulamento e speed grade do FPGA podem ter disponibilidade
    limitada.
-   A alimentação e refrigeração podem exigir mais área e camadas.
-   PCIe Gen3 x8 pode ser limitado pela topologia física da B450.
-   A transferência P2P para GPUs não é garantida.
-   A certificação EMC e elétrica será necessária para comercialização.

## 17. Plano de desenvolvimento recomendado

1.  **Fecho de componentes:** confirmar FPGA, package, speed grade e
    DDR4 exata.
2.  **Prova Vivado:** PCIe Gen3 x8 e quatro MIG, sem PCB própria.
3.  **Prova de memória:** simulação e hardware de desenvolvimento
    compatível.
4.  **Prova DMA:** driver KMDF e transferências com RAM do host.
5.  **RTL de processamento:** copy, CRC32 e transformação.
6.  **Esquema elétrico:** apenas depois da aprovação dos bancos e
    pinout.
7.  **PCB layout:** stackup, SI, PI, DDR4 e PCIe.
8.  **Revisão de engenharia:** DRC, ERC, timing e relatórios.
9.  **Protótipo PCBWay:** pequena quantidade para bring-up.
10. **Validação:** testes elétricos, térmicos, memória e DMA.
11. **Integração UMC:** API, alocação, migração e prioridades.

## 18. Referências técnicas

Consultar sempre as revisões atuais dos documentos oficiais: - AMD
Kintex UltraScale+ datasheet e documentação do XCKU15P. - AMD UG575 ---
Packaging and Pinouts. - AMD UG583 --- UltraScale Architecture PCB
Design User Guide. - AMD PG150 --- UltraScale Memory IP, quando
aplicável à versão e dispositivo. - AMD documentação do PCI Express
Integrated Block para UltraScale+. - Micron datasheet da família
MT40A2G8SA. - Microsoft Learn --- KMDF DMA, DMA transactions,
scatter/gather e PCIe driver development. - PCI-SIG --- especificação
PCI Express aplicável. - PCBWay --- requisitos atuais de Gerber, drill,
BOM e montagem.

## 19. Veredito

A UMC-MA64 é uma arquitetura de produto coerente, mas esta especificação
é uma base de engenharia e não uma autorização para fabricar. A
combinação de FPGA, quatro canais DDR4 de 16 GB e PCIe Gen3 x8 tem de
ser provada em ferramentas oficiais antes de congelar o esquema.

**Regra de libertação para fabricação:** não encomendar PCB nem memória
até existirem, no mínimo, projeto Vivado implementado, pinout exportado,
MIG validado, esquema ERC aprovado, layout DRC aprovado, análise de
potência e relatórios de integridade de sinal.
