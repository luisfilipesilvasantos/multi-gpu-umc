# Placa PCIe UMC - Memoria Dedicada Gerida

Documento de conceito, 24 de dezembro de 2026. Sintese da analise
feita com o GPT Astra e revista contra o desenho atual do UMC.
Nada disto esta construido ou instalado; e o horizonte de hardware
depois do gestor em software estar provado.

## Ideia

![Arquitetura da placa PCIe UMC](assets/arquitetura-placa.svg)

Placa PCIe com memoria propria (32-64 GB DDR), controlador FPGA e
interface PCIe, reconhecida pelo Windows 11 como dispositivo
independente com driver proprio. O UMC e o firmware/gestor: indice
de blocos com codigo unico, checksum, heat, prioridades e journal.
A placa e mais um tier do pool, nao uma GPU fingida.

Hierarquia de tiers:

0. VRAM RTX 5060 Ti 16 GB (cuda:0)
1. VRAM RTX 3060 12 GB (cuda:1)
2. RAM do computador (32 GB do pool)
3. Memoria da placa PCIe UMC (32-64 GB)
4. Frozen em disco (emergencia)

![Prioridade dos tiers UMC](assets/tiers.svg)

## Porque nao CXL neste PC

A ASUS Prime B450-Plus e o Ryzen 9 5950X nao suportam CXL. A placa
usaria PCIe convencional com driver proprio (KMDF, IOCTL, DMA,
MSI/MSI-X, INF assinado). Aparecer no Gestor de Dispositivos nao a
faz aparecer como GPU nem aumenta a memoria virtual do Windows; o
UMC acede-lhe pela API do driver.

## Componentes

- FPGA Kintex UltraScale+ candidato (PCIe Gen3 x8, controlador DDR,
  DMA, gestao de blocos). Artix-7 so para aprendizagem. ASIC nao
  para comecar: FPGA permite desenvolver, testar e atualizar.
- Memoria DDR4 na primeira versao (16-32 GB), PCB preparada para
  revisao de 64 GB. GDDR6 exige controlador e routing muito mais
  exigentes; nao para o primeiro prototipo.
- BAR com registos de estado, motor DMA, indice de blocos no
  controlador (id, endereco, tamanho, checksum, heat, prioridade,
  estado, ultimo acesso).

## Desempenho honesto

Larguras teoricas PCIe por direcao, antes de overhead:
Gen3 x4 = 3,94 GB/s; Gen3 x8 = 7,88 GB/s; Gen3 x16 = 15,75 GB/s;
Gen4 x8 = 15,75 GB/s; Gen4 x16 = 31,51 GB/s.

Nao iguala VRAM GDDR ligada diretamente a GPU. E um nivel adicional
para blocos, modelos e cache. DMA direto para VRAM NVIDIA exige
mecanismos suportados (GPUDirect RDMA quando disponivel) ou
passagem pela RAM; nao basta enviar um endereco arbitrario.

Integridade: a regra do UMC e SHA-256 por bloco, verificar antes
de libertar a origem. CRC32 no FPGA pode apanhar erros de
transmissao, mas nao substitui a prova SHA-256.

## Fabrico

A PCBWay fabrica e monta a partir de ficheiros completos (Gerber,
BOM, pick-and-place, desenho de montagem, esquema). Nao desenha o
sistema. Routing PCIe/DDR exige controlo de impedancia, pares
diferenciais, planos de referencia e alimentacao limpa; 10-14
camadas a validar por estudo de integridade de sinal. Alimentacao
pelo slot PCIe nao se assume suficiente sem verificar limites.

## Plano em fases

1. Prototipo FPGA PCIe em placa de desenvolvimento: endpoint, BAR,
   comunicacao com Windows, leitura/escrita.
2. Memoria DDR4 externa: controlador, integridade, largura medida.
3. DMA e driver KMDF: transferencias RAM-placa, estabilidade.
4. PCB propria: esquema, routing, validacao, envio a PCBWay.
5. Integracao UMC: API, blocos, checksums, migracao entre tiers.

Nao mandar fabricar de imediato uma placa de 64 GB.

## Custos indicativos de prototipo

Valores de planeamento, nao cotacoes: placa de desenvolvimento FPGA
300-1500 EUR; memoria DDR4 100-400 EUR; PCB e montagem inicial
200-700 EUR; componentes auxiliares 100-300 EUR; testes e
depuracao 200-800 EUR. Engenharia FPGA, routing de alta velocidade,
IPs comerciais e revisoes podem multiplicar o total.

## Decisao de desenho

Primeira placa: memoria PCIe com DMA (opcao A), 32 GB DDR4, PCIe
Gen3 x8. Computacao no FPGA (opcao B) so depois de comunicacao, DMA
e controlador provados.

## Relacao com o UMC atual

O gestor em software vem primeiro: pool 60 GB (5060 Ti 16 + 3060 12
+ RAM 32), Strata por heat, troca de fase frio-primeiro, perfis
declarativos, journal atomico e tier frozen, provados nas Fases
6-10 do repositorio multi-gpu-umc. A placa seria o hardware que
torna fisica a mesma experiencia: um pool unico gerido, como um
DGX Spark em experiencia, sem prometer velocidade uniforme.
Capacidade soma; velocidade nao.

## Especificacao UMC-MA64

Especificacao tecnica consolidada da placa (arquitetura B, 64 GB DDR4, PCIe Gen3 x8), documento preliminar de engenharia, nao pronto para fabricacao: [UMC-MA64-especificacao-tecnica.md](UMC-MA64-especificacao-tecnica.md).
