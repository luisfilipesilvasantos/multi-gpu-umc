# NVIDIA Control Panel: as opções multi-GPU não gerem VRAM

## Resumo

Nenhuma opção do NVIDIA Control Panel faz gestão, união ou virtualização de VRAM entre GPUs. Todas as opções relacionadas com múltiplas GPUs são sobre **visibilidade e seleção** (qual GPU faz o quê), nunca sobre **partilhar ou estender memória** entre elas.

## CUDA - GPUs (em Manage 3D Settings)

Permite especificar uma ou mais GPUs a usar para aplicações CUDA — as GPUs não selecionadas simplesmente não são usadas por essas aplicações. É um filtro de visibilidade, equivalente a `CUDA_VISIBLE_DEVICES`, não gestão de memória — não une, não faz overflow, não faz nada com a VRAM em si.

## Preferred Graphics Processor

Escolhe qual processador gráfico uma aplicação usa; mudar esta definição não afeta programas já em execução, que continuam a usar o processador que já tinham. Isto é sobre qual GPU renderiza, não sobre partilhar ou estender VRAM entre as duas.

## Set Multi-GPU Configuration (herança do SLI)

"Disable multi-GPU mode" faz com que todas as GPUs corram independentemente, permitindo múltiplos ecrãs em cada uma, e a função "Span display with Surround" combina ecrãs para dar uma vista panorâmica em jogos de ecrã inteiro ou no desktop. Isto é tecnologia de renderização gráfica (frames partilhados entre GPUs para um jogo), descontinuada em grande parte desde que a NVIDIA deixou de investir em SLI — e mesmo quando existia, nunca geria VRAM, geria frames.

## Dedicate to PhysX

Permite dedicar uma GPU aos cálculos de física do PhysX — específico a essa biblioteca legada, irrelevante para o objetivo de unificar ou estender VRAM.

## Conclusão

O NVIDIA Control Panel não tem, nem nunca teve, uma funcionalidade de "VRAM virtual" ou pooling de memória entre GPUs — todas as opções multi-GPU que existem aí são sobre qual GPU faz o quê, nunca sobre partilhar ou estender a memória entre elas. Isto confirma, pela fonte mais acessível possível (o painel de controlo do utilizador comum), que não há atalho de configuração — a solução continua a ser por software, ao nível da aplicação (estilo Strata, layer split) ou ao nível do allocator (UMC, hook na Driver API + tiers).

Uma utilidade lateral da opção "CUDA - GPUs": pode servir para forçar temporariamente uma aplicação a só ver uma das duas placas — por exemplo, para testar o UMC isolado, sem outro processo a interferir na mesma GPU — mas continua a ser controlo de visibilidade, não a solução para unificar ou estender VRAM.
