# Confirmação: unificação de VRAM multi-GPU (RTX 3060 + RTX 5060 Ti)

Baseado na análise do corpus ALL\_CUDA\_DOCS\_clean.md (CUDA Programming Guide, Release 13.5)

## Resumo

As afirmações feitas ao longo da conversa sobre a impossibilidade de unificar VRAM entre as duas GPUs (RTX 3060 Ampere + RTX 5060 Ti Blackwell, sem NVLink) mantêm-se. O corpus CUDA confirma e até reforça o ponto mais importante: as duas GPUs são de arquiteturas diferentes, e isso por si só já despoleta fallback automático para memória mapeada no Windows, independentemente de qualquer política de P2P específica de GeForce.

## UM multi-GPU — confirmação direta para arquiteturas diferentes (linhas 36956–37148)

Esta é a secção mais relevante para o hardware concreto em questão. O guia estabelece que no Windows, quando as GPUs envolvidas são de arquiteturas diferentes, o sistema recorre automaticamente a memória mapeada (host-staged) em vez de peer mapping direto — independentemente de a aplicação estar ou não a usar ambas as GPUs activamente.

A RTX 3060 é Ampere e a RTX 5060 Ti é Blackwell — arquiteturas diferentes. Isto confirma, pela própria documentação oficial da NVIDIA, exactamente o cenário descrito anteriormente: mesmo abstraindo da questão "GeForce tem ou não P2P", este par específico de GPUs já cai nesta cláusula de fallback automático, por serem gerações diferentes. O resultado prático (staging via RAM) é o mesmo que já tinha sido estabelecido.

## Secção P2P/Multi-Device — confirma o mecanismo geral (linhas 35834–36025)

O texto confirma que o peer access depende de `cudaDeviceCanAccessPeer()` devolver verdadeiro e de ser explicitamente activado via `cudaDeviceEnablePeerAccess()`; sem isso, as cópias entre devices continuam a ser staged através do host. Também menciona que o Compute Fabric Transport é uma alternativa pensada para fabrics NVLink de grande escala — reforça que é hardware NVLink/NVSwitch, não algo que software consiga simular.

Nota adicional: no Linux há uma restrição extra de IOMMU/ACS que pode bloquear P2P mesmo quando o hardware o suporta; o texto indica explicitamente que essa limitação de IOMMU não existe da mesma forma no Windows. É uma nuance a favor do Windows nesse ponto específico — mas irrelevante neste caso, porque a cláusula de "arquiteturas diferentes" acima já se aplica independentemente disso.

## VMM/Fabric Memory/CFT — confirma a necessidade de NVLink/NVSwitch (linhas 46641–48652)

O documento define Fabric Memory e Compute Fabric Transport como mecanismos que operam explicitamente sobre NVLink/NVSwitch, exigindo um daemon IMEX e, em Linux, dispositivos de carácter dedicados (`/dev/nvidia-caps-imex-channels`). Isto é infra-estrutura de datacenter (multi-nó, NVSwitch) — sem equivalente para PCIe puro, em Linux ou Windows. Confirma ponto-a-ponto a ideia de que a "unificação real" que os servidores fazem é hardware que nenhuma das duas GPUs em questão possui, não um truque de sistema operativo.

## Onde a afirmação não vem desta fonte

O guia de programação é agnóstico de SKU — não menciona "GeForce" a propósito de restrições de P2P em lado nenhum (confirmado por pesquisa no corpus inteiro). A alegação específica de que a NVIDIA desativa P2P em GeForce desde a geração Ampere veio de pesquisa web (declaração pública de um engenheiro da NVIDIA, reportada pela imprensa especializada), não deste documento — o guia não confirma nem contradiz isso directamente.

O que o guia confirma indirectamente é o padrão geral de segmentação entre linhas de produto: o modo TCC (Tesla Compute Cluster), outra funcionalidade "profissional", está explicitamente limitado a dispositivos das séries Tesla e Quadro. Isto é um indício, não uma prova sobre P2P especificamente.

## Conclusão

Nada no corpus contradiz as afirmações feitas. A secção de UM multi-GPU torna a conclusão ainda mais sólida, porque se aplica ao par exacto de GPUs em questão por serem arquiteturas diferentes, independentemente da questão GeForce-vs-Quadro. As afirmações sobre NCCL no Windows e sobre o suporte do DeepSpeed mantêm-se também — este corpus é sobre a CUDA Runtime/Driver API, não sobre frameworks de treino distribuído, pelo que não há sobreposição a verificar nesse ponto.
