"""UMC Fase 8 - placement Strata, so plano. Sem GPU, sem migrar.

plan_placement(blocos, capacidades_mb) recebe a lista de dicts
do snapshot() de umc_blocks e as capacidades por tier em MB, e
devolve {"plano": {id: tier_destino}, "overflow": [ids],
"totais": {tier: {"usado_mb": n, "capacidade_mb": n,
"n_blocos": n}}}.

Regras: pinned fica onde esta e consome capacidade desse tier
primeiro; restantes por heat descendente (desempate: maior
size_mb primeiro, depois id); cada bloco vai para o tier mais
quente com espaco livre suficiente, ordem
gpu0 > gpu1 > ram > frozen. Bloco que nao cabe em nenhum tier
vai para "frozen" e fica marcado em "overflow".
Nao executa migracao nenhuma: quem chama decide e verifica
checksum antes de libertar a fonte.
"""

ORDEM_TIERS = ("gpu0", "gpu1", "ram", "frozen")


def tier_inicial(size_mb, heat, capacidades_mb, uso=None,
                 frozen_disponivel=True):
    """Tier inicial para um bloco novo, pelo plano Strata.

    Em vez de nascer sempre em RAM e migrar depois, o cliente
    pergunta aqui qual e o tier mais quente com espaco. Regras:
    - heat alto (>= 1.0) tenta primeiro os tiers de GPU;
    - heat baixo vai directo para RAM (frio nao justifica GPU);
    - gpu0 > gpu1 > ram, sempre o mais quente com espaco;
    - sem espaco em nenhum tier: "frozen" se configurado, senao
      "ram" (o bloqueador decide se recusa).

    uso: dict {tier: MB} ja ocupado, opcional. Se None, assume
    0 em todos os tiers (bloco isolado).

    Devolve (tier, overflow): overflow=True se o bloco nao coube
    em nenhum tier e foi marcado para frozen/ram com overflow.
    """
    if uso is None:
        uso = {tier: 0 for tier in ORDEM_TIERS}
    cap = {tier: int(capacidades_mb.get(tier, 0)) for tier in ORDEM_TIERS}

    # Heat alto: comeca pelos tiers de GPU. Heat baixo: salta GPUs.
    ordem = ["gpu0", "gpu1", "ram"] if heat >= 1.0 else ["ram"]

    for tier in ordem:
        if uso.get(tier, 0) + size_mb <= cap.get(tier, 0):
            return tier, False

    # Sem espaco nos tiers quentes: frozen se configurado, senao ram.
    if frozen_disponivel:
        return "frozen", True
    return "ram", True


def plan_placement(blocos, capacidades_mb):
    livre = {tier: int(capacidades_mb.get(tier, 0)) for tier in ORDEM_TIERS}
    plano = {}
    overflow = []
    totais = {
        tier: {
            "usado_mb": 0,
            "capacidade_mb": int(capacidades_mb.get(tier, 0)),
            "n_blocos": 0,
        }
        for tier in ORDEM_TIERS
    }

    def colocar(bloco, tier):
        plano[bloco["id"]] = tier
        livre[tier] -= bloco["size_mb"]
        totais[tier]["usado_mb"] += bloco["size_mb"]
        totais[tier]["n_blocos"] += 1

    # pinned primeiro: fica onde esta, consome esse tier
    restantes = []
    for bloco in blocos:
        if bloco["pinned"]:
            colocar(bloco, bloco["tier"])
        else:
            restantes.append(bloco)

    restantes.sort(key=lambda b: (-b["heat"], -b["size_mb"], b["id"]))

    for bloco in restantes:
        destino = None
        for tier in ORDEM_TIERS:
            if livre[tier] >= bloco["size_mb"]:
                destino = tier
                break
        if destino is None:
            destino = "frozen"
            overflow.append(bloco["id"])
        colocar(bloco, destino)

    return {"plano": plano, "overflow": overflow, "totais": totais}
