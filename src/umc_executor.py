"""UMC Fase 9 - executor do plano Strata.

Recebe o plano de umc_strata.plan_placement e move cada bloco do
tier atual para o tier de destino, um de cada vez, usando
umc_transport.migrate_tensor (que nao apaga a fonte e levanta IOError
se o checksum nao bater).

Pre-validacao acontece ANTES de qualquer movimento: se um bloco do
plano nao existir em tensores, for pinned e mudar de tier, ou o
destino for frozen, nada e movido e levanta-se ValueError.

Transporte ainda nao sabe o tier frozen: mover para frozen e
recusado, tanto na pre-validacao como em execucao.
"""

import umc_transport
from umc_blocks import TIERS, set_tier


# Tier gelado ainda nao tem ficheiro mapeado proprio: o transporte
# nao consegue escrever la.
TIER_SEM_TRANSPORTE = "frozen"


def _pre_validar(plano, tensores):
    """Levanta ValueError se o plano nao e executavel. Nada e movido."""
    for id, destino in plano.items():
        if id not in tensores:
            raise ValueError("bloco do plano sem tensor: %r" % (id,))
        if destino not in TIERS:
            raise ValueError("tier de destino invalido: %r" % (destino,))
        if destino == TIER_SEM_TRANSPORTE:
            raise ValueError("destino %r recusado: transporte ainda "
                             "nao sabe esse tier" % (destino,))


def _plano_de(plano):
    """Aceita tanto o resultado de plan_placement (dict com a chave
    'plano') como o mapa {id: tier} por si so."""
    if isinstance(plano, dict) and "plano" in plano:
        return plano["plano"]
    return plano


def execute_plan(blocos, plano, tensores):
    """Move cada bloco do plano para o tier de destino, sequencial e
    um de cada vez.

    - destino igual ao tier atual: salta (sem mover, sem relatorio)
    - sucesso: substitui o tensor no dict e faz set_tier
    - falha: para ai, mantem o original desse bloco e os restantes
      ficam em nao_tentados

    Devolve {"movidos": [...], "falhou": [...], "nao_tentados": [...]},
    onde cada elemento e {"id", "de", "para", "ok", "mib_s"}.
    """
    mapa = _plano_de(plano)
    _pre_validar(mapa, tensores)

    movidos = []
    falhou = []
    nao_tentados = []

    # Ordem: destino mais frio primeiro (libertar VRAM antes de a
    # encher), e dentro do mesmo destino heat descendente.
    # A ordem do mapa e so o desempate final.
    ORDEM_DESTINO = {"frozen": 0, "ram": 1, "gpu1": 2, "gpu0": 3}
    pendentes = sorted(
        mapa,
        key=lambda id: (ORDEM_DESTINO[mapa[id]],
                        -blocos[id]["heat"], id))
    for id in pendentes:
        destino = mapa[id]
        bloco = blocos.get(id)
        atual = bloco["tier"]
        relatorio = {"id": id, "de": atual, "para": destino,
                     "ok": True, "mib_s": None}

        if atual == destino:
            continue

        tensor = tensores[id]
        try:
            novo_tensor, rel = umc_transport.migrate_tensor(
                tensor, destino)
        except Exception as exc:
            relatorio["ok"] = False
            relatorio["erro"] = str(exc)
            falhou.append(relatorio)
            nao_tentados = pendentes[pendentes.index(id) + 1:]
            break

        if not rel["ok"]:
            relatorio["ok"] = False
            relatorio["erro"] = "checksum falhou"
            falhou.append(relatorio)
            nao_tentados = pendentes[pendentes.index(id) + 1:]
            break

        del tensor
        tensores[id] = novo_tensor
        set_tier(id, destino)
        relatorio["mib_s"] = rel["mib_s"]
        movidos.append(relatorio)

    return {"movidos": movidos, "falhou": falhou,
            "nao_tentados": nao_tentados}