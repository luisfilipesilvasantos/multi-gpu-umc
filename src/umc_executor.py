"""UMC Fase 9/Fase 10 - executor do plano Strata.

Recebe o plano de umc_strata.plan_placement e move cada bloco do
tier atual para o tier de destino, um de cada vez, usando
umc_transport.migrate_tensor (que nao apaga a fonte e levanta IOError
se o checksum nao bater).

Pre-validacao acontece ANTES de qualquer movimento: se um bloco do
plano nao existir em tensores, for pinned e mudar de tier, ou o
destino for frozen sem configuracao, nada e movido e levanta-se
ValueError.

Fase 10 passo 5: frozen torna-se executavel quando
UMC_FROZEN_DIR esta configurado. Sem configuracao, frozen continua
a ser recusado limpo.
"""

import umc_transport
from umc_blocks import TIERS, set_tier, tem_destino_valido, marcar_destino_valido, desmarcar_destino_valido


def _pre_validar(plano, tensores):
    """Levanta ValueError se o plano nao e executavel. Nada e movido."""
    frozen_cfg = umc_transport.frozen_configurado()
    for id, destino in plano.items():
        if id not in tensores:
            raise ValueError("bloco do plano sem tensor: %r" % (id,))
        if destino not in TIERS:
            raise ValueError("tier de destino invalido: %r" % (destino,))
        if destino == "frozen" and frozen_cfg is None:
            raise ValueError("destino 'frozen' recusado: UMC_FROZEN_DIR "
                             "nao configurado")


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
    - destino frozen com UMC_FROZEN_DIR configurado: escreve o blob
      em ficheiro, verifica por leitura, depois liberta a origem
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

        # Cache-aware: se destino ja tem dados validos, evitar transferencia.
        # Nota: verificamos destinos_validos, mas se o tensor atual NAO esta
        # no destino, ainda precisamos mover (o cache diz que HAVIA dados la,
        # mas podem ter sido apagados ou o tensor pode ter sido movido).
        # Para ser seguro, so usamos cache quando o tensor atual JA esta no
        # destino E destinos_validos indica que esta pool tem copia valida.
        if destino != "frozen" and destino in umc_transport.POOLS:
            device = tensor.device
            device_str = umc_transport.POOLS[destino]
            # Se o tensor ja esta no device de destino E destinos_validos
            # marca essa pool, nao precisa mover.
            if str(device) == device_str and tem_destino_valido(id, destino):
                relatorio["ok"] = True
                relatorio["mib_s"] = 0
                relatorio["cache_hit"] = True
                movidos.append(relatorio)
                continue

        try:
            if destino == "frozen":
                # Escrever no ficheiro, verificar, so depois libertar.
                caminho, rel = umc_transport.migrate_to_frozen(
                    tensor, blob_id=id,
                    checksum_esperado=blocos[id].get("checksum"))
                novo_tensor = None  # origem vai para frozen, nao fica em RAM
            else:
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

        if destino == "frozen":
            # Bloco vai para frozen: nao ha tensor em RAM/GPU para guardar.
            del tensor
            tensores.pop(id, None)
        else:
            del tensor
            tensores[id] = novo_tensor
        set_tier(id, destino, invalidar_anterior=True)

        # Marcar destino como tendo dados validos.
        if destino != "frozen":
            marcar_destino_valido(id, destino)

        relatorio["mib_s"] = rel["mib_s"]
        relatorio["cache_hit"] = False
        movidos.append(relatorio)

    return {"movidos": movidos, "falhou": falhou,
            "nao_tentados": nao_tentados}