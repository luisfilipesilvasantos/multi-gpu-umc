"""UMC Fase 8 - registo de blocos em memoria com heat (Strata).

So stdlib. Sem threads, sem ficheiros, sem GPU.
Cada bloco: id, size_mb, tier, heat, acessos, ultimo_acesso,
checksum, pinned.
"""

import time

TIERS = ("gpu0", "gpu1", "ram", "frozen")

_blocks = {}


def register(id, size_mb, tier, checksum=None, pinned=False,
             fase=None, expert=None):
    """Regista um bloco novo. Recusa id duplicado e size_mb <= 0.

    fase e expert sao tags opcionais (texto ou None). Se fornecidas,
    devem ser strings; valores nao-string e nao-None levantam ValueError.
    """
    if id in _blocks:
        raise ValueError("id duplicado: %r" % (id,))
    if size_mb <= 0:
        raise ValueError("size_mb tem de ser > 0: %r" % (size_mb,))
    if tier not in TIERS:
        raise ValueError("tier invalido: %r (validos: %s)" % (tier, TIERS))
    for nome, valor in (("fase", fase), ("expert", expert)):
        if valor is not None and not isinstance(valor, str):
            raise ValueError("%s tem de ser texto ou None: %r" % (nome, valor))
    bloco = {
        "id": id,
        "size_mb": int(size_mb),
        "tier": tier,
        "heat": 0.0,
        "acessos": 0,
        "ultimo_acesso": 0.0,
        "checksum": checksum,
        "pinned": bool(pinned),
        "fase": fase,
        "expert": expert,
        "destinos_validos": set(),
    }
    _blocks[id] = bloco
    return dict(bloco)


def touch(id, peso=1.0):
    """Marca um acesso: acessos +1, heat += peso, ultimo_acesso = agora."""
    bloco = _blocks[id]
    bloco["acessos"] += 1
    bloco["heat"] += float(peso)
    bloco["ultimo_acesso"] = time.time()
    return dict(bloco)


def marcar_destino_valido(id, destino):
    """Marca que o bloco tem dados validos no pool destino."""
    if id not in _blocks:
        raise KeyError("bloco nao registado: %r" % (id,))
    _blocks[id].setdefault("destinos_validos", set()).add(destino)


def desmarcar_destino_valido(id, destino):
    """Remove a marca de que o bloco tem dados validos no pool destino."""
    if id not in _blocks:
        raise KeyError("bloco nao registado: %r" % (id,))
    _blocks[id].get("destinos_validos", set()).discard(destino)


def tem_destino_valido(id, destino):
    """Verifica se o bloco tem dados validos no pool destino."""
    if id not in _blocks:
        raise KeyError("bloco nao registado: %r" % (id,))
    return destino in _blocks[id].get("destinos_validos", set())


def decay(fator=0.5):
    """Multiplica o heat de todos os blocos por fator (0 < fator < 1)."""
    if not 0 < fator < 1:
        raise ValueError("fator tem de ser 0 < fator < 1: %r" % (fator,))
    for bloco in _blocks.values():
        bloco["heat"] *= fator


def get(id):
    """Devolve uma copia do bloco. KeyError se nao existir."""
    return dict(_blocks[id])


def remove(id):
    """Remove um bloco. Recusa bloco pinned."""
    bloco = _blocks[id]
    if bloco["pinned"]:
        raise ValueError("bloco pinned nao removivel: %r" % (id,))
    del _blocks[id]


def set_tier(id, tier, invalidar_anterior=None):
    """Muda o tier atual de um bloco depois de uma migracao real.
    Recusa id inexistente e tier invalido. Devolve copia do bloco.

    invalidar_anterior: se fornecido (True), remove o tier anterior de
    destinos_validos para evitar cache hits falsos apos movimento.
    """
    if id not in _blocks:
        raise KeyError("bloco nao registado: %r" % (id,))
    if tier not in TIERS:
        raise ValueError("tier invalido: %r (validos: %s)" % (tier, TIERS))

    anterior = _blocks[id]["tier"]
    _blocks[id]["tier"] = tier

    # Invalidar o tier anterior se pedido
    if invalidar_anterior and anterior != tier:
        _blocks[id].get("destinos_validos", set()).discard(anterior)

    return dict(_blocks[id])


def atualizar_tier(id, tier, destino_valido=None):
    """Muda o tier e opcionalmente marca/desmarca destino valido.

    Args:
        destino_valido: None (nao mexe), pool (marca), ou False (desmarca).
    """
    if id not in _blocks:
        raise KeyError("bloco nao registado: %r" % (id,))
    if tier not in TIERS:
        raise ValueError("tier invalido: %r (validos: %s)" % (tier, TIERS))

    _blocks[id]["tier"] = tier

    if destino_valido is not None:
        if destino_valido is False:
            desmarcar_destino_valido(id, tier)
        else:
            marcar_destino_valido(id, destino_valido)

    return dict(_blocks[id])


def snapshot():
    """Lista de dicts ordenada por heat descendente, desempate por id."""
    blocos = [dict(b) for b in _blocks.values()]
    blocos.sort(key=lambda b: (-b["heat"], b["id"]))
    return blocos


def blocos_da_fase(fase):
    """Ids dos blocos registados com a tag fase igual a fase.
    Devolve lista ordenada por id. Fase None nao e aceite como filtro."""
    if fase is None:
        raise ValueError("fase nao pode ser None em blocos_da_fase()")
    return sorted(id for id, b in _blocks.items() if b.get("fase") == fase)


def blocos_do_expert(expert):
    """Ids dos blocos registados com a tag expert igual a expert.
    Devolve lista ordenada por id. Expert None nao e aceite como filtro."""
    if expert is None:
        raise ValueError("expert nao pode ser None em blocos_do_expert()")
    return sorted(id for id, b in _blocks.items() if b.get("expert") == expert)
