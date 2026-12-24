"""UMC Fase 10 passo 1 - perfis declarativos de pool, so validacao.

Um perfil declara quantos MB uma aplicacao pode pedir em cada tier.
Nao toca em GPU, nao planeja, nao migra: apenas carrega e valida, e
depois devolve as capacidades a usar no plan().

Esquema aceito (dict Python ou JSON):

    {
      "version": 1,
      "perfis": {
        "comfyui-video": {
          "quotas_mb": {"gpu0": 14336, "gpu1": 8192, "ram": 16384},
          "prioridade": "alta",
          "scheduler": "fixed"
        }
      }
    }

Quotas sao maximos por tier, nao capacidades nominais. Validadas
sempre contra a capacidade UTIL (nominal menos margem de packing),
para o plano nao encher uma GPU ate ao limite nominal.

Regras de rejeicao, todas com ValueError e mensagem clara:
  - version tem de ser 1;
  - nome entre 1 e 64 caracteres;
  - quotas: MB inteiros >= 0, apenas em tiers conhecidos, e nunca
    acima da capacidade util do tier;
  - scheduler em {"fixed", "equal", "best-effort"};
  - prioridade em {"baixa", "normal", "alta", "maxima"}.

A soma das quotas fica coberta pela validacao por tier: a soma maxima
que os tiers individuais permitem e identica ao teto do pool, por
isso uma verificacao separada de soma nao rejeitaria nada.
"""

import re

NOMES = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

ORDEM_TIERS = ("gpu0", "gpu1", "ram", "frozen")

NOMINAIS = {"gpu0": 16384, "gpu1": 12288, "ram": 32768, "frozen": 0}

DEFAULT_MARGEM = {"gpu0": 1024, "gpu1": 1024, "ram": 0, "frozen": 0}

SCHEDULERS = ("fixed", "equal", "best-effort")

PRIORIDADES = ("baixa", "normal", "alta", "maxima")


class PerfilInvalido(ValueError):
    """Perfil mal formado. Mensagem explica o campo e o valor."""


def _nominal_frozen():
    """Capacidade nominal do tier frozen em MB.

    Com UMC_FROZEN_DIR configurado, usa o espaco disponivel no
    filesystem (em MB, trunca a 1 GB para nao exigir validacao de
    disco). Sem configuracao, devolve 0 — frozen nao e executavel.
    """
    import os as _os
    caminho = _os.environ.get("UMC_FROZEN_DIR", "")
    if not caminho or not caminho.strip():
        return 0
    caminho = caminho.strip()
    try:
        usage = _os.statvfs(caminho) if hasattr(_os, "statvfs") else None
        if usage is None:
            # Windows: usar shutil.disk_usage
            import shutil
            du = shutil.disk_usage(caminho)
            disponivel = du.free
        else:
            disponivel = usage.f_bavail * usage.f_frsize
        mb = max(0, int(disponivel / (1024 * 1024)))
        return min(mb, 1024 * 1024)  # caps a 1 TB por seguranca
    except Exception:
        return 0


def _nominais():
    """NOMINAIS com frozen actualizado pela configuracao do disco."""
    base = dict(NOMINAIS)
    base["frozen"] = _nominal_frozen()
    return base


def _margens(margem_mb):
    """Normaliza a margem de packing para os 4 tiers, em MB."""
    if margem_mb is None:
        return dict(DEFAULT_MARGEM)
    if not isinstance(margem_mb, dict):
        raise PerfilInvalido("margem_mb tem de ser dict ou None, "
                             "recebido %s" % type(margem_mb).__name__)
    saida = {}
    for tier in ORDEM_TIERS:
        valor = margem_mb.get(tier, DEFAULT_MARGEM.get(tier, 0))
        if not isinstance(valor, int) or isinstance(valor, bool):
            raise PerfilInvalido("margem_mb[%r] tem de ser int, "
                                  "recebido %r" % (tier, valor))
        if valor < 0:
            raise PerfilInvalido("margem_mb[%r] tem de ser >= 0, "
                                  "recebido %r" % (tier, valor))
        saida[tier] = valor
    return saida


def capacidade_util(margem_mb=None):
    """Capacidades reais usaveis: nominal - margem de packing."""
    margens = _margens(margem_mb)
    noms = _nominais()
    util = {}
    for tier in ORDEM_TIERS:
        util[tier] = max(0, noms[tier] - margens[tier])
    return util


def _validar_nome(nome):
    if not isinstance(nome, str) or not nome:
        raise PerfilInvalido("nome tem de ser texto nao vazio, "
                             "recebido %r" % (nome,))
    if len(nome) > 64:
        raise PerfilInvalido("nome demasiado longo: %d caracteres "
                             "(max 64): %r" % (len(nome), nome))
    if not NOMES.match(nome):
        raise PerfilInvalido("nome invalido: %r (permite letras, "
                             "digitos, '_', '-' e '.'; comecar por "
                             "letra ou digito)" % (nome,))


def _validar_quota_tier(tier, valor, margens):
    if tier not in ORDEM_TIERS:
        raise PerfilInvalido("tier desconhecido em quotas_mb: %r "
                             "(validos: %s)"
                             % (tier, ", ".join(ORDEM_TIERS)))
    if isinstance(valor, bool) or not isinstance(valor, int):
        raise PerfilInvalido("quotas_mb[%r] tem de ser int, "
                             "recebido %r" % (tier, valor))
    if valor < 0:
        raise PerfilInvalido("quota negativa em quotas_mb[%r]: %r"
                             % (tier, valor))
    noms = _nominais()
    util = max(0, noms[tier] - margens[tier])
    if valor > util:
        raise PerfilInvalido(
            "quota acima da capacidade util de %s: %d MB pedido, "
            "util = %d MB (nominal %d menos margem %d)"
            % (tier, valor, util, noms[tier], margens[tier]))


def _validar_perfil(nome, perfil, margens):
    """Valida um perfil e devolve-o normalizado."""
    if not isinstance(perfil, dict):
        raise PerfilInvalido("perfil %r tem de ser dict, recebido %s"
                             % (nome, type(perfil).__name__))

    known = {"quotas_mb", "prioridade", "scheduler"}
    extra = set(perfil) - known
    if extra:
        raise PerfilInvalido("campos desconhecidos no perfil %r: %s "
                             "(validos: %s)"
                             % (nome, sorted(extra), sorted(known)))

    quotas = perfil.get("quotas_mb")
    if not isinstance(quotas, dict) or not quotas:
        raise PerfilInvalido("perfil %r: quotas_mb tem de ser um dict "
                             "com pelo menos 1 tier" % (nome,))

    for tier, valor in sorted(quotas.items()):
        _validar_quota_tier(tier, valor, margens)

    scheduler = perfil.get("scheduler", "best-effort")
    if scheduler not in SCHEDULERS:
        raise PerfilInvalido("perfil %r: scheduler invalido %r "
                             "(validos: %s)"
                             % (nome, scheduler, ", ".join(SCHEDULERS)))

    prioridade = perfil.get("prioridade", "normal")
    if prioridade not in PRIORIDADES:
        raise PerfilInvalido("perfil %r: prioridade invalida %r "
                             "(validas: %s)"
                             % (nome, prioridade, ", ".join(PRIORIDADES)))

    # Sem verificacao extra de soma em "fixed": a soma maxima que as
    # quotas individuais podem atingir e identica ao teto do pool, por
    # isso uma verificacao de soma nunca rejeitaria nada. O caso
    # "soma impossivel" cai na validacao por tier acima, que recusa
    # qualquer quota acima da capacidade util.

    return {
        "nome": nome,
        "quotas_mb": {tier: quotas[tier] for tier in sorted(quotas)},
        "prioridade": prioridade,
        "scheduler": scheduler,
    }


def carregar(documento, margem_mb=None):
    """Valida o documento e devolve {version, perfis, margens,
    capacidade_util}. Levanta PerfilInvalido se algo falhar."""
    if not isinstance(documento, dict):
        raise PerfilInvalido("documento tem de ser dict, recebido %s"
                             % type(documento).__name__)

    known = {"version", "perfis"}
    extra = set(documento) - known
    if extra:
        raise PerfilInvalido("campos desconhecidos no documento: %s "
                             "(validos: %s)" % (sorted(extra), sorted(known)))

    version = documento.get("version")
    if version != 1:
        raise PerfilInvalido("version tem de ser 1, recebido %r"
                             % (version,))

    perfis = documento.get("perfis")
    if not isinstance(perfis, dict) or not perfis:
        raise PerfilInvalido("campo perfis tem de ser um dict com pelo "
                             "menos 1 perfil")

    margens = _margens(margem_mb)
    util = capacidade_util(margens)

    saida = {}
    for nome, perfil in perfis.items():
        _validar_nome(nome)
        saida[nome] = _validar_perfil(nome, perfil, margens)

    return {"version": version, "perfis": saida, "margens": margens,
            "capacidade_util": util}


def carregar_json(texto, margem_mb=None):
    """Igual a carregar(), mas o documento vem de texto JSON."""
    import json
    try:
        documento = json.loads(texto)
    except ValueError as exc:
        raise PerfilInvalido("JSON invalido: %s" % (exc,))
    return carregar(documento, margem_mb=margem_mb)


def perfil(documento, nome, margem_mb=None):
    """Valida o documento e devolve apenas o perfil pedido."""
    dados = carregar(documento, margem_mb=margem_mb)
    try:
        return dados["perfis"][nome]
    except KeyError:
        raise PerfilInvalido("perfil nao existe: %r (existentes: %s)"
                             % (nome, sorted(dados["perfis"])))


def capacidades_do_perfil(perfil_validado, margem_mb=None):
    """Capacidades a usar no plan(): quota do perfil para cada tier.

    frozen usa a quota declarada no perfil (validada contra a
    capacidade do disco em _nominal_frozen). Se o perfil nao declara
    frozen, devolve 0 como antes.
    """
    quotas = perfil_validado["quotas_mb"]
    return {tier: quotas.get(tier, 0) for tier in ORDEM_TIERS}