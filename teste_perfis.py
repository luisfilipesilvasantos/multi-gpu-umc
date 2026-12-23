"""UMC Fase 10 passo 1 - teste dos perfis declarativos.

So stdlib, sem GPU e sem servico. Verifica os perfis validos do
esquema e as cinco rejeicoes pedidas no micro-prompt, cada uma com
erro claro e sem excecao silenciosa.

Corre UMA vez. Sem commit.
"""

import json
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
)

import umc_perfis as up

_falhas = []
_total = 0


def verifica(nome, condicao, detalhe):
    global _total
    _total += 1
    if condicao:
        print("  [PASS] %-58s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-58s %s" % (nome, detalhe))


def recusa(nome, fn, esperado):
    """Espera PerfilInvalido com 'esperado' na mensagem."""
    global _total
    _total += 1
    try:
        fn()
    except up.PerfilInvalido as exc:
        msg = str(exc)
        ok = esperado in msg
        if ok:
            print("  [PASS] %-58s PerfilInvalido: %s" % (nome, msg))
        else:
            _falhas.append(nome)
            print("  [FAIL] %-58s msg sem %r: %s" % (nome, esperado, msg))
    except Exception as exc:
        _falhas.append(nome)
        print("  [FAIL] %-58s tipo errado %s: %s"
              % (nome, type(exc).__name__, exc))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-58s aceitou o que devia recusar" % nome)


# ---------------------------------------------------------------------------
# Perfis validos: o esquema do umc-port-device-manager-windows.md
DOCUMENTO = {
    "version": 1,
    "perfis": {
        "comfyui-video": {
            "quotas_mb": {"gpu0": 14336, "gpu1": 8192, "ram": 16384},
            "prioridade": "alta",
            "scheduler": "fixed",
        },
        "llm-35b": {
            "quotas_mb": {"gpu0": 12288, "gpu1": 10240, "ram": 12288},
            "prioridade": "alta",
            "scheduler": "fixed",
        },
        "ambos": {
            "quotas_mb": {"gpu0": 15360, "gpu1": 11264, "ram": 30720},
            "prioridade": "normal",
            "scheduler": "best-effort",
        },
    },
}

print("=" * 70)
print("FASE 10 PASSO 1 - PERFIS DECLARATIVOS (sem tocar em GPUs)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[1] capacidade util = nominal - margem de packing")

util = up.capacidade_util()
print("  nominais : %s" % up.NOMINAIS)
print("  margem   : %s" % up.DEFAULT_MARGEM)
print("  util     : %s" % util)
verifica("gpu0 util = 15360 (16384 - 1024)", util["gpu0"] == 15360,
         "util=%r" % util["gpu0"])
verifica("gpu1 util = 11264 (12288 - 1024)", util["gpu1"] == 11264,
         "util=%r" % util["gpu1"])
verifica("ram util = 32768 (margem 0)", util["ram"] == 32768,
         "util=%r" % util["ram"])
verifica("frozen util = 0", util["frozen"] == 0, "util=%r" % util["frozen"])

# ---------------------------------------------------------------------------
print("\n[2] carregar() do documento com 3 perfis validos")

dados = up.carregar(DOCUMENTO)
verifica("version devolvida = 1", dados["version"] == 1,
         "version=%r" % dados["version"])
verifica("3 perfis carregados", len(dados["perfis"]) == 3,
         "n=%d" % len(dados["perfis"]))
verifica("comfyui-video presente", "comfyui-video" in dados["perfis"],
         "chaves=%s" % sorted(dados["perfis"]))

p = dados["perfis"]["comfyui-video"]
print("  comfyui-video normalizado: %s" % p)
verifica("scheduler fixed preservado", p["scheduler"] == "fixed",
         "scheduler=%r" % p["scheduler"])
verifica("prioridade alta preservada", p["prioridade"] == "alta",
         "prioridade=%r" % p["prioridade"])
verifica("quotas preservadas", p["quotas_mb"] == {
    "gpu0": 14336, "gpu1": 8192, "ram": 16384}, "quotas=%s" % p["quotas_mb"])

# ---------------------------------------------------------------------------
print("\n[3] capacidades_do_perfil() para o plan() local")

caps = up.capacidades_do_perfil(p)
print("  caps do comfyui-video: %s" % caps)
verifica("caps tem os 4 tiers", sorted(caps) == sorted(up.ORDEM_TIERS),
         "tiers=%s" % sorted(caps))
verifica("gpu0 = 14336", caps["gpu0"] == 14336, "gpu0=%r" % caps["gpu0"])
verifica("frozen = 0 (so overflow declarado)", caps["frozen"] == 0,
         "frozen=%r" % caps["frozen"])
# 14336 + 8192 + 16384 = 38912
soma_caps = sum(caps[t] for t in ("gpu0", "gpu1", "ram"))
verifica("soma das quotas = 38912 MB", soma_caps == 38912,
         "soma=%r MB" % soma_caps)

# ---------------------------------------------------------------------------
print("\n[4] perfil() e carregar_json()")

verifica("perfil('comfyui-video') devolve o mesmo dict",
         up.perfil(DOCUMENTO, "comfyui-video") == p,
         "igual=%s" % (up.perfil(DOCUMENTO, "comfyui-video") == p))

texto = json.dumps(DOCUMENTO)
dados_json = up.carregar_json(texto)
verifica("carregar_json() da o mesmo resultado",
         dados_json["perfis"] == dados["perfis"],
         "perfis iguais=%s" % (dados_json["perfis"] == dados["perfis"]))

# ---------------------------------------------------------------------------
print("\n[5] margem de packing configuravel")

# margem maior torna util menor: o perfil valido passa a invalido
util_m = up.capacidade_util({"gpu0": 4096, "gpu1": 2048})
print("  margens custom: %s" % {"gpu0": 4096, "gpu1": 2048})
print("  util custom   : %s" % util_m)
verifica("gpu0 util custom = 12288", util_m["gpu0"] == 12288,
         "util=%r" % util_m["gpu0"])
verifica("gpu1 util custom = 10240 (12288 - 2048)", util_m["gpu1"] == 10240,
         "util=%r" % util_m["gpu1"])
recusa("margem maior torna a quota existente invalida",
       lambda: up.carregar(DOCUMENTO, margem_mb={"gpu0": 4096}),
       "acima da capacidade util")

# margem 0 em tudo: o perfil valido passa
doc_zero = json.loads(json.dumps(DOCUMENTO))
dados_zero = up.carregar(doc_zero, margem_mb={"gpu0": 0, "gpu1": 0})
verifica("margem 0 aceita o mesmo documento",
         dados_zero["capacidade_util"] == up.NOMINAIS,
         "util=%s" % dados_zero["capacidade_util"])

# ---------------------------------------------------------------------------
print("\n[6] as cinco rejeicoes pedidas")

BASE = {"version": 1, "perfis": {"p": {
    "quotas_mb": {"gpu0": 4096, "gpu1": 2048, "ram": 4096},
    "prioridade": "normal", "scheduler": "best-effort"}}}


def com(**muda):
    doc = json.loads(json.dumps(BASE))
    doc.update(muda)
    return doc


# 6.1 quota negativa
doc = json.loads(json.dumps(BASE))
doc["perfis"]["p"]["quotas_mb"]["gpu1"] = -1024
recusa("quota negativa recusada", lambda: up.carregar(doc),
       "quota negativa")

# 6.2 tier desconhecido
doc = json.loads(json.dumps(BASE))
doc["perfis"]["p"]["quotas_mb"]["tpu"] = 1024
recusa("tier desconhecido recusada", lambda: up.carregar(doc),
       "tier desconhecido")

# 6.3 soma impossivel em fixed.
# A soma maxima que os tiers individuais permitem e identica ao teto
# do pool, por isso o caso "soma acima do teto" cai na validacao por
# tier: uma quota acima da util e recusa antes de a soma chegar la.
doc = json.loads(json.dumps(BASE))
doc["perfis"]["p"]["scheduler"] = "fixed"
doc["perfis"]["p"]["quotas_mb"] = {
    "gpu0": 15361, "gpu1": 11264, "ram": 32768}
recusa("soma impossivel em fixed recusada (via quota acima da util)",
       lambda: up.carregar(doc), "acima da capacidade util")

# com quotas no maximo de cada tier, fixed aceita: prova de que a soma
# nunca e a barreira
doc_ok = json.loads(json.dumps(BASE))
doc_ok["perfis"]["p"]["scheduler"] = "fixed"
doc_ok["perfis"]["p"]["quotas_mb"] = {
    "gpu0": 15360, "gpu1": 11264, "ram": 32768}
verifica("fixed com quotas no maximo por tier e aceite",
       up.carregar(doc_ok)["perfis"]["p"]["scheduler"] == "fixed",
       "scheduler=%r"
       % up.carregar(doc_ok)["perfis"]["p"]["scheduler"])

# 6.4 quota acima da capacidade util
doc = json.loads(json.dumps(BASE))
doc["perfis"]["p"]["quotas_mb"]["gpu0"] = 15361
recusa("quota 1 MB acima da util recusada", lambda: up.carregar(doc),
       "acima da capacidade util")

# 6.5 version != 1
recusa("version=2 recusada", lambda: up.carregar(
    {"version": 2, "perfis": BASE["perfis"]}), "version")

# extras: casos adicionais de robustez
recusa("nome de 65 caracteres recusado", lambda: up.carregar(
    {"version": 1, "perfis": {
        "a" * 65: {"quotas_mb": {"gpu0": 100},
                   "prioridade": "normal", "scheduler": "fixed"}}}),
    "demasiado longo")
recusa("scheduler desconhecido recusado", lambda: up.carregar(
    {"version": 1, "perfis": {"p": {"quotas_mb": {"gpu0": 100},
                                    "scheduler": "round-robin"}}}),
    "scheduler invalido")
recusa("campos desconhecidos no perfil recusados", lambda: up.carregar(
    {"version": 1, "perfis": {"p": {"quotas_mb": {"gpu0": 100},
                                    "cor": "azul"}}}), "desconhecidos")
recusa("campos desconhecidos no documento recusados", lambda: up.carregar(
    {"version": 1, "perfis": {"p": {"quotas_mb": {"gpu0": 100}}},
     "extra": 1}), "campos desconhecidos no documento")
recusa("perfis vazio recusado", lambda: up.carregar(
    {"version": 1, "perfis": {}}), "pelo menos 1 perfil")
recusa("perfil inexistente em perfil() recusado",
       lambda: up.perfil(DOCUMENTO, "nao-existe"), "perfil nao existe")

# ---------------------------------------------------------------------------
print("\n[7] resumo")
print("  verificacoes: %d  PASS: %d  FAIL: %d"
      % (_total, _total - len(_falhas), len(_falhas)))
if _falhas:
    print("  falhas: %s" % _falhas)

print("=" * 70)
print("PERFIS PASS" if not _falhas else "PERFIS FAIL")
sys.exit(0 if not _falhas else 1)