"""Teste do placement Strata (src/umc_strata.py). So stdlib, sem GPU."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
)

import umc_blocks as ub
from umc_strata import plan_placement

# modelo sintetico de 40 GB = 40960 MB, heats diferentes
# p0 pinned em gpu0 com heat baixo: fica e consome gpu0 primeiro
ub.register("p0", 1024, "gpu0", pinned=True)
ub.register("b01", 8192, "ram")
ub.register("b02", 7168, "ram")
ub.register("b03", 8192, "ram")
ub.register("b04", 4096, "ram")
ub.register("b05", 8192, "ram")
ub.register("b06", 4096, "ram")
for bid, heat in [("p0", 1), ("b01", 90), ("b02", 80), ("b03", 70),
                  ("b04", 60), ("b05", 50), ("b06", 40)]:
    ub.touch(bid, peso=heat)

capacidades = {"gpu0": 16384, "gpu1": 12288, "ram": 32768,
               "frozen": 65536}
resultado = plan_placement(ub.snapshot(), capacidades)
plano = resultado["plano"]
totais = resultado["totais"]

print("plano Strata, modelo sintetico 40960 MB:")
print("  tier    usado/capacidade MB   n blocos")
for tier in ("gpu0", "gpu1", "ram", "frozen"):
    t = totais[tier]
    print("  %-7s %6d/%6d          %d"
          % (tier, t["usado_mb"], t["capacidade_mb"], t["n_blocos"]))
print("  plano:", plano)
print("  overflow:", resultado["overflow"])

# nenhum tier acima da capacidade
for tier, t in totais.items():
    assert t["usado_mb"] <= t["capacidade_mb"], (tier, t)
# mais quentes em gpu0 ate encher: 1024 pinned + 8192 + 7168 = 16384
assert plano["b01"] == "gpu0" and plano["b02"] == "gpu0"
assert totais["gpu0"]["usado_mb"] == 16384
# seguintes na gpu1 ate encher: 8192 + 4096 = 12288
assert plano["b03"] == "gpu1" and plano["b04"] == "gpu1"
assert totais["gpu1"]["usado_mb"] == 12288
# resto menos necessario em RAM, nada gelado
assert plano["b05"] == "ram" and plano["b06"] == "ram"
assert totais["ram"]["usado_mb"] == 12288
assert totais["frozen"]["usado_mb"] == 0
# pinned nao muda de tier
assert plano["p0"] == "gpu0"
# soma dos totais = 40960, overflow vazio
assert sum(t["usado_mb"] for t in totais.values()) == 40960
assert resultado["overflow"] == []
print("OK totais somam 40960, nenhum tier acima da capacidade")

# desempate: heat igual, maior size_mb primeiro, depois id
blocos = [
    {"id": "x", "size_mb": 100, "tier": "ram", "heat": 5.0,
     "pinned": False},
    {"id": "y", "size_mb": 200, "tier": "ram", "heat": 5.0,
     "pinned": False},
    {"id": "z", "size_mb": 100, "tier": "ram", "heat": 5.0,
     "pinned": False},
]
r2 = plan_placement(blocos, {"gpu0": 200, "gpu1": 100,
                             "ram": 100, "frozen": 100})
assert r2["plano"] == {"y": "gpu0", "x": "gpu1", "z": "ram"}, r2
print("OK desempate heat igual: maior primeiro, depois id")

# bloco que nao cabe em nenhum tier: frozen + overflow
r3 = plan_placement(
    [{"id": "big", "size_mb": 500, "tier": "ram", "heat": 1.0,
      "pinned": False}],
    {"gpu0": 100, "gpu1": 100, "ram": 100, "frozen": 100},
)
assert r3["plano"] == {"big": "frozen"}, r3
assert r3["overflow"] == ["big"], r3
print("OK overflow marcado: big -> frozen")

print("PASS teste_strata")
