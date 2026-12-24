"""Teste do registo de blocos UMC (src/umc_blocks.py). So stdlib."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
)

import umc_blocks as ub

CAMPOS = {
    "id", "size_mb", "tier", "heat", "acessos",
    "ultimo_acesso", "checksum", "pinned", "fase", "expert",
}

# 4 blocos sinteticos
ub.register("a", 512, "gpu0", checksum="aaa", pinned=True)
ub.register("b", 256, "gpu1")
ub.register("c", 1024, "ram")
ub.register("d", 128, "frozen")

# touch em dois deles, varias vezes
for _ in range(3):
    ub.touch("a")          # heat 3, acessos 3
for _ in range(5):
    ub.touch("b")          # heat 5, acessos 5

ub.decay(0.5)              # a: 1.5, b: 2.5, c: 0, d: 0

snap = ub.snapshot()
print("snapshot apos decay:")
for b in snap:
    print(
        "  %s tier=%s size_mb=%d heat=%.2f acessos=%d pinned=%s"
        % (b["id"], b["tier"], b["size_mb"], b["heat"],
           b["acessos"], b["pinned"])
    )

# ordem por heat certa, desempate por id (c antes de d, ambos heat 0)
ordem = [b["id"] for b in snap]
assert ordem == ["b", "a", "c", "d"], ordem
assert ub.get("b")["heat"] == 2.5
assert ub.get("a")["heat"] == 1.5
assert ub.get("a")["acessos"] == 3
assert ub.get("b")["acessos"] == 5
assert ub.get("a")["ultimo_acesso"] > 0
print("OK ordem por heat:", ordem)

# snapshot com os campos todos
for b in snap:
    assert set(b.keys()) == CAMPOS, b
print("OK campos do snapshot:", sorted(CAMPOS))

# duplicado recusado
try:
    ub.register("a", 64, "ram")
    raise AssertionError("duplicado devia ter sido recusado")
except ValueError as e:
    print("OK duplicado recusado:", e)

# size_mb <= 0 recusado
try:
    ub.register("e", 0, "ram")
    raise AssertionError("size_mb=0 devia ter sido recusado")
except ValueError as e:
    print("OK size_mb<=0 recusado:", e)

# pinned nao removivel
try:
    ub.remove("a")
    raise AssertionError("pinned devia nao ser removivel")
except ValueError as e:
    print("OK pinned nao removivel:", e)

# nao pinned remove bem
ub.remove("d")
assert [b["id"] for b in ub.snapshot()] == ["b", "a", "c"]
print("OK remove nao-pinned: restam b, a, c")

print("PASS teste_blocos")
