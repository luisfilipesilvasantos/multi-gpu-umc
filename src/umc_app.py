"""UMC app integration: modelo PyTorch por grupos de modulos.
Regista parametros de cada grupo como bloco, manager decide tier,
parametros movem para device do tier antes forward.
"""
import torch
import umc_blocks
import umc_client

class UmcAppModel:
    def __init__(self, model, grupos, capacidades):
        """grupos: lista (id, modulo). Modulos nao sobrepostos."""
        self.model = model
        self.grupos = list(grupos)
        self.client = umc_client.UmcClient(capacidades)
        self.params = {}
        for gid, modulo in self.grupos:
            ps = list(modulo.parameters(recurse=True))
            self.params[gid] = ps
            total_mb = max(1, sum(p.numel() * p.element_size() for p in ps) // (1024 * 1024))
            # tensor marcador tamanho grupo; parametros reais movem em aplicar()
            marcador = torch.empty(1024*1024, dtype=torch.uint8)  # tamanho real vai em size_mb
            try:
                umc_blocks.remove(gid)
            except KeyError:
                pass
            self.client.register(gid, marcador, tier="ram", heat=50.0, size_mb=total_mb)
            modulo.register_forward_pre_hook(self._hook, with_kwargs=True)

    @staticmethod
    def _hook(modulo, args, kwargs):
        ps = list(modulo.parameters(recurse=True))
        if not ps:
            return args, kwargs
        dev = ps[0].device
        def move(v):
            if torch.is_tensor(v): return v.to(dev)
            if isinstance(v, tuple): return tuple(move(x) for x in v)
            if isinstance(v, list): return [move(x) for x in v]
            if isinstance(v, dict): return {k: move(x) for k, x in v.items()}
            return v
        return tuple(move(a) for a in args), {k: move(v) for k, v in kwargs.items()}

    def aplicar(self, capacidades=None):
        if capacidades:
            self.client.capacidades = dict(capacidades)
        rel = self.client.execute()
        tiers = {b["id"]: b["tier"] for b in self.client.snapshot()}
        devices = {"gpu0": "cuda:0", "gpu1": "cuda:1", "ram": "cpu", "frozen": "cpu"}
        for gid, ps in self.params.items():
            dev = devices[tiers[gid]]
            for p in ps:
                if str(p.device) != dev:
                    p.data = p.data.to(dev)
            for _, modulo in [g for g in self.grupos if g[0] == gid]:
                for sub in modulo.modules():
                    for nome, buf in list(sub._buffers.items()):
                        if buf is not None and str(buf.device) != dev:
                            sub._buffers[nome] = buf.to(dev)
        return rel, {gid: tiers[gid] for gid, _ in self.grupos}

    def close(self):
        for gid, _ in self.grupos:
            try: umc_blocks.remove(gid)
            except KeyError: pass
        self.params = {}
        self.client.close()
