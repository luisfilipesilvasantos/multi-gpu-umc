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
            marcador = torch.empty(total_mb * 1024 * 1024, dtype=torch.uint8)
            try:
                umc_blocks.remove(gid)
            except KeyError:
                pass
            self.client.register(gid, marcador, tier="ram", heat=50.0)
            modulo.register_forward_pre_hook(self._hook, with_kwargs=True)

    @staticmethod
    def _hook(modulo, args, kwargs):
        ps = list(modulo.parameters(recurse=True))
        if not ps:
            return args, kwargs
        dev = ps[0].device
        return (tuple(a.to(dev) if torch.is_tensor(a) else a for a in args),
                {k: v.to(dev) if torch.is_tensor(v) else v
                 for k, v in kwargs.items()})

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
        self.client.close()
