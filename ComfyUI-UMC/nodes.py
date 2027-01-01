import sys
sys.path.insert(0, r"C:\Users\luisf\driver-umc\src")
import torch
from umc_app import UmcAppModel

class UMCWanDistribute:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
            "gpu0_mb": ("INT", {"default": 12288, "min": 0, "max": 16384}),
            "gpu1_mb": ("INT", {"default": 8192, "min": 0, "max": 12288}),
            "ram_mb": ("INT", {"default": 16384, "min": 0, "max": 32768})}}
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "distribuir"
    CATEGORY = "UMC"

    def distribuir(self, model, gpu0_mb, gpu1_mb, ram_mb):
        patcher = model.clone()
        diffusion = patcher.model.diffusion_model
        grupos = []
        for i, bloco in enumerate(diffusion.blocks):
            grupos.append(("block%d" % i, bloco))
        for nome, modulo in diffusion.named_children():
            if nome != "blocks" and any(True for _ in modulo.parameters()):
                grupos.append((nome, modulo))
        caps = {"gpu0": gpu0_mb, "gpu1": gpu1_mb, "ram": ram_mb, "frozen": 0}
        app = UmcAppModel(diffusion, grupos, caps)
        rel, tiers = app.aplicar(caps)
        cont = {}
        for t in tiers.values():
            cont[t] = cont.get(t, 0) + 1
        print("[UMC] grupos", len(grupos), "tiers", cont, "falhas", rel.get("falhou"), flush=True)
        print("[UMC] cuda MB", torch.cuda.memory_allocated(0)//1048576,
              torch.cuda.memory_allocated(1)//1048576, flush=True)
        # ComfyUI nao pode mover o modelo inteiro para uma so GPU:
        # distribuicao UMC fica fixa durante sampling.
        patcher.load = lambda *a, **k: None
        patcher.partially_unload = lambda *a, **k: 0
        patcher.unpatch_model = lambda *a, **k: None
        patcher._umc_app = app
        return (patcher,)

NODE_CLASS_MAPPINGS = {"UMCWanDistribute": UMCWanDistribute}
NODE_DISPLAY_NAME_MAPPINGS = {"UMCWanDistribute": "UMC Wan Distribute"}
