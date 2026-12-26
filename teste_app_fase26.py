"""UMC Fase 26 - app real CLIP ViT-L local via UmcAppModel.
Forward imagem+texto distribuido gpu0/gpu1/ram vs referencia CPU,
pressao repete. Modelo openai/clip-vit-large-patch14 cache local.
"""
import gc, os, sys, time
import torch
from transformers import CLIPModel
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
from umc_app import UmcAppModel

MODELO = "openai/clip-vit-large-patch14"
falhas = []
def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe), flush=True)
    if not cond:
        falhas.append(nome)
def mem(i):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(i) // (1024 * 1024)

torch.manual_seed(7)
model = CLIPModel.from_pretrained(MODELO, local_files_only=True, dtype=torch.float16)
model.eval()
pixel = torch.randn(1, 3, 224, 224, dtype=torch.float16)
ids = torch.randint(0, 1000, (1, 16))
mask = torch.ones(1, 16, dtype=torch.long)
with torch.no_grad():
    ref = model(pixel_values=pixel, input_ids=ids, attention_mask=mask).logits_per_image.float()
print("ref logits:", ref.tolist(), flush=True)

grupos = [("vision_embed", model.vision_model.embeddings),
          ("vision_pre", model.vision_model.pre_layrnorm)]
for i, layer in enumerate(model.vision_model.encoder.layers):
    grupos.append(("vision%d" % i, layer))
grupos.append(("vision_post", model.vision_model.post_layernorm))
grupos.append(("text_embed", model.text_model.embeddings))
for i, layer in enumerate(model.text_model.encoder.layers):
    grupos.append(("text%d" % i, layer))
grupos.append(("text_final", model.text_model.final_layer_norm))
grupos.append(("visual_proj", model.visual_projection))
grupos.append(("text_proj", model.text_projection))
print("grupos:", len(grupos), flush=True)

antes0, antes1 = mem(0), mem(1)
app = UmcAppModel(model, grupos, {"gpu0": 512, "gpu1": 512, "ram": 1024, "frozen": 0})

def fase(nome, caps):
    rel, tiers = app.aplicar(caps)
    contagem = {}
    for t in tiers.values():
        contagem[t] = contagem.get(t, 0) + 1
    inicio = time.perf_counter()
    with torch.no_grad():
        out = model(pixel_values=pixel, input_ids=ids,
                    attention_mask=mask).logits_per_image.float().cpu()
    dt = time.perf_counter() - inicio
    delta = (out - ref).abs().max().item()
    print(nome, "tiers=", contagem, "tempo=%.2fs" % dt,
          "logits=", out.tolist(), "delta=%.4f" % delta, flush=True)
    verifica(nome + " sem falhas", rel["falhou"] == [] and rel["nao_tentados"] == [])
    verifica(nome + " logits iguais CPU", delta < 0.5, delta)

fase("A", {"gpu0": 512, "gpu1": 512, "ram": 1024, "frozen": 0})
print("pico cuda:0=%dMB cuda:1=%dMB" % (mem(0), mem(1)), flush=True)
fase("B pressao", {"gpu0": 256, "gpu1": 256, "ram": 1024, "frozen": 0})
app.close()
del model, app, grupos
gc.collect()
torch.cuda.empty_cache()
verifica("cuda baseline", mem(0) == antes0 and mem(1) == antes1,
         "%d/%d -> %d/%d" % (antes0, antes1, mem(0), mem(1)))
print("APP PASS" if not falhas else "APP FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
