"""UMC Fase 30 - LLM real Qwen2.5-0.5B via UmcAppModel.
Greedy generate distribuido gpu0/gpu1/ram vs referencia CPU.
"""
import gc, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
from umc_app import UmcAppModel
MODELO = "Qwen/Qwen2.5-0.5B"
falhas = []
def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe), flush=True)
    if not cond: falhas.append(nome)
def mem(i):
    torch.cuda.empty_cache(); return torch.cuda.memory_allocated(i)//(1024*1024)
tok = AutoTokenizer.from_pretrained(MODELO)
model = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.float16)
model.eval()
prompt = "The capital of Portugal is"
ids = tok(prompt, return_tensors="pt").input_ids
def gerar():
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=20, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return out[0].tolist()
ref = gerar()
print("ref:", tok.decode(ref), flush=True)
core = model.model
grupos = [("embed", core.embed_tokens)]
for i, layer in enumerate(core.layers): grupos.append(("layer%d"%i, layer))
grupos.append(("norm", core.norm))
grupos.append(("rotary", core.rotary_emb))
print("grupos:", len(grupos), flush=True)
# lm_head tied ao embed: hidden segue device do peso partilhado
model.lm_head.register_forward_pre_hook(
    lambda m, a: (a[0].to(m.weight.device),) + a[1:])
antes0, antes1 = mem(0), mem(1)
app = UmcAppModel(model, grupos, {"gpu0":512,"gpu1":512,"ram":2048,"frozen":0})
def fase(nome, caps):
    rel, tiers = app.aplicar(caps)
    cont = {}
    for t in tiers.values(): cont[t]=cont.get(t,0)+1
    t0=time.perf_counter(); out=gerar(); dt=time.perf_counter()-t0
    print(nome,"tiers=",cont,"tempo=%.2fs"%dt,"texto:",tok.decode(out),flush=True)
    verifica(nome+" sem falhas", rel["falhou"]==[] and rel["nao_tentados"]==[])
    verifica(nome+" tokens iguais CPU", out==ref, out)
fase("A", {"gpu0":512,"gpu1":512,"ram":2048,"frozen":0})
print("pico cuda:0=%dMB cuda:1=%dMB"%(mem(0),mem(1)),flush=True)
fase("B pressao", {"gpu0":256,"gpu1":256,"ram":2048,"frozen":0})
app.close(); del model, app, grupos, core, tok, ids, ref; gc.collect(); gc.collect(); torch.cuda.empty_cache()
verifica("cuda baseline", mem(0)<=antes0+32 and mem(1)<=antes1+32,
         "%d/%d -> %d/%d"%(antes0,antes1,mem(0),mem(1)))
print("LLM PASS" if not falhas else "LLM FAIL %s"%falhas)
sys.exit(0 if not falhas else 1)
