"""UMC Fase 31 v3 - Wan 14B 32,8GB stream direto para tiers.
RAM livre nao chega para modelo inteiro CPU: manager decide primeiro,
pesos carregam logo para gpu0/gpu1/ram. Pressao move depois.
"""
import gc, hashlib, json, os, re, struct, sys, time
import numpy as np
import torch
from safetensors import safe_open
RAIZ=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(RAIZ,"src"))
import umc_blocks
from umc_client import UmcClient
P=r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\wan2.1_i2v_480p_14B_fp16.safetensors"
falhas=[]
def verifica(n,c,d=""):
    print((" [PASS] " if c else " [FAIL] ")+n+" "+str(d),flush=True)
    if not c: falhas.append(n)
def mem(i):
    torch.cuda.empty_cache(); return torch.cuda.memory_allocated(i)//(1024*1024)
def gid_de(k):
    m=re.match(r"blocks\.(\d+)\.",k); return "block"+m.group(1) if m else "resto"
tamanhos={}; chaves={}; meta={}
with open(P,"rb") as fh:
    hlen=struct.unpack("<Q",fh.read(8))[0]; header=json.loads(fh.read(hlen))
base=8+hlen
for k,v in header.items():
    if k=="__metadata__": continue
    n=1
    for d in v["shape"]: n*=d
    gid=gid_de(k); tamanhos[gid]=tamanhos.get(gid,0)+n*({"F16":2,"F32":4,"BF16":2}[v["dtype"]])
    chaves.setdefault(gid,[]).append(k); meta[k]=v
grupos=sorted(tamanhos,key=lambda x:(x=="resto",int(x[5:]) if x!="resto" else 999))
print("grupos",len(grupos),"total_mb",sum(tamanhos.values())//(1024*1024),flush=True)
antes0,antes1=mem(0),mem(1)
client=UmcClient({"gpu0":12288,"gpu1":8192,"ram":16384,"frozen":0})
for gid in grupos:
    try: umc_blocks.remove(gid)
    except KeyError: pass
    client.register(gid,torch.empty(1024*1024,dtype=torch.uint8),tier="ram",heat=50.0,
                    size_mb=max(1,tamanhos[gid]//(1024*1024)))
rel=client.execute(); tiers={b["id"]:b["tier"] for b in client.snapshot()}
devs={"gpu0":"cuda:0","gpu1":"cuda:1","ram":"cpu","frozen":"cpu"}
cont={}
for t in tiers.values(): cont[t]=cont.get(t,0)+1
print("A tiers=",cont,flush=True)
verifica("A sem falhas",rel["falhou"]==[] and rel["nao_tentados"]==[])
t0=time.perf_counter(); pesos={}
with open(P,"rb") as fh:
    for gid in grupos:
        dev=devs[tiers[gid]]; pesos[gid]=[]
        for k in chaves[gid]:
            v=meta[k]; a,b=v["data_offsets"]; fh.seek(base+a)
            t=torch.frombuffer(bytearray(fh.read(b-a)),dtype={"F16":torch.float16,"F32":torch.float32,"BF16":torch.bfloat16}[v["dtype"]]).reshape(v["shape"]).clone()
            pesos[gid].append(t.to(dev)); del t
print("carregado %.1fs cuda=%d/%dMB"%(time.perf_counter()-t0,mem(0),mem(1)),flush=True)
def hashes():
    return {gid:hashlib.sha256(pesos[gid][0].detach().cpu().numpy().tobytes()[:1048576]).hexdigest()[:16] for gid in grupos}
ref=hashes(); verifica("A checksum fatias",hashes()==ref)
# pressao
client.capacidades={"gpu0":6144,"gpu1":4096,"ram":32768,"frozen":0}
rel=client.execute(); tiers={b["id"]:b["tier"] for b in client.snapshot()}; cont={}
for t in tiers.values(): cont[t]=cont.get(t,0)+1
print("B pressao tiers=",cont,flush=True)
for gid in grupos:
    dev=devs[tiers[gid]]
    pesos[gid]=[t.to(dev) if str(t.device)!=dev else t for t in pesos[gid]]
    gc.collect(); torch.cuda.empty_cache()
print("B cuda=%d/%dMB"%(mem(0),mem(1)),flush=True)
verifica("B sem falhas",rel["falhou"]==[] and rel["nao_tentados"]==[])
verifica("B checksum fatias",hashes()==ref)
client.close()
for gid in grupos:
    try: umc_blocks.remove(gid)
    except KeyError: pass
del pesos,client; gc.collect(); gc.collect(); torch.cuda.empty_cache()
verifica("cuda baseline",mem(0)<=antes0+32 and mem(1)<=antes1+32,"%d/%d -> %d/%d"%(antes0,antes1,mem(0),mem(1)))
print("WAN PASS" if not falhas else "WAN FAIL %s"%falhas); sys.exit(0 if not falhas else 1)
