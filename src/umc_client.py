"""API user-mode do driver UMC para Windows 11.

Camada 3 das quatro: as aplicacoes Windows CUDA/PyTorch/LLM usam
esta API dentro do proprio processo. E a que faz registo de blocos,
heat, plano Strata e execucao de migration com checksum.

Porque e user-mode e dentro do processo: um servico gestor
separado nao consegue mover tensores de outro processo, portanto o
executor vive aqui, no processo que e dono dos tensores. O servico
gestor continua a ser coordenador do pool, nao o dono dos dados.

Fachada sobre o registo GLOBAL de umc_blocks e sobre o set_tier que
o executor usa internamente. Esse estado nao e privado a instancia:
um cliente por processo, partilhado por toda a app. Um segundo
cliente no mesmo processo ve os mesmos blocos e os mesmos tensores
que o primeiro registou (self.tensores e o proprio dict de tensors
que o executor recebe e substitui).

So stdlib, torch e modulos umc_*. Sem HTTP, sem threads, sem
ficheiros, sem acesso a rede.
"""

import hashlib
import math

import torch

import umc_blocks
import umc_strata
import umc_executor


CAPACIDADES_OMISSAO = {
    "gpu0": 16384,
    "gpu1": 12288,
    "ram": 32768,
    "frozen": 65536,
}


def _size_mb(tensor):
    """MB do tensor: numel * element_size, minimo 1 MB."""
    bruto = tensor.numel() * tensor.element_size()
    mb = int(math.ceil(bruto / 1048576.0))
    return max(mb, 1)


def _sha(t):
    """Checksum SHA-256 dos bytes do tensor, independente do device."""
    raw = t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


class UmcClient:
    """Cliente UMC da API user-mode, dentro do processo da app.

    Um cliente por processo: o estado vive no registo global de
    umc_blocks, nao na instancia. self.tensores e o unico estado
    por instancia, e e esse mesmo dict que o executor recebe e
    substitui quando move um tensor.

    Args:
        capacidades: dict {tier: MB}. Se None usa
            CAPACIDADES_OMISSAO (gpu0 16384, gpu1 12288, ram 32768,
            frozen 65536).
    """

    def __init__(self, capacidades=None):
        self.capacidades = dict(capacidades or CAPACIDADES_OMISSAO)
        self.tensores = {}

    def register(self, id, tensor, tier="ram", pinned=False):
        """Regista o tensor no registo global e guarda-o em
        self.tensores. Recusa id duplicado. Devolve o registo."""
        umc_blocks.register(id, size_mb=_size_mb(tensor), tier=tier,
                             checksum=_sha(tensor), pinned=pinned)
        self.tensores[id] = tensor
        return umc_blocks.get(id)

    def touch(self, id, peso=1.0):
        """Marca um acesso no registo global."""
        return umc_blocks.touch(id, peso=peso)

    def decay(self, fator=0.5):
        """Esfriha o heat de todos os blocos do processo."""
        umc_blocks.decay(fator)

    def plan(self):
        """Plano Strata a partir do snapshot global e das
        capacidades deste cliente. Sem executar nada."""
        return umc_strata.plan_placement(umc_blocks.snapshot(),
                                          self.capacidades)

    def execute(self):
        """Executa o plano do client: corre plan(), depois
        execute_plan com o registro global indexado por id, o dict
        interno 'plano' e self.tensores. Devolve o relatorio do
        executor.

        execute_plan espera blocos como dict {id: bloco}; o
        snapshot() devolve lista ordenada por heat. A lista fica
        ordenada para o plan(), que e o que consome heat; para
        executar e preciso o mapa por id."""
        plano = self.plan()
        blocos = {b["id"]: b for b in umc_blocks.snapshot()}
        return umc_executor.execute_plan(blocos,
                                          plano["plano"],
                                          self.tensores)

    def snapshot(self):
        """Snapshot global dos blocos, por heat descendente."""
        return umc_blocks.snapshot()

    def close(self):
        """Liberta os tensores guardados. O registo global de
        umc_blocks nao e tocado: continua a viver no processo."""
        self.tensores = {}