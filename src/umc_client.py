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

So stdlib, torch e modulos umc_*, mais urllib para aplicar um
perfil declarativo ao servico gestor. Sem threads e sem acesso a
rede excepto esse POST /apply-profile para 127.0.0.1, e so quando
a app pede. Um ficheiro JSON atomico de journal e escrito antes de
execute() e limpo ou mantido apos ela (ver umc_journal).
"""

import hashlib
import json
import math
import urllib.error
import urllib.request

import torch

import umc_blocks
import umc_strata
import umc_executor
import umc_journal

# URL do servico gestor para aplicar perfis declarativos.
URL_SERVICO = "http://127.0.0.1:8745"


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
        self.perfil_ativo = None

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

    def execute(self, journal_path=None):
        """Executa o plano do client com journal atomico.

        Sequencia:
          1. plan() -> plano e blocos
          2. journal registado ANTES de qualquer movimento
             (estado=pendente)
          3. execute_plan()
          4. sucesso -> journal limpo (apagado)
             falha   -> journal mantido com movidos/falhados/
                        nao_tentados

        journal_path: caminho do ficheiro de journal. None usa
            UMC_JOURNAL_PATH ou o default (driver-umc/journal_umc.json).

        execute_plan espera blocos como dict {id: bloco}; o
        snapshot() devolve lista ordenada por heat. A lista fica
        ordenada para o plan(), que e o que consome heat; para
        executar e preciso o mapa por id."""
        plano = self.plan()
        blocos = {b["id"]: b for b in umc_blocks.snapshot()}
        mapa = plano["plano"]

        tiers_anteriores = {id: blocos[id]["tier"] for id in mapa
                            if id in blocos}
        checksums = {id: blocos[id]["checksum"] for id in mapa
                     if id in blocos and blocos[id].get("checksum")}

        umc_journal.registrar_antes(mapa, tiers_anteriores, checksums,
                                    caminho=journal_path)
        try:
            rel = umc_executor.execute_plan(blocos, mapa, self.tensores)
        except ValueError as exc:
            # Pre-validacao falhou (ex: frozen sem transporte):
            # mantem o journal com estado=pendente (nao houve
            # movimento nenhum para registar como falha parcial).
            raise
        except Exception as exc:
            # Falha inesperada em execute_plan: mantem o journal.
            raise

        if rel["falhou"]:
            umc_journal.registar_falha(
                rel["movidos"], rel["falhou"], rel["nao_tentados"],
                caminho=journal_path)
        else:
            umc_journal.limpar(caminho=journal_path)

        return rel

    def snapshot(self):
        """Snapshot global dos blocos, por heat descendente."""
        return umc_blocks.snapshot()

    def aplicar_perfil(self, nome, perfil, url=URL_SERVICO):
        """Pede um perfil declarativo ao servico gestor e usa as
        quotas devolvidas como capacidades deste client.

        So faz isto: valida no servico (que valida contra a
        capacidade util, nominal menos margem de packing), guarda o
        perfil em self.perfil_ativo e substitui self.capacidades.
        NAO movimenta nenhum tensor e NAO corre migracoes: plan() e
        execute() continuam separados e explicitos.

        Servico fora de aire, 400 ou resposta mal formada: levanta
        ValueError e deixa self.capacidades e self.perfil_ativo
        exatamente como estavam.

        Args:
            nome: nome do perfil, 1 a 64 caracteres.
            perfil: dict {quotas_mb, prioridade, scheduler}.
            url: base do servico gestor, por o momento a mesma
                instancia de antes.
        Returns:
            dict {nome, orcamento_mb, capacidades}.
        """
        if not isinstance(nome, str) or not nome:
            raise ValueError("nome tem de ser texto nao vazio, recebido %r"
                             % (nome,))
        if not isinstance(perfil, dict):
            raise ValueError("perfil tem de ser dict, recebido %s"
                             % type(perfil).__name__)

        corpo = json.dumps({"nome": nome, "perfil": perfil}).encode("utf-8")
        pedido = urllib.request.Request(url.rstrip("/") + "/apply-profile",
                                       data=corpo, method="POST")
        pedido.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(pedido, timeout=10) as resp:
                dados = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ValueError("servico recusou o perfil %r: HTTP %d %s"
                             % (nome, exc.code, exc.read().decode(
                                 "utf-8", "replace")[:200]))
        except Exception as exc:
            raise ValueError("servico gestor indisponivel em %s: %s: %s"
                             % (url, type(exc).__name__, exc))

        if not dados.get("ok"):
            raise ValueError("servico gestor nao aceitou o perfil %r: %r"
                             % (nome, dados.get("erro")))

        novas = dados.get("capacidades")
        if not isinstance(novas, dict) or not novas:
            raise ValueError("servico gestor devolveu capacidades vazias "
                             "para o perfil %r" % (nome,))

        # Capacidades novas apenas depois de a resposta estar completa.
        self.capacidades = {tier: int(novas[tier]) for tier in novas}
        self.perfil_ativo = {"nome": nome,
                             "orcamento_mb": dados.get("orcamento_total_mb"),
                             "capacidades": dict(self.capacidades)}
        return dict(self.perfil_ativo)

    def close(self):
        """Liberta os tensores guardados. O registo global de
        umc_blocks nao e tocado: continua a viver no processo."""
        self.tensores = {}

    def reportar_journal(self, caminho=None):
        """Verifica se existe um journal do arranque anterior e
        devolve o que encontrou, sem mover nada.

        Devolve None se nao ha ficheiro. Se ha um journal pendente
        (execucao anterior interrompida), devolve
        {"estado": "pendente", "timestamp_utc": ..., "plano": ...,
         "n_blocos": N} e o chamador decide o que fazer.
        Se o ficheiro esta corrompido, devolve
        {"estado": "corrompido", "erro": ...} sem crash."""
        return umc_journal.reportar_pendente(caminho)