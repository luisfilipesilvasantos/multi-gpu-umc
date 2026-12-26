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
import umc_transport
import umc_indice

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

    def __init__(self, capacidades=None, indice_path=None):
        self.capacidades = dict(capacidades or CAPACIDADES_OMISSAO)
        self.tensores = {}
        self.perfil_ativo = None
        self._indice_conn = None
        self._indice_path = indice_path

    def register(self, id, tensor, tier=None, pinned=False, heat=0.0, size_mb=None):
        """Regista o tensor no registo global e guarda-o em
        self.tensores. Recusa id duplicado. Devolve o registo.

        tier: se None (default), o tier inicial e sugerido pelo
            plano Strata via umc_strata.tier_inicial() em vez de
            nascer sempre em RAM. Se fornecido, usa esse tier.
        heat: heat inicial do bloco (default 0.0). Bloco com heat
            alto e candidato a gpu0/gpu1; heat baixo vai para RAM.
        size_mb: tamanho do bloco em MB. Se None (default), usa
            _size_mb(tensor). Útil quando o bloco é um marcador e
            o tamanho real dos parámetros é conhecido separadamente.
        """
        size = size_mb if size_mb is not None else _size_mb(tensor)
        if tier is None:
            # Calcular uso actual por tier a partir do snapshot.
            uso = {t: 0 for t in umc_blocks.TIERS}
            for b in umc_blocks.snapshot():
                uso[b["tier"]] += b["size_mb"]
            tier, overflow = umc_strata.tier_inicial(
                size, heat, self.capacidades, uso=uso,
                frozen_disponivel=umc_transport.frozen_configurado()
                is not None)
        else:
            overflow = False

        umc_blocks.register(id, size_mb=size, tier=tier,
                             checksum=_sha(tensor), pinned=pinned)
        if heat != 0.0:
            umc_blocks._blocks[id]["heat"] = float(heat)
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

    def preparar(self, fase=None, expert=None, ids=None):
        """Promove os blocos declarados para o tier mais quente com
        espaco, despromove os restantes por heat, e executa com
        journal e checksum.

        A aplicacao declara o que o prompt vai usar; o driver nao le
        semantica do prompt.

        Args:
            fase: tag de fase a promover (ou None para usar ids).
            expert: tag de expert a promover (ou None para usar ids).
            ids: lista explicita de ids a promover (tem prioridade
                sobre fase/expert).

        Exactly one of ids, fase, or expert must be provided.

        Returns:
            dict com 'movidos', 'falhou', 'nao_tentados' do executor,
            mais 'promovidos' (lista de ids alvo) e 'despromovidos'
            (lista de ids que sairam do tier de destino).
        """
        if ids is not None:
            if fase is not None or expert is not None:
                raise ValueError("preparar: forneca apenas um de ids, fase ou expert")
            alvos = list(ids)
        elif fase is not None:
            alvos = umc_blocks.blocos_da_fase(fase)
        elif expert is not None:
            alvos = umc_blocks.blocos_do_expert(expert)
        else:
            raise ValueError("preparar: forneca ids, fase ou expert")

        if not alvos:
            raise ValueError("preparar: nenhum bloco encontrado para %s"
                             % (ids or fase or expert,))

        # Determinar o tier mais quente com espaco para os alvos.
        snapshot = umc_blocks.snapshot()
        blocos_map = {b["id"]: b for b in snapshot}

        # Calcular espaco actual por tier.
        uso = {tier: 0 for tier in umc_blocks.TIERS}
        for b in snapshot:
            uso[b["tier"]] += b["size_mb"]

        # Ordem de preferencia: gpu0 > gpu1 > ram.
        # Para cada tier, o espaco livre e a capacidade menos o que
        # ja esta nesse tier E menos o que precisa ser movido PARA esse
        # tier (alvos que ainda nao estao la). Os blocos que estao em
        # outro tier podem ser despromovidos para abrir espaco, mas
        # isso depende do destino final — por isso consideramos apenas
        # os alvos que precisam entrar.
        ordem = ["gpu0", "gpu1", "ram"]
        destino = None
        for tier in ordem:
            # Espaco que os alvos precisam neste tier.
            preciso = sum(blocos_map[id]["size_mb"] for id in alvos
                          if id in blocos_map and blocos_map[id]["tier"] != tier)
            # Espaco ja livre neste tier (capacidade - uso actual).
            livre = self.capacidades.get(tier, 0) - uso[tier]
            # Se o espaco livre basta, ou se podemos despromover
            # blocos de outros tiers para abrir espaco (o que sempre
            # e possivel para ram), usar este tier.
            if preciso <= livre:
                destino = tier
                break
            # Para gpu0/gpu1: se os alvos cabem apos despromover
            # blocos nao-alvo que estao nesse tier, usar este tier.
            # (Isso cobre o caso de B displantar A de gpu0.)
            if tier in ("gpu0", "gpu1"):
                # Blocos nao-alvo neste tier que podem ser despromovidos.
                despromoviveis = sum(
                    b["size_mb"] for b in snapshot
                    if b["tier"] == tier and b["id"] not in alvos)
                if preciso <= livre + despromoviveis:
                    destino = tier
                    break

        if destino is None:
            destino = "ram"  # fallback: sempre ha espaco em RAM

        # Construir o plano: alvos -> destino, restantes despromovidos
        # por heat (frozen se disponivel, senao ram).
        plano = {}
        promovidos = []
        despromovidos = []

        for id in alvos:
            if id not in blocos_map:
                continue
            if blocos_map[id]["tier"] == destino:
                continue  # ja esta no destino
            plano[id] = destino
            promovidos.append(id)

        # Despromover os restantes por heat: os mais frios primeiro.
        # Blocos que estao no tier de destino mas nao sao alvos
        # precisam ser despromovidos para abrir espaco.
        for b in sorted(snapshot, key=lambda x: x["heat"]):
            if b["id"] in alvos:
                continue
            if b["tier"] == destino and destino != "ram":
                # Bloco no tier de destino: despromove-o para abrir espaco.
                novo = "ram"
                if umc_transport.frozen_configurado() is not None:
                    novo = "frozen"
                plano[b["id"]] = novo
                despromovidos.append(b["id"])
            elif b["tier"] != destino:
                # Bloco em outro tier: despromover para frozen/ram.
                if umc_transport.frozen_configurado() is not None:
                    plano[b["id"]] = "frozen"
                else:
                    plano[b["id"]] = "ram"
                despromovidos.append(b["id"])

        # Executar com journal e checksum.
        rel = self.execute_plano(plano, journal_path=None)

        rel["promovidos"] = promovidos
        rel["despromovidos"] = despromovidos
        return rel

    def execute_plano(self, plano, journal_path=None):
        """Executa um plano explicito com journal atomico.

        Similar a execute() mas aceita um plano direto em vez de
        chamar plan(). Usa o mesmo mecanismo de journal e checksum.
        """
        blocos = {b["id"]: b for b in umc_blocks.snapshot()}

        tiers_anteriores = {id: blocos[id]["tier"] for id in plano
                            if id in blocos}
        checksums = {id: blocos[id]["checksum"] for id in plano
                     if id in blocos and blocos[id].get("checksum")}

        umc_journal.registrar_antes(plano, tiers_anteriores, checksums,
                                    caminho=journal_path)
        rel = umc_executor.execute_plan(blocos, plano, self.tensores)

        if rel["falhou"]:
            umc_journal.registar_falha(
                rel["movidos"], rel["falhou"], rel["nao_tentados"],
                caminho=journal_path)
        else:
            umc_journal.limpar(caminho=journal_path)

        return rel

    def _abrir_indice(self):
        if self._indice_conn is None:
            self._indice_conn = umc_indice.abrir(self._indice_path)
        return self._indice_conn

    def gravar_indice(self):
        """Grava todos os blocos do registo global no indice SQLite."""
        conn = self._abrir_indice()
        umc_indice.gravar_todos(conn, umc_blocks.snapshot())

    def carregar_indice(self):
        """Le o indice e repoe o registo global de umc_blocks.

        Devolve (ok, erro): ok=True se carregou; ok=False com
        descricao se o indice esta corrompido ou ilegivel.
        Se a conexao nao pode ser aberta, levanta a excecao
        normalmente (o chamador decide se captura).
        """
        conn = self._abrir_indice()
        try:
            ok, erro = umc_indice.verificar(conn)
            if not ok:
                return False, erro
            blocos = umc_indice.ler(conn)
            for b in blocos:
                umc_blocks._blocks[b["id"]] = b
            return True, None
        except Exception:
            # Fechar a conexao antes de propagar para evitar
            # que fique aberta quando o chamador limpa.
            self._indice_conn.close()
            self._indice_conn = None
            raise

    def close(self):
        """Liberta os tensores guardados e fecha o indice."""
        self.tensores = {}
        if self._indice_conn is not None:
            try:
                self._indice_conn.close()
            except Exception:
                pass
            self._indice_conn = None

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