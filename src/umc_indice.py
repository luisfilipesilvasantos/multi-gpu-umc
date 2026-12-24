"""UMC Fase 11 passo 4 - indice persistente de blocos em SQLite.

Persiste o registo de blocos num ficheiro SQLite local. Ao arrancar,
o cliente le o indice e sabe onde tudo esta sem mover nada.

Schema:
  blocos(id TEXT PRIMARY KEY, size_mb INTEGER, tier TEXT,
         checksum TEXT, heat REAL, acessos INTEGER,
         ultimo_acesso REAL, pinned INTEGER, fase TEXT,
         expert TEXT, caminho_frozen TEXT)

So stdlib (sqlite3). Sem GPU, sem threads.
"""

import os
import sqlite3

CAMINHO_INDICE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "umc_indice.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS blocos (
    id              TEXT PRIMARY KEY,
    size_mb         INTEGER NOT NULL,
    tier            TEXT NOT NULL,
    checksum        TEXT,
    heat            REAL NOT NULL DEFAULT 0.0,
    acessos         INTEGER NOT NULL DEFAULT 0,
    ultimo_acesso   REAL NOT NULL DEFAULT 0.0,
    pinned          INTEGER NOT NULL DEFAULT 0,
    fase            TEXT,
    expert          TEXT,
    caminho_frozen  TEXT
)
"""


def abrir(caminho=None):
    """Abre (ou cria) a base de dados e devolve a conexao."""
    caminho = caminho or CAMINHO_INDICE
    conn = sqlite3.connect(caminho)
    conn.execute(_SCHEMA)
    conn.commit()
    return conn


def gravar(conn, bloco):
    """Grava ou actualiza um bloco no indice."""
    conn.execute(
        """INSERT INTO blocos
           (id, size_mb, tier, checksum, heat, acessos,
            ultimo_acesso, pinned, fase, expert, caminho_frozen)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             size_mb=excluded.size_mb,
             tier=excluded.tier,
             checksum=excluded.checksum,
             heat=excluded.heat,
             acessos=excluded.acessos,
             ultimo_acesso=excluded.ultimo_acesso,
             pinned=excluded.pinned,
             fase=excluded.fase,
             expert=excluded.expert,
             caminho_frozen=excluded.caminho_frozen""",
        (bloco["id"],
         int(bloco["size_mb"]),
         bloco["tier"],
         bloco.get("checksum"),
         float(bloco.get("heat", 0.0)),
         int(bloco.get("acessos", 0)),
         float(bloco.get("ultimo_acesso", 0.0)),
         int(bool(bloco.get("pinned", False))),
         bloco.get("fase"),
         bloco.get("expert"),
         bloco.get("caminho_frozen")))
    conn.commit()


def gravar_todos(conn, blocos):
    """Grava uma lista de blocos numa transacao."""
    for bloco in blocos:
        gravar(conn, bloco)


def ler(conn):
    """Le todos os blocos do indice. Devolve lista de dicts."""
    cursor = conn.execute(
        "SELECT id, size_mb, tier, checksum, heat, acessos, "
        "ultimo_acesso, pinned, fase, expert, caminho_frozen "
        "FROM blocos ORDER BY heat DESC, id ASC")
    resultado = []
    for row in cursor:
        resultado.append({
            "id": row[0],
            "size_mb": row[1],
            "tier": row[2],
            "checksum": row[3],
            "heat": row[4],
            "acessos": row[5],
            "ultimo_acesso": row[6],
            "pinned": bool(row[7]),
            "fase": row[8],
            "expert": row[9],
            "caminho_frozen": row[10],
        })
    return resultado


def remover(conn, id):
    """Remove um bloco do indice. Nao falha se nao existir."""
    conn.execute("DELETE FROM blocos WHERE id = ?", (id,))
    conn.commit()


def limpar(conn):
    """Apaga todos os blocos do indice."""
    conn.execute("DELETE FROM blocos")
    conn.commit()


def verificar(conn):
    """Verifica integridade basica do indice.

    Devolve (ok, erro): ok=True se a tabela existe e e legivel;
    ok=False com descricao do erro se algo estiver corrompido.
    """
    try:
        cursor = conn.execute("SELECT COUNT(*) FROM blocos")
        cursor.fetchone()
        return True, None
    except Exception as exc:
        return False, str(exc)