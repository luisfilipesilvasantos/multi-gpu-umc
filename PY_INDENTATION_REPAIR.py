# PY_INDENTATION_REPAIR.py

import os
import sys
import ast
import io
import re
import argparse
import shutil
import tokenize
import traceback
from pathlib import Path
from datetime import datetime

VERSION = "1.0"

# ============================================================
# CONFIGURAÇÃO
# ============================================================

DEFAULT_ROOT = "."
BACKUP_FOLDER = "__indentation_backups__"
TAB_SIZE = 8

stats = {
    "scanned": 0,
    "valid": 0,
    "fixed": 0,
    "errors": 0,
    "backups": 0,
    "unchanged": 0
}

# ============================================================
# LEITURA SEGURA DOS FICHEIROS
# ============================================================

def read_python_file(path):

    raw = path.read_bytes()

    encoding, _ = tokenize.detect_encoding(
        io.BytesIO(raw).readline
    )

    source = raw.decode(encoding)

    return source, encoding


# ============================================================
# VALIDAÇÃO SINTÁTICA
# ============================================================

def validate_python(source, filename):

    try:

        compile(
            source,
            str(filename),
            "exec",
            dont_inherit=True
        )

        ast.parse(source, filename=str(filename))

        return True, None

    except (SyntaxError, IndentationError, TabError) as error:

        return False, error

    except Exception as error:

        return False, error


# ============================================================
# DIAGNÓSTICO DE INDENTAÇÃO
# ============================================================

def diagnose_error(path, error, source):

    print("\n[ERRO]", path)

    print("Tipo:", type(error).__name__)

    print("Mensagem:", error)

    line_number = getattr(error, "lineno", None)

    if line_number:

        lines = source.splitlines()

        start = max(0, line_number - 5)

        end = min(len(lines), line_number + 4)

        print("\nContexto:")

        for index in range(start, end):

            marker = " >>> " if index + 1 == line_number else "     "

            print(
                marker
                + f"{index + 1:5}: "
                + lines[index]
            )


# ============================================================
# NORMALIZAÇÃO SEGURA DE TABS
# ============================================================

def normalize_indentation(source):

    output = []

    changed = False

    for line in source.splitlines(keepends=True):

        match = re.match(r"^[ \t]+", line)

        if not match:

            output.append(line)

            continue

        indentation = match.group(0)

        if "\t" in indentation:

            normalized = indentation.expandtabs(TAB_SIZE)

            line = normalized + line[len(indentation):]

            changed = True

        output.append(line)

    return "".join(output), changed


# ============================================================
# BACKUP
# ============================================================

def create_backup(path, root):

    backup_root = root / BACKUP_FOLDER

    relative = path.relative_to(root)

    backup_path = backup_root / relative

    backup_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if backup_path.exists():

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup_path = backup_path.with_name(
            backup_path.stem
            + "_"
            + timestamp
            + backup_path.suffix
        )

    shutil.copy2(path, backup_path)

    stats["backups"] += 1

    return backup_path


# ============================================================
# PROCESSAMENTO INDIVIDUAL
# ============================================================

def process_file(path, root, fix_tabs=False):

    stats["scanned"] += 1

    print("\n" + "=" * 75)

    print("[ANALISAR]", path)

    try:

        source, encoding = read_python_file(path)

    except Exception as error:

        stats["errors"] += 1

        print("[ERRO DE LEITURA]", error)

        return

    valid, error = validate_python(source, path)

    if valid:

        stats["valid"] += 1

        print("[OK] Sintaxe Python válida.")

        if not fix_tabs:

            stats["unchanged"] += 1

            return

    else:

        diagnose_error(path, error, source)

    if not fix_tabs:

        stats["errors"] += 1

        print("[NÃO ALTERADO] Utilize --fix-tabs para tentar reparar TABs.")

        return

    # --------------------------------------------------------
    # NORMALIZAR TABs SEM ALTERAR A INDENTAÇÃO VISUAL
    # --------------------------------------------------------

    repaired, changed = normalize_indentation(source)

    if not changed:

        if not valid:

            stats["errors"] += 1

            print(
                "[NÃO REPARADO] O erro não foi causado "
                "por TABs na indentação."
            )

        else:

            stats["unchanged"] += 1

            print("[OK] Nenhuma alteração necessária.")

        return

    # --------------------------------------------------------
    # VALIDAR ANTES DE GRAVAR
    # --------------------------------------------------------

    repaired_valid, repaired_error = validate_python(
        repaired,
        path
    )

    if not repaired_valid:

        stats["errors"] += 1

        print(
            "[REPARAÇÃO INSUFICIENTE] "
            "O ficheiro continua com erros."
        )

        diagnose_error(
            path,
            repaired_error,
            repaired
        )

        print("[SEGURANÇA] Original preservado.")

        return

    # --------------------------------------------------------
    # CRIAR BACKUP
    # --------------------------------------------------------

    try:

        backup = create_backup(path, root)

        print("[BACKUP]", backup)

    except Exception as error:

        stats["errors"] += 1

        print("[ERRO] Não foi possível criar backup:", error)

        print("[SEGURANÇA] Ficheiro original preservado.")

        return

    # --------------------------------------------------------
    # GRAVAR FICHEIRO REPARADO
    # --------------------------------------------------------

    try:

        path.write_bytes(
            repaired.encode(encoding)
        )

        stats["fixed"] += 1

        print("[CORRIGIDO]", path)

        print("[VALIDAÇÃO] Compilação sintática concluída.")

    except Exception as error:

        stats["errors"] += 1

        print("[ERRO DE GRAVAÇÃO]", error)

        try:

            shutil.copy2(backup, path)

            print("[RESTAURO] Original restaurado.")

        except Exception:

            print("[CRÍTICO] Restauro automático falhou.")

            traceback.print_exc()


# ============================================================
# PROCESSAMENTO RECURSIVO
# ============================================================

def scan_directory(root, fix_tabs=False):

    root = Path(root).resolve()

    if not root.exists():

        print("[ERRO] Diretório inexistente:", root)

        return

    if not root.is_dir():

        print("[ERRO] O caminho não é um diretório.")

        return

    print("\nPY INDENTATION REPAIR", VERSION)

    print("Diretório:", root)

    print("Modo reparação:", fix_tabs)

    print("Backup:", BACKUP_FOLDER)

    print("=" * 75)

    for current_root, directories, files in os.walk(root):

        directories[:] = [
            directory
            for directory in directories
            if directory not in {
                BACKUP_FOLDER,
                ".git",
                "__pycache__",
                ".venv",
                "venv",
                "env",
                "node_modules"
            }
        ]

        for filename in files:

            if not filename.endswith(".py"):

                continue

            path = Path(current_root) / filename

            process_file(
                path,
                root,
                fix_tabs
            )

    # ========================================================
    # RELATÓRIO FINAL
    # ========================================================

    print("\n")
    print("=" * 75)

    print("RELATÓRIO FINAL")

    print("=" * 75)

    print("Ficheiros analisados :", stats["scanned"])

    print("Ficheiros válidos    :", stats["valid"])

    print("Ficheiros corrigidos :", stats["fixed"])

    print("Ficheiros inalterados:", stats["unchanged"])

    print("Backups criados      :", stats["backups"])

    print("Erros encontrados    :", stats["errors"])

    print("=" * 75)

    if stats["errors"]:

        print(
            "\n[AVISO] Existem ficheiros que necessitam "
            "de correção manual."
        )

    else:

        print("\n[SUCESSO] Análise concluída.")


# ============================================================
# ENTRADA PRINCIPAL
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Detetor e reparador seguro de indentação Python."
    )

    parser.add_argument(
        "directory",
        nargs="?",
        default=DEFAULT_ROOT,
        help="Diretório a analisar."
    )

    parser.add_argument(
        "--fix-tabs",
        action="store_true",
        help="Normalizar TABs na indentação, com backup."
    )

    args = parser.parse_args()

    scan_directory(
        Path(args.directory),
        fix_tabs=args.fix_tabs
    )


if __name__ == "__main__":

    main()
