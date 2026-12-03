# [IA] Claude Opus 5.5 - 2026-12-03 - tests/test_run_all.py: o run_all.py regenera tudo a partir dos dados congelados, sem internet
"""Testes do run_all.py: reprodutibilidade offline (critério R2 do enunciado)."""
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import run_all


def _arquivos(pasta):
    pasta = Path(pasta)
    return sorted(str(p.relative_to(pasta)).replace("\\", "/") for p in pasta.rglob("*")
                  if p.is_file() and p.name != ".gitkeep")  # .gitkeep só mantém as pastas no Git


@pytest.fixture(scope="module")
def saida_offline(tmp_path_factory):
    """Roda o pipeline inteiro numa pasta temporária com a rede bloqueada."""
    saida = tmp_path_factory.mktemp("results")
    original = socket.socket

    def sem_rede(*args, **kwargs):
        raise RuntimeError("acesso à rede durante o run_all.py")

    socket.socket = sem_rede
    try:
        run_all.main(saida=saida)
    finally:
        socket.socket = original
    return saida


def test_regenera_exatamente_os_arquivos_de_results(saida_offline):
    assert _arquivos(saida_offline) == _arquivos("results")


def test_tabelas_regeneradas_iguais_as_do_repositorio(saida_offline):
    for nome in _arquivos("results"):
        if not nome.endswith(".csv"):
            continue
        a = pd.read_csv(Path("results") / nome)
        b = pd.read_csv(saida_offline / nome)
        assert list(a.columns) == list(b.columns) and a.shape == b.shape, nome
        num = a.select_dtypes("number").columns
        pd.testing.assert_frame_equal(a[num], b[num], check_exact=False, rtol=0, atol=1e-9, obj=nome)
        resto = [c for c in a.columns if c not in num]
        # texto: vazio vira "" antes de comparar (no pandas 3, NaN de texto continua NaN e NaN != NaN)
        assert (a[resto].fillna("").astype(str).values == b[resto].fillna("").astype(str).values).all(), nome


def test_nao_importa_o_script_de_download():
    codigo = "import sys, run_all; print('src.download' in sys.modules, 'requests' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, check=True)
    assert r.stdout.split() == ["False", "False"]


def test_ordem_das_etapas():
    nomes = [nome for nome, _ in run_all.ETAPAS]
    assert nomes[0] == "E1" and nomes.index("E1") < nomes.index("E2")
    assert {"E1", "Canal 2", "Canal 3", "E2", "E3", "E4", "E5", "E6", "E7", "E8"} == set(nomes)


def test_roda_num_console_cp1252_do_windows(tmp_path):
    import os
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    r = subprocess.run([sys.executable, "run_all.py", str(tmp_path / "saida")], capture_output=True, env=env)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-500:]
# [/IA]

