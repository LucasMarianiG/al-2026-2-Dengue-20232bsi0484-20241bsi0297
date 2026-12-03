# [IA] Claude Opus 5.5 - 2026-11-30 - tests/test_etapa7.py: testes da Etapa 7 (previsao fora da amostra: Brier, log-score, persistencia, climatologia)
"""Testes de src/etapa7.py, escritos antes do código.

Decisões testadas (e documentadas no relatório):
  * treino = transições cujas DUAS semanas estão em 2015–2022 (ano = SE // 100); o par 2022→2023 fica fora;
  * teste = pares (t, t+h) com as duas semanas em 2023–2025 e no mesmo segmento contíguo (lacuna interrompe);
  * a estimação recebe só as linhas do treino: mudar o teste não muda P̂_treino.
"""
import numpy as np
import pandas as pd
import pytest

from src import etapa7
from src.dados import carregar_serie
from src.etapa1 import codigo_se
from src.etapa7 import (
    HORIZONTES,
    PISO,
    brier,
    estimar_treino,
    log_score,
    pares_teste,
    prever,
)
from src.markov import calcula_distribuicao_estacionaria_sistema


def _serie(niveis, inicio="2022-12-04"):
    """Série semanal sintética; SE pelo calendário epidemiológico (mesma regra da E1)."""
    datas = pd.date_range(inicio, periods=len(niveis), freq="7D")
    return pd.DataFrame({"data_iniSE": datas, "SE": codigo_se(datas), "nivel": np.array(niveis, dtype=float)})


# ----------------------------------------------------------------- constantes e pontuações
def test_constantes_do_enunciado():
    assert HORIZONTES == (1, 4, 8) and PISO == 1e-6
    assert etapa7.ANO_FIM_TREINO == 2022 and etapa7.ANOS_TESTE == (2023, 2025)


def test_brier_e_log_a_mao():
    p = np.array([[0.5, 0.5, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]])
    y = np.array([1, 4])
    # linha 1: (0,5−1)² + 0,5² = 0,5 ; linha 2: 0,01 + 0,04 + 0,09 + 0,36 = 0,50
    assert brier(p, y) == pytest.approx(0.5)
    assert log_score(p, y) == pytest.approx(-(np.log(0.5) + np.log(0.4)) / 2)


def test_log_usa_piso_quando_a_probabilidade_e_zero():
    p = np.array([[1.0, 0.0, 0.0, 0.0]])
    assert log_score(p, np.array([2])) == pytest.approx(-np.log(1e-6))
    assert np.isfinite(log_score(p, np.array([2])))


def test_pontuacoes_rejeitam_previsao_que_nao_soma_1():
    with pytest.raises(ValueError, match="soma"):
        brier(np.array([[0.5, 0.4, 0.0, 0.0]]), np.array([1]))
    with pytest.raises(ValueError, match="soma"):
        log_score(np.array([[0.5, 0.4, 0.0, 0.0]]), np.array([1]))


def test_brier_por_laco_independente_no_dado_real():
    s = carregar_serie(3205002)
    _, P, pi = estimar_treino(s)
    par = pares_teste(s, 4)
    p = prever("markov", par["x_t"].to_numpy(), P, pi, 4)
    total = 0.0
    for k in range(len(par)):
        e = np.zeros(4)
        e[par["x_th"].iloc[k] - 1] = 1.0
        total += sum((p[k, j] - e[j]) ** 2 for j in range(4))
    assert brier(p, par["x_th"].to_numpy()) == pytest.approx(total / len(par), abs=1e-14)


# ----------------------------------------------------------------- treino sem informação do teste
def test_treino_exclui_o_par_que_cruza_2022_para_2023():
    s = _serie([1, 2, 1, 2, 4, 4])  # 04/12/2022 .. 08/01/2023: a 5ª semana já é a SE 1/2023
    anos = s["SE"] // 100
    assert list(anos) == [2022, 2022, 2022, 2022, 2023, 2023]
    C, se_max = etapa7.contagens_treino(s)
    assert se_max == 202252
    assert C.sum() == 3 and C[1, 3] == 0  # o 2→4 cruza o limite e não entra


def test_mudar_o_periodo_de_teste_nao_muda_o_treino():
    s = carregar_serie(3205309)
    _, P, pi = estimar_treino(s)
    rng = np.random.default_rng(2026)
    s2 = s.copy()
    teste = s2["SE"] // 100 >= 2023
    s2.loc[teste, "nivel"] = rng.integers(1, 5, teste.sum())
    _, P2, pi2 = estimar_treino(s2)
    assert np.array_equal(P, P2) and np.array_equal(pi, pi2)


def test_treino_real_e_estocastico_e_usa_so_ate_2022():
    for g in (3205002, 3205309):
        s = carregar_serie(g)
        C, P, pi = estimar_treino(s)
        assert C.sum() == 416  # 417 semanas de 2015 a 2022, sem lacunas: 416 transições
        assert np.allclose(P.sum(axis=1), 1, atol=1e-12) and (P >= 0).all()
        assert np.allclose(pi, calcula_distribuicao_estacionaria_sistema(P), atol=1e-12)


# ----------------------------------------------------------------- pares de teste
def test_pares_nao_atravessam_lacuna_e_ficam_no_teste():
    s = _serie([1, 1, 2, 2, 3, 3, 4, 4, 1, 1], inicio="2022-12-25")  # 1ª semana em 2022
    s.loc[5, "nivel"] = np.nan  # lacuna na 6ª semana
    par = pares_teste(s, 2)
    # origens possíveis em 2023: índices 1..9; precisa (t, t+2) no mesmo segmento sem a lacuna em 5
    assert list(par["idx_t"]) == [1, 2, 6, 7]
    assert list(par["x_t"]) == [1, 2, 4, 4] and list(par["x_th"]) == [2, 3, 1, 1]


def test_pares_reais_em_serie_sem_lacuna():
    for g in (3205002, 3205309):
        s = carregar_serie(g)
        n_teste = int((s["SE"] // 100 >= 2023).sum())
        assert n_teste == 157
        for h in HORIZONTES:
            par = pares_teste(s, h)
            assert len(par) == n_teste - h
            assert (par["SE_t"] // 100 >= 2023).all() and (par["SE_th"] // 100 <= 2025).all()
            dias = (par["data_th"] - par["data_t"]).dt.days
            assert (dias == 7 * h).all()


# ----------------------------------------------------------------- previsões
def test_previsoes_dos_tres_metodos():
    P = np.array([[0.9, 0.1, 0, 0], [0.2, 0.6, 0.2, 0], [0, 0.3, 0.5, 0.2], [0, 0, 0.4, 0.6]])
    pi = calcula_distribuicao_estacionaria_sistema(P)
    x = np.array([1, 4])
    np.testing.assert_allclose(prever("persistencia", x, P, pi, 4), [[1, 0, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(prever("climatologia", x, P, pi, 4), np.vstack([pi, pi]))
    P2 = P @ P
    np.testing.assert_allclose(prever("markov", x, P, pi, 2), P2[[0, 3]], atol=1e-15)
    with pytest.raises(ValueError, match="método"):
        prever("outro", x, P, pi, 1)


def test_markov_com_h_1_e_a_propria_linha_de_P():
    s = carregar_serie(3205002)
    _, P, pi = estimar_treino(s)
    np.testing.assert_array_equal(prever("markov", np.array([1, 2, 3, 4]), P, pi, 1), P)


def test_persistencia_tem_brier_igual_ao_dobro_da_fracao_de_mudancas():
    s = carregar_serie(3205002)
    _, P, pi = estimar_treino(s)
    for h in HORIZONTES:
        par = pares_teste(s, h)
        p = prever("persistencia", par["x_t"].to_numpy(), P, pi, h)
        mudou = (par["x_t"] != par["x_th"]).mean()
        assert brier(p, par["x_th"].to_numpy()) == pytest.approx(2 * mudou)


def test_climatologia_tem_brier_pela_formula_fechada():
    s = carregar_serie(3205309)
    _, P, pi = estimar_treino(s)
    par = pares_teste(s, 8)
    y = par["x_th"].to_numpy()
    p = prever("climatologia", par["x_t"].to_numpy(), P, pi, 8)
    esperado = np.mean(1 - 2 * pi[y - 1] + (pi ** 2).sum())
    assert brier(p, y) == pytest.approx(esperado)


# ----------------------------------------------------------------- avaliação e saídas
def test_avaliar_tabela_horizonte_por_metodo():
    t = etapa7.avaliar(carregar_serie(3205002), "Serra")
    assert len(t) == 9 and set(t["metodo"]) == {"markov", "persistencia", "climatologia"}
    assert list(t[t["metodo"] == "markov"]["T"]) == [156, 153, 149]
    assert (t["brier"] >= 0).all() and (t["brier"] <= 2).all()
    assert (t["log"] > 0).all() and (t["log"] <= -np.log(PISO) + 1e-12).all()


def test_main_grava_saidas(tmp_path):
    r = etapa7.main(saida=tmp_path)
    tab = tmp_path / "tabelas"
    p = pd.read_csv(tab / "e7_pontuacoes.csv")
    assert list(p.columns) == ["territorio", "h", "metodo", "T", "brier", "log"]
    assert len(p) == 18 and set(p["territorio"]) == {"Serra", "Vitória"}
    f = pd.read_csv(tab / "e7_previsao_2024.csv")
    # ano epidemiológico: a SE 1/2024 começa em 31/12/2023, então o teste usa o código SE, não a data
    assert (f["SE_alvo"] // 100 == 2024).all() and f["p4_markov"].between(0, 1).all()
    assert len(f) == 2 * 52
    assert (tmp_path / "figuras" / "e7_previsao_2024.png").stat().st_size > 10_000
    res = pd.read_csv(tab / "e7_resumo.csv")
    assert (res["max_erro_soma"] <= 1e-12).all()
    assert (res["dif_potencias"] <= 1e-12).all()
    assert (res["se_max_treino"] <= 202253).all()
    assert r is not None


def test_main_para_se_alguma_previsao_nao_soma_1(tmp_path, monkeypatch):
    original = etapa7.prever

    def torta(metodo, x, P, pi, h):
        p = original(metodo, x, P, pi, h)
        return p * 1.01 if metodo == "markov" else p

    monkeypatch.setattr(etapa7, "prever", torta)
    with pytest.raises((SystemExit, ValueError)):
        etapa7.main(saida=tmp_path)


def test_previsao_2024_confere_com_P4_calculada_a_parte():
    s = carregar_serie(3205002)
    _, P, pi = estimar_treino(s)
    P4 = np.linalg.matrix_power(P, 4)  # caminho independente
    f = etapa7.previsao_2024(s, "Serra")
    por_alvo = s.set_index("SE")
    for r in f.itertuples():
        k = s.index[s["SE"] == r.SE_alvo][0]
        origem = int(s["nivel"][k - 4])
        assert r.p4_markov == pytest.approx(P4[origem - 1, 3], abs=1e-14)
        assert r.nivel_observado == por_alvo.loc[r.SE_alvo, "nivel"]
    assert (f["p4_climatologia"] == pi[3]).all()


def test_main_para_se_as_duas_potencias_discordarem(tmp_path, monkeypatch):
    monkeypatch.setattr(etapa7, "potencia_por_multiplicacao", lambda P, n: np.linalg.matrix_power(P, n) + 1e-9)
    with pytest.raises(SystemExit, match="verificação"):
        etapa7.main(saida=tmp_path)


def test_main_para_se_o_treino_passar_de_2022(tmp_path, monkeypatch):
    original = etapa7.contagens_treino
    monkeypatch.setattr(etapa7, "contagens_treino", lambda s: (original(s)[0], 202301))
    with pytest.raises(SystemExit, match="treino"):
        etapa7.main(saida=tmp_path)
# [/IA]

