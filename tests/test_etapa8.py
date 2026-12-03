# [IA] Claude Opus 5.5 - 2026-12-03 - tests/test_etapa8.py: testes da Etapa 8 (sazonalidade e G2, 2a ordem com 16 estados e BIC, municipios x populacao)
"""Testes de src/etapa8.py, escritos antes do código.

Decisões testadas (e documentadas no relatório):
  (a) a estação de uma transição é a da semana de ORIGEM: SE 1–26 → A; SE 27 em diante (inclui a 53) → B;
  (b) ordem 1 e ordem 2 comparadas na MESMA amostra de trios consecutivos; estados (i, j) sem trio observado
      recebem a linha da ordem 1 (p̂_jk), para que a matriz de 16 estados seja estocástica;
  (c) municípios elegíveis = mesmo critério da E1 (≥5 semanas em cada nível e ≥400 transições válidas).
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from src import etapa8
from src.dados import carregar_serie, contar_transicoes
from src.etapa1 import codigo_se
from src.etapa3 import contagens_e_ocupacao, geocodes_do_estado, matriz_transicao
from src.etapa8 import (
    bic,
    contagens_por_estacao,
    contagens_triplas,
    g2_contingencia,
    g2_homogeneidade,
    logverossimilhancas,
    matriz_16,
    matriz_anual,
)
from src.markov import calcula_distribuicao_estacionaria_sistema


def _serie(niveis, inicio):
    datas = pd.date_range(inicio, periods=len(niveis), freq="7D")
    return pd.DataFrame({"data_iniSE": datas, "SE": codigo_se(datas), "nivel": np.array(niveis, dtype=float)})


# ================================================================= (a) sazonalidade
def test_estacao_e_a_da_semana_de_origem():
    s = _serie([1, 2, 3, 4], inicio="2024-06-16")  # SE 25, 26, 27, 28 de 2024
    assert list(s["SE"]) == [202425, 202426, 202427, 202428]
    CA, CB = contagens_por_estacao(s)
    # pares: 25→26 (A), 26→27 (A, começa na 26), 27→28 (B)
    assert CA.sum() == 2 and CA[0, 1] == 1 and CA[1, 2] == 1
    assert CB.sum() == 1 and CB[2, 3] == 1


def test_estacoes_nao_atravessam_lacuna_e_somam_a_contagem_total():
    s = _serie([1, 1, 2, 2, 3, 3, 4, 4, 1, 1], inicio="2024-06-02")
    s.loc[4, "nivel"] = np.nan
    CA, CB = contagens_por_estacao(s)
    np.testing.assert_array_equal(CA + CB, contar_transicoes(s))


def test_es_agregado_por_estacao_soma_a_matriz_do_es():
    CA, CB = etapa8.contagens_estacao_es()
    C, _ = contagens_e_ocupacao(geocodes_do_estado())
    np.testing.assert_array_equal(CA + CB, C)
    assert C.sum() == 44694 and CA.sum() > 0 and CB.sum() > 0


def test_g2_a_mao_em_duas_linhas():
    CA = np.array([[8, 2], [1, 9]])
    CB = np.array([[2, 8], [1, 9]])
    r = g2_homogeneidade(CA, CB)
    # linha 1: agregada 0,5/0,5; A = 0,8/0,2; B = 0,2/0,8. Linha 2: idênticas → 0
    esperado = 2 * (8 * np.log(0.8 / 0.5) + 2 * np.log(0.2 / 0.5) + 2 * np.log(0.2 / 0.5) + 8 * np.log(0.8 / 0.5))
    assert r["G2"] == pytest.approx(esperado)
    assert r["gl"] == 2 and r["c_i"] == [2, 2]
    assert r["quantil_95"] == pytest.approx(chi2.ppf(0.95, 2))
    assert r["p_valor"] == pytest.approx(chi2.sf(esperado, 2))


def test_g2_zero_quando_as_estacoes_sao_proporcionais():
    CA = np.array([[6, 3, 1, 0], [2, 4, 2, 0], [0, 1, 2, 1], [0, 1, 1, 6]])
    r = g2_homogeneidade(CA, 2 * CA)
    assert r["G2"] == pytest.approx(0.0, abs=1e-12)
    assert r["gl"] == 2 + 2 + 2 + 2  # positivos por linha: 3, 3, 3, 3


def test_g2_ignora_celulas_vazias_e_conta_gl_pela_linha_agregada():
    CA = np.array([[5, 0], [3, 3]])
    CB = np.array([[5, 0], [1, 5]])
    r = g2_homogeneidade(CA, CB)
    assert r["c_i"] == [1, 2] and r["gl"] == 1
    assert np.isfinite(r["G2"])


def test_g2_por_contingencia_bate_com_a_formula_no_es():
    CA, CB = etapa8.contagens_estacao_es()
    r1 = g2_homogeneidade(CA, CB)
    r2 = g2_contingencia(CA, CB)
    assert r2["G2"] == pytest.approx(r1["G2"], rel=1e-10)
    assert r2["gl"] == r1["gl"]


def test_g2_terceiro_caminho_por_laco_no_es():
    CA, CB = etapa8.contagens_estacao_es()
    C = CA + CB
    total = 0.0
    for S in (CA, CB):
        for i in range(4):
            for j in range(4):
                if S[i, j] > 0:
                    total += S[i, j] * np.log((S[i, j] / S[i].sum()) / (C[i, j] / C[i].sum()))
    assert g2_homogeneidade(CA, CB)["G2"] == pytest.approx(2 * total, rel=1e-12)


def test_matriz_anual_e_produto_das_potencias_26():
    PA = np.array([[0.9, 0.1], [0.3, 0.7]])
    PB = np.array([[0.6, 0.4], [0.2, 0.8]])
    r = matriz_anual(PA, PB)
    esperado = np.linalg.matrix_power(PA, 26) @ np.linalg.matrix_power(PB, 26)
    np.testing.assert_allclose(r["A"], esperado, atol=1e-14)
    assert r["dif_dois_caminhos"] < 1e-12
    np.testing.assert_allclose(r["pi_A"] @ r["A"], r["pi_A"], atol=1e-12)
    assert r["pi_A"].sum() == pytest.approx(1)


# ================================================================= (b) ordem
def test_triplas_a_mao_e_lacuna():
    s = _serie([1, 2, 3, 2, 2, 4], inicio="2024-01-07")
    s.loc[4, "nivel"] = np.nan
    T = contagens_triplas(s)
    # trios válidos: (1,2,3) e (2,3,2); os que tocam a lacuna (índice 4) ficam fora
    assert T.sum() == 2 and T[0, 1, 2] == 1 and T[1, 2, 1] == 1


def test_matriz_16_estrutura_estocastica_e_preenchimento():
    T = np.zeros((4, 4, 4), dtype=int)
    T[0, 0, 0], T[0, 0, 1], T[0, 1, 1] = 3, 1, 2
    P1 = np.array([[0.5, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    P2, observado = matriz_16(T, P1)
    assert P2.shape == (16, 16)
    np.testing.assert_allclose(P2.sum(axis=1), 1, atol=1e-12)
    assert P2[0, 0] == pytest.approx(0.75) and P2[0, 1] == pytest.approx(0.25)  # (1,1)→(1,1) e (1,1)→(1,2)
    assert P2[1, 5] == pytest.approx(1.0)  # (1,2)→(2,2)
    # estado (3,4) não observado: recebe a linha 4 da ordem 1, colocada nas colunas (4,k)
    np.testing.assert_allclose(P2[4 * 2 + 3, 12:16], P1[3])
    assert observado.sum() == 2 and observado[0] and observado[1]
    for a in range(16):
        for b in range(16):
            if a % 4 != b // 4:
                assert P2[a, b] == 0


def test_logverossimilhancas_e_parametros_a_mao():
    T = np.zeros((4, 4, 4), dtype=int)
    T[0, 0, 0], T[0, 0, 1], T[1, 0, 0] = 2, 2, 4
    r = logverossimilhancas(T)
    # ordem 1 na mesma amostra: n_11 = 6, n_12 = 2 → ℓ1 = 6 ln(6/8) + 2 ln(2/8)
    assert r["l1"] == pytest.approx(6 * np.log(0.75) + 2 * np.log(0.25))
    # ordem 2: (1,1): 2/4 e 2/4; (2,1): 4/4 → ℓ2 = 4 ln 0,5
    assert r["l2"] == pytest.approx(4 * np.log(0.5))
    assert r["n"] == 8
    assert r["k1"] == 1 and r["k2"] == 1  # linhas com dados: (2−1) e (2−1) + (1−1)
    assert r["k1_cheio"] == 12 and r["k2_cheio"] == 48


def test_bic():
    assert bic(-100.0, 5, 200) == pytest.approx(200 + 5 * np.log(200))


def test_serra_ordem_2_coerente():
    s = carregar_serie(3205002)
    T = contagens_triplas(s)
    assert T.sum() == 572  # 574 semanas sem lacuna → 572 trios
    np.testing.assert_array_equal(T.sum(axis=0), contar_transicoes(s.iloc[1:].reset_index(drop=True)))
    r = etapa8.analisar_ordem(s)
    np.testing.assert_allclose(r["P2"].sum(axis=1), 1, atol=1e-12)
    assert r["l2"] >= r["l1"]  # modelo maior nunca tem verossimilhança menor
    pi16 = r["pi16"]
    np.testing.assert_allclose(pi16 @ r["P2"], pi16, atol=1e-12)
    # estacionariedade: as marginais em X_{t−1} e em X_t coincidem
    np.testing.assert_allclose(r["marginal_t"], r["marginal_t_menos_1"], atol=1e-12)
    assert r["dif_pi16_metodos"] < 1e-10


# ================================================================= (c) municípios
def test_populacao_congelada():
    p = etapa8.carregar_populacao()
    assert len(p) == 78 and p["populacao_2022"].sum() == 3833712
    assert p.set_index("geocode").loc[3205002, "populacao_2022"] == 520653
    assert p.set_index("geocode").loc[3205309, "populacao_2022"] == 322869


def test_municipios_elegiveis_e_coerencia_com_etapas_anteriores():
    t = etapa8.analisar_municipios()
    assert len(t) == 26 and t["geocode"].is_unique
    serra = t.set_index("geocode").loc[3205002]
    P = matriz_transicao(contar_transicoes(carregar_serie(3205002)))
    pi = calcula_distribuicao_estacionaria_sistema(P)
    assert serra["pi4"] == pytest.approx(pi[3], abs=1e-12)
    assert serra["m14"] == pytest.approx(60.8283261802574, abs=1e-9)  # mesmo m14 da E5
    assert serra["lambda2_abs"] == pytest.approx(0.8794075715284166, abs=1e-10)  # mesmo |λ2| da E4
    assert serra["populacao_2022"] == 520653
    assert (t["transicoes"] >= 400).all()
    assert (t["dif_pi4"] < 1e-10).all() and (t["dif_lambda2"] < 1e-8).all() and (t["dif_m14"] < 1e-8).all()


def test_top10_ordenado():
    t = etapa8.analisar_municipios()
    top = etapa8.top10(t)
    assert len(top) == 10 and list(top["pi4"]) == sorted(top["pi4"], reverse=True)
    assert top["pi4"].iloc[-1] >= t["pi4"].nlargest(10).iloc[-1]
    assert {"municipio", "pi4", "transicoes", "populacao_2022"} <= set(top.columns)


# ================================================================= saídas
def test_main_grava_saidas(tmp_path):
    etapa8.main(saida=tmp_path)
    tab = tmp_path / "tabelas"
    for nome in ["e8a_matrizes.csv", "e8a_teste_G2.csv", "e8a_matriz_anual.csv", "e8b_bic.csv",
                 "e8b_matriz16.csv", "e8b_estacionaria.csv", "e8c_municipios.csv", "e8c_top10.csv", "e8_resumo.csv"]:
        assert (tab / nome).exists(), nome
    assert (tmp_path / "figuras" / "e8c_pi4_populacao.png").stat().st_size > 10_000
    g = pd.read_csv(tab / "e8a_teste_G2.csv")
    assert g.loc[0, "G2_formula"] == pytest.approx(g.loc[0, "G2_contingencia"], rel=1e-10)
    res = pd.read_csv(tab / "e8_resumo.csv").set_index("verificacao")["valor"]
    assert res["max_erro_linhas_16"] <= 1e-12 and res["violacoes_estrutura_16"] == 0


def test_main_para_se_as_duas_implementacoes_de_G2_discordarem(tmp_path, monkeypatch):
    original = etapa8.g2_contingencia

    def errada(CA, CB):
        r = original(CA, CB)
        r["G2"] += 1.0
        return r

    monkeypatch.setattr(etapa8, "g2_contingencia", errada)
    with pytest.raises(SystemExit, match="G2"):
        etapa8.main(saida=tmp_path)


def test_decisao_do_teste_compara_G2_com_o_quantil():
    forte = g2_homogeneidade(np.array([[80, 20], [10, 90]]), np.array([[20, 80], [10, 90]]))
    fraco = g2_homogeneidade(np.array([[50, 50], [10, 90]]), np.array([[49, 51], [10, 90]]))
    assert forte["G2"] > forte["quantil_95"] and forte["rejeita_homogeneidade"]
    assert fraco["G2"] < fraco["quantil_95"] and not fraco["rejeita_homogeneidade"]


def test_marginal_em_Xt_somada_a_mao():
    r = etapa8.analisar_ordem(carregar_serie(3205002))
    pi16 = r["pi16"]
    a_mao = [sum(pi16[4 * i + k] for i in range(4)) for k in range(4)]  # Σ_i π((i, k))
    np.testing.assert_allclose(r["marginal_t"], a_mao, atol=1e-15)


def test_populacao_rejeita_arquivo_incompleto(tmp_path):
    p = etapa8.carregar_populacao()
    p.iloc[:77].to_csv(tmp_path / etapa8.ARQ_POPULACAO, index=False)
    with pytest.raises(ValueError, match="78"):
        etapa8.carregar_populacao(tmp_path)


def test_main_para_se_a_matriz_16_for_invalida(tmp_path, monkeypatch):
    original = etapa8.analisar_ordem

    def torta(serie):
        r = original(serie)
        r["violacoes_estrutura_16"] = 1
        return r

    monkeypatch.setattr(etapa8, "analisar_ordem", torta)
    with pytest.raises(SystemExit, match="16"):
        etapa8.main(saida=tmp_path)


def test_main_para_se_os_caminhos_dos_municipios_discordarem(tmp_path, monkeypatch):
    original = etapa8.analisar_municipios
    monkeypatch.setattr(etapa8, "analisar_municipios", lambda pasta: original(pasta).assign(dif_m14=1.0))
    with pytest.raises(SystemExit, match="munic"):
        etapa8.main(saida=tmp_path)
# [/IA]

