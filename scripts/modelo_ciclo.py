"""Painel de ciclo econômico brasileiro - versão 2.

Nível x Impulso, com notas -1/0/+1 por indicador e pesos manuais (0 a 3) em
config_pesos.json. Mudanças em relação à v1:

* Expectativas da FGV (Sondagem do Consumidor e Empresarial) no lugar da
  FecomercioSP, lidas das exportações do FGV Dados do ftm-dados.
* Séries sem ajuste sazonal (concessões, M1, veículos) entram pela variação
  em 12 meses da média de 3 meses, o que elimina a sazonalidade sem filtro.
* Cada sinal é comparado com a própria média histórica (padronização em janela
  expansiva, só com dados passados): "acima ou abaixo do normal", não só
  "crescendo". A v1 dava +1 a qualquer série com tendência de alta.
* Juro real ex-ante (Selic - Focus IPCA 12m) entra como indicador de aperto.
* Nível: continua o IBC-Br contra a média de 24 meses (testado contra o hiato
  de um filtro HP unilateral, que dava 27% de falso alarme de recessão fora
  das datas do CODACE; a média de 24m, 3% a 7%). Nos meses em que o IBC-Br
  ainda não saiu, repete o último nível (até 2 meses) e marca "preliminar".
* Expectativas da FGV entram pela mudança em 12 meses (direção), não pelo nível.
* Fase só muda depois de confirmada por N meses seguidos (evita pisca-pisca).

Rodar:  python3 scripts/modelo_ciclo.py             (usa o cache dados/.cache-ciclo.csv)
        python3 scripts/modelo_ciclo.py --atualizar (baixa tudo de novo)
O site é gerado por scripts/ciclo.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dados_ciclo import coletar

RAIZ = Path(__file__).resolve().parent.parent
CONFIG_PATH = RAIZ / "config_pesos.json"
OUT_CSV = RAIZ / "dados" / "ciclo-resultados.csv"

# Recessões do CODACE (trimestrais, convertidas em meses): 2T2014-4T2016 e 1T2020-2T2020
# Fonte: Blog do IBRE/FGV, "Datação dos ciclos econômicos brasileiros de 1970 a 2023" (2024).
CODACE_RECESSOES = [("2014-04-01", "2016-12-01"), ("2020-01-01", "2020-06-01")]

# chave -> (coluna, transformação, inverter, bloco, rótulo)
INDICADORES: dict[str, tuple[str, str, bool, str, str]] = {
    "cred_livre_real":        ("conc_livre_real", "a12_mm3", False, "Crédito e moeda", "Concessões livres (real)"),
    "cred_livre_pf_real":     ("conc_livre_pf_real", "a12_mm3", False, "Crédito e moeda", "Concessões livres PF (real)"),
    "cred_direcionado_real":  ("conc_dir_real", "a12_mm3", False, "Crédito e moeda", "Concessões direcionadas (real)"),
    "juros_pj_livre_inv":     ("juros_pj_livre", "d12_mm3", True, "Crédito e moeda", "Juros crédito livre PJ (inv.)"),
    "juro_real_ex_ante_inv":  ("juro_real_ex_ante", "d12_mm3", True, "Crédito e moeda", "Juro real ex-ante (inv.)"),
    "m1_real":                ("m1_real", "a12_mm3", False, "Crédito e moeda", "M1 (real)"),
    "fgv_expect_consumidor":  ("fgv_expect_consumidor", "d12_mm3", False, "Expectativas", "Expectativas consumidor FGV"),
    "fgv_expect_empresarial": ("fgv_expect_empresarial", "d12_mm3", False, "Expectativas", "Expectativas empresarial FGV"),
    "fgv_conf_industria":     ("fgv_conf_industria", "d12_mm3", False, "Expectativas", "Confiança indústria FGV"),
    "pim_duraveis":           ("pim_duraveis", "c3_mm3", False, "Setores sensíveis", "Indústria: duráveis"),
    "pim_bens_capital":       ("pim_bens_capital", "c3_mm3", False, "Setores sensíveis", "Indústria: bens de capital"),
    "pmc_varejo":             ("pmc_varejo", "c3_mm3", False, "Setores sensíveis", "Varejo (PMC)"),
    "vendas_veiculos":        ("vendas_veiculos", "a12_mm3", False, "Setores sensíveis", "Vendas de veículos"),
    "pim_nao_duraveis":       ("pim_nao_duraveis", "c3_mm3", False, "Defensivos", "Indústria: não duráveis"),
}

FASES = ["Expansão", "Desaceleração", "Recessão", "Recuperação"]


# ----------------------------------------------------------------------------- sinais
def transformar(s: pd.Series, tipo: str) -> pd.Series:
    """Converte a série em um sinal de ritmo, sem usar dados futuros."""
    mm3 = s.rolling(3).mean()
    if tipo == "a12_mm3":      # variação em 12 meses da média de 3 meses (%, sem sazonalidade)
        return (np.log(mm3) - np.log(mm3.shift(12))) * 100
    if tipo == "c3_mm3":       # média de 3 meses contra os 3 meses anteriores, anualizada (séries dessaz.)
        return (np.log(mm3) - np.log(mm3.shift(3))) * 400
    if tipo == "d12_mm3":      # mudança em 12 meses, em pontos (taxas de juros)
        return mm3 - mm3.shift(12)
    if tipo == "nivel_mm3":    # nível suavizado (índices de confiança já padronizados)
        return mm3
    if tipo == "mm3_mm12":     # regra da v1: média de 3m contra média de 12m (%)
        return (mm3 / s.rolling(12).mean() - 1) * 100
    raise ValueError(tipo)


def padronizar(g: pd.Series, min_hist: int, janela: int | None) -> pd.Series:
    """z-score contra a média e o desvio do passado (janela expansiva ou móvel).

    Nos primeiros meses (antes de min_hist observações) usa as estatísticas do
    primeiro ponto válido: é o único trecho com algum uso de dado à frente.
    """
    g = g.dropna()
    if janela:
        mu, sd = g.rolling(janela, min_periods=min_hist).mean(), g.rolling(janela, min_periods=min_hist).std()
    else:
        mu, sd = g.expanding(min_periods=min_hist).mean(), g.expanding(min_periods=min_hist).std()
    mu, sd = mu.bfill(), sd.bfill()
    return (g - mu) / sd.replace(0, np.nan)


def nota(z: pd.Series, zona: float) -> pd.Series:
    return pd.Series(np.select([z > zona, z < -zona], [1.0, -1.0], 0.0), index=z.index).where(z.notna())


# ----------------------------------------------------------------------------- nível
def hp_tendencia(y: np.ndarray, lamb: float) -> np.ndarray:
    n = len(y)
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i:i + 3] = [1.0, -2.0, 1.0]
    return np.linalg.solve(np.eye(n) + lamb * d.T @ d, y)


def hiato_hp_unilateral(s: pd.Series, lamb: float = 14400, min_obs: int = 36) -> pd.Series:
    """Hiato (%) contra a tendência HP calculada só com os dados até cada mês."""
    y = np.log(s.dropna()) * 100
    out = pd.Series(np.nan, index=y.index)
    for i in range(min_obs, len(y) + 1):
        out.iloc[i - 1] = y.iloc[i - 1] - hp_tendencia(y.iloc[:i].values, lamb)[-1]
    return out


def nivel(ibc: pd.Series, metodo: str, p: dict) -> pd.Series:
    if metodo == "hp_unilateral":
        return hiato_hp_unilateral(ibc, p.get("hp_lambda", 14400))
    if metodo == "mm24":
        return (ibc / ibc.rolling(24).mean() - 1) * 100
    raise ValueError(metodo)


# ----------------------------------------------------------------------------- fases
def fase_bruta(nv: float, imp: float) -> str:
    if pd.isna(nv) or pd.isna(imp):
        return ""
    if nv >= 0:
        return "Expansão" if imp > 0 else "Desaceleração"
    return "Recuperação" if imp > 0 else "Recessão"


def confirmar(fases: pd.Series, n: int) -> pd.Series:
    """A fase só troca quando a nova leitura aparece n meses seguidos."""
    if n <= 1:
        return fases
    out, atual, cand, cont = [], "", "", 0
    for f in fases:
        if not f:
            out.append("")
            continue
        if not atual:
            atual = f
        elif f != atual:
            cont = cont + 1 if f == cand else 1
            cand = f
            if cont >= n:
                atual, cont = f, 0
        else:
            cont = 0
        out.append(atual)
    return pd.Series(out, index=fases.index)


def impulso_ponderado(notas: pd.DataFrame, pesos: dict[str, float], min_ind: int = 4) -> pd.Series:
    cols = [c for c, w in pesos.items() if c in notas and w > 0]
    w = pd.Series({c: float(pesos[c]) for c in cols})
    sub = notas[cols]
    num = sub.mul(w, axis=1).sum(axis=1, min_count=1)
    den = sub.notna().mul(w, axis=1).sum(axis=1)
    imp = num / den.replace(0, np.nan)
    return imp.where(sub.notna().sum(axis=1) >= min_ind)


# ----------------------------------------------------------------------------- montagem
def preparar(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    indice = (1 + df["ipca_mom"] / 100).cumprod()
    deflator = indice / indice.dropna().iloc[-1]
    for nom, real in [("conc_livre_nom", "conc_livre_real"), ("conc_dir_nom", "conc_dir_real"),
                      ("conc_livre_pf_nom", "conc_livre_pf_real"), ("m1_nom", "m1_real")]:
        df[real] = df[nom] / deflator
    df["prop_direcionado_pct"] = df["conc_dir_nom"] / df["conc_total_nom"] * 100
    df["juro_real_ex_ante"] = ((1 + df["selic_mes"] / 100) / (1 + df["focus_ipca_12m"] / 100) - 1) * 100
    return df


def rodar(raw: pd.DataFrame, cfg: dict, transf_override: dict | None = None) -> pd.DataFrame:
    p = cfg["parametros"]
    df = preparar(raw)
    notas = pd.DataFrame(index=df.index)
    for k, (col, tipo, inv, _, _) in INDICADORES.items():
        tipo = (transf_override or {}).get(k, tipo)
        g = transformar(df[col], tipo)
        z = padronizar(g, p["min_historico_meses"], p.get("janela_padronizacao_meses"))
        z = (-z if inv else z).reindex(df.index)
        df[f"z_{k}"] = z
        df[f"nota_{k}"] = nota(z, p["zona_neutra_z"])
        notas[k] = df[f"nota_{k}"]
    df["impulso_total"] = impulso_ponderado(notas, cfg["pesos_impulso"], p.get("min_indicadores", 4))
    df["ibc_br_mm24"] = df["ibc_br"].rolling(24).mean()
    nv = nivel(df["ibc_br"], p["metodo_nivel"], p).reindex(df.index)
    df["nivel_ibcbr_pct"] = nv.ffill(limit=2)
    df["preliminar"] = nv.isna() & df["nivel_ibcbr_pct"].notna()
    df["fase_bruta"] = [fase_bruta(a, b) for a, b in zip(df["nivel_ibcbr_pct"], df["impulso_total"])]
    df["fase"] = confirmar(df["fase_bruta"], p.get("meses_confirmacao", 2))
    rec = pd.Series(0, index=df.index)
    for a, b in CODACE_RECESSOES:
        rec[(rec.index >= a) & (rec.index <= b)] = 1
    df["recessao_codace"] = rec
    return df


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw = coletar(atualizar="--atualizar" in sys.argv)
    df = rodar(raw, cfg)
    ini = cfg["parametros"].get("inicio_saida", "2012-01-01")
    out = df[df.index >= ini]
    out.to_csv(OUT_CSV, index_label="data", float_format="%.4f")

    from avaliacao import avaliar, resumo_indicadores

    val = out[out["fase"] != ""]
    u = val.iloc[-1]
    print(f"Classificado: {val.index[0]:%Y-%m} a {val.index[-1]:%Y-%m} ({len(val)} meses)")
    print(f"Último mês: {val.index[-1]:%Y-%m} | fase {u['fase']} (bruta: {u['fase_bruta']}) | "
          f"nível {u['nivel_ibcbr_pct']:+.2f}% | impulso {u['impulso_total']:+.2f} | "
          f"direcionado {u['prop_direcionado_pct']:.1f}% | juro real ex-ante {u['juro_real_ex_ante']:.2f}%")
    print(val["fase"].value_counts().to_string())
    print("\nAvaliação:", json.dumps(avaliar(df), ensure_ascii=False, indent=1))
    print("\nIndicadores:\n" + resumo_indicadores(df).to_string())


if __name__ == "__main__":
    main()
