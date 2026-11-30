"""Métricas para comparar versões do painel contra o CODACE e o IBC-Br futuro."""

from __future__ import annotations

import numpy as np
import pandas as pd

INICIO_AVAL = "2012-01-01"


def auc(score: pd.Series, alvo: pd.Series) -> float:
    """Área sob a curva ROC (0,5 = acaso; 1 = separa recessão perfeitamente)."""
    d = pd.concat([score, alvo], axis=1).dropna()
    if d.iloc[:, 1].nunique() < 2:
        return np.nan
    r = d.iloc[:, 0].rank()
    pos = d.iloc[:, 1] == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cresc_futuro(ibc: pd.Series, h: int) -> pd.Series:
    mm3 = ibc.rolling(3).mean()
    return (np.log(mm3.shift(-h)) - np.log(mm3)) * 100


def antecedencia(imp: pd.Series, inicio: str, janela: int = 12) -> float | None:
    """Meses entre o 1º impulso negativo sustentado (2 meses) e o início da recessão.
    Negativo = o sinal veio depois do início."""
    t0 = pd.Timestamp(inicio)
    trecho = imp[(imp.index >= t0 - pd.DateOffset(months=janela)) & (imp.index <= t0 + pd.DateOffset(months=6))]
    neg = (trecho < 0) & (trecho.shift(1) < 0)
    if not neg.any():
        return None
    primeiro = neg[neg].index[0] - pd.DateOffset(months=1)
    return (t0.year - primeiro.year) * 12 + (t0.month - primeiro.month)


def avaliar(df: pd.DataFrame, inicio: str = INICIO_AVAL) -> dict:
    d = df[df.index >= inicio].copy()
    d["f3"], d["f6"] = cresc_futuro(df["ibc_br"], 3), cresc_futuro(df["ibc_br"], 6)
    rec = d["recessao_codace"]
    fase = d["fase"]
    ok = fase != ""
    return {
        "meses": int(ok.sum()),
        "corr_impulso_cresc_3m_a_frente": round(d["impulso_total"].corr(d["f3"]), 3),
        "corr_impulso_cresc_6m_a_frente": round(d["impulso_total"].corr(d["f6"]), 3),
        "auc_recessao_mesmo_mes": round(auc(-d["impulso_total"], rec), 3),
        "auc_recessao_3m_a_frente": round(auc(-d["impulso_total"], rec.shift(-3)), 3),
        "recessao_codace_lida_como_recessao_ou_desacel": round(fase[ok & (rec == 1)].isin(["Recessão", "Desaceleração"]).mean(), 3),
        "recessao_codace_lida_como_recessao": round((fase[ok & (rec == 1)] == "Recessão").mean(), 3),
        "falso_alarme_recessao_fora_do_codace": round((fase[ok & (rec == 0)] == "Recessão").mean(), 3),
        "trocas_de_fase": int((fase[ok] != fase[ok].shift()).sum() - 1),
        "antecedencia_meses_2014": antecedencia(df["impulso_total"], "2014-04-01"),
        "antecedencia_meses_2020": antecedencia(df["impulso_total"], "2020-01-01"),
    }


def resumo_indicadores(df: pd.DataFrame, inicio: str = INICIO_AVAL) -> pd.DataFrame:
    """Poder de cada indicador sozinho: correlação com o IBC-Br 6m à frente e AUC de recessão."""
    from modelo_ciclo import INDICADORES

    d = df[df.index >= inicio]
    f6 = cresc_futuro(df["ibc_br"], 6).reindex(d.index)
    linhas = []
    for k, (_, _, _, bloco, rot) in INDICADORES.items():
        z = d[f"z_{k}"]
        linhas.append({"indicador": k, "bloco": bloco, "n": int(z.notna().sum()),
                       "corr_cresc_6m": round(z.corr(f6), 2),
                       "auc_recessao": round(auc(-z, d["recessao_codace"]), 2),
                       "auc_recessao_3m": round(auc(-z, d["recessao_codace"].shift(-3)), 2),
                       "nota_ultima": d[f"nota_{k}"].dropna().iloc[-1] if d[f"nota_{k}"].notna().any() else np.nan,
                       "mes_ultima": f"{d[f'nota_{k}'].last_valid_index():%Y-%m}"})
    return pd.DataFrame(linhas).set_index("indicador")
