"""Teste de Markov-Switching sobre o painel v2 (comparação com a linha de base).

Dois modelos de 2 regimes (só a média troca de regime, variância constante,
como em Hamilton 1989), reestimados a cada mês só com os dados até aquele mês:

* MS-Impulso (antecedente): sobre o "impulso contínuo" do painel, a média dos
  z-scores dos 14 indicadores (cortados em ±3). Dá P(regime fraco).
* MS-Fator (coincidente, em 2 passos): 1º componente principal do crescimento
  (média de 3 meses) de IBC-Br, PIM duráveis, bens de capital, não duráveis e
  PMC; depois o MS sobre o fator. Dummies para mar-ago/2020 isolam a pandemia.
  É uma versão simplificada do MS-DFM de Chauvet (2001), que estima tudo junto.

A fase "MS" troca o impulso de notas pelo sinal 1 - 2*P(regime fraco) e passa
pela mesma regra de confirmação e pelas mesmas métricas do CODACE.

Requer statsmodels (requirements.txt).
    python3 scripts/ms_ciclo.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from avaliacao import avaliar
from dados_ciclo import coletar
from modelo_ciclo import INDICADORES, confirmar, fase_bruta, rodar

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
INICIO_RT = "2012-01-01"
MESES_PANDEMIA = pd.date_range("2020-03-01", "2020-08-01", freq="MS")


def impulso_continuo(df: pd.DataFrame) -> pd.Series:
    z = pd.concat([df[f"z_{k}"].clip(-3, 3) for k in INDICADORES], axis=1)
    return z.mean(axis=1).where(z.notna().sum(axis=1) >= 4).dropna()


def fator_coincidente(df: pd.DataFrame, ate: pd.Timestamp) -> pd.Series:
    cols = ["ibc_br", "pim_duraveis", "pim_bens_capital", "pim_nao_duraveis", "pmc_varejo"]
    g = pd.concat({c: np.log(df[c].rolling(3).mean()).diff() * 100 for c in cols}, axis=1)
    g = g[g.index <= ate].dropna()
    z = (g - g.mean()) / g.std()
    w = np.linalg.eigh(np.cov(z.T.values))[1][:, -1]
    w *= np.sign(w.sum())
    return pd.Series(z.values @ w, index=z.index)


def ajustar(y: pd.Series, com_dummies: bool, inicio=None):
    exog = None
    if com_dummies:
        ds = [m for m in MESES_PANDEMIA if m in y.index]
        if ds:
            exog = pd.DataFrame({f"d{m:%Y%m}": (y.index == m).astype(float) for m in ds}, index=y.index)
    mod = sm.tsa.MarkovRegression(y, k_regimes=2, switching_variance=False, exog=exog)
    res = None
    if inicio is not None and len(inicio) == len(mod.start_params):
        try:
            res = mod.fit(start_params=inicio, disp=False)
        except Exception:
            res = None
    if res is None or not np.isfinite(res.llf):
        res = mod.fit(search_reps=10, disp=False)
    fraco = int(np.argmin(res.params[["const[0]", "const[1]"]].values))
    return res, fraco


def tempo_real(serie_ate, com_dummies: bool, meses: pd.DatetimeIndex) -> pd.Series:
    """P(regime fraco) filtrada no último mês, reestimando com dados até cada mês."""
    out, ini = {}, None
    for t in meses:
        y = serie_ate(t)
        if len(y) < 60 or y.index[-1] != t:
            continue
        res, fraco = ajustar(y, com_dummies, ini)
        ini = res.params.values
        out[t] = float(res.filtered_marginal_probabilities[fraco].iloc[-1])
    return pd.Series(out)


def fase_ms(df: pd.DataFrame, p_fraco: pd.Series, n_conf: int) -> pd.DataFrame:
    d = df.copy()
    d["impulso_total"] = (1 - 2 * p_fraco).reindex(d.index)
    d["fase_bruta"] = [fase_bruta(a, b) for a, b in zip(d["nivel_ibcbr_pct"], d["impulso_total"])]
    d["fase"] = confirmar(d["fase_bruta"], n_conf)
    return d


def calcular(df: pd.DataFrame, cfg: dict) -> dict:
    """Probabilidades em tempo real, suavizadas e a comparação com o painel."""
    ic = impulso_continuo(df)
    meses = df.index[df.index >= INICIO_RT]
    p_imp = tempo_real(lambda t: ic[ic.index <= t], False, meses)
    p_fat = tempo_real(lambda t: fator_coincidente(df, t), True, meses)
    r_imp, f1 = ajustar(ic, False)
    n = cfg["parametros"].get("meses_confirmacao", 2)
    variantes = {"painel": df, "ms_impulso": fase_ms(df, p_imp, n), "ms_fator": fase_ms(df, p_fat, n)}
    return {"p_impulso": p_imp, "p_fator": p_fat,
            "p_impulso_suavizada": r_imp.smoothed_marginal_probabilities[f1],
            "media_regimes": r_imp.params[["const[0]", "const[1]"]].to_dict(),
            "duracoes": r_imp.expected_durations.tolist(),
            "comparacao": {k: avaliar(v) for k, v in variantes.items()}}


def main() -> None:
    cfg = json.loads((RAIZ / "config_pesos.json").read_text(encoding="utf-8"))
    r = calcular(rodar(coletar(), cfg), cfg)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(r["comparacao"]).T.to_string())
    print(pd.DataFrame({"MS-Impulso": r["p_impulso"], "MS-Fator": r["p_fator"]}).tail(6).round(2).to_string())


if __name__ == "__main__":
    main()
