"""Coleta das séries do painel de ciclo (BCB SGS, Focus, IBGE SIDRA e FGV Dados).

Gera um cache mensal em dados/.cache-ciclo.csv para que o modelo e os testes rodem
sem baixar tudo de novo. Rode com --atualizar para refazer o download.

As séries da FGV vêm das exportações do FGV Dados (xgvxConsulta*.xls) da pasta
ftm-dados/dados (clone local em ~/projetos/ftm-dados, ou FTM_DADOS), lidas
pelo mesmo leitor do ftm-dados (scripts/confianca.py).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parent.parent
CACHE = RAIZ / "dados" / ".cache-ciclo.csv"
# clone local do ftm-dados (privado), de onde vêm as exportações do FGV Dados
FTM_SCRIPTS = Path(os.environ.get("FTM_DADOS", Path.home() / "projetos" / "ftm-dados")) / "scripts"

INICIO = 2003
FIM = 2026

# código SGS -> nome da coluna
SGS = {
    "20631": "conc_total_nom",       # Concessões de crédito - Total (R$ mi, sem ajuste sazonal)
    "20634": "conc_livre_nom",       # Concessões - recursos livres - Total
    "20685": "conc_dir_nom",         # Concessões - recursos direcionados - Total
    "20662": "conc_livre_pf_nom",    # Concessões - livres - Pessoas físicas - Total
    "20718": "juros_pj_livre",       # Taxa média de juros - livres - PJ - Total (% a.a.)
    "27788": "m1_nom",               # M1 (média dos dias úteis do mês)
    "24364": "ibc_br",               # IBC-Br com ajuste sazonal
    "433": "ipca_mom",               # IPCA - variação mensal (%)
    "4189": "selic_mes",             # Selic acumulada no mês, anualizada (% a.a.)
    "7389": "vendas_veiculos",       # Vendas de veículos pelas concessionárias (unidades)
}

# (tabela, variável, classificação, nome) - todas com ajuste sazonal (v12607 e v7170)
SIDRA = [
    ("8887", "12607", "c543/129301", "pim_duraveis"),
    ("8887", "12607", "c543/129278", "pim_bens_capital"),
    ("8887", "12607", "c543/129305", "pim_nao_duraveis"),
    ("8880", "7170", "c11046/56734", "pmc_varejo"),
]

# siglas do leitor do ftm-dados -> nome da coluna
FGV = {
    "IE-C": "fgv_expect_consumidor",
    "ICC": "fgv_conf_consumidor",
    "ISA-C": "fgv_sit_atual_consumidor",
    "IE-E": "fgv_expect_empresarial",
    "ICE": "fgv_conf_empresarial",
    "ICI": "fgv_conf_industria",
    "IE-I": "fgv_expect_industria",
    "ICOM": "fgv_conf_comercio",
    "INF": "fgv_inflacao_esperada_consumidor",
}


def _mes(s: pd.Series) -> pd.Series:
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    return s.groupby(level=0).last().sort_index()


def sgs(code: str) -> pd.Series:
    rows: list[dict] = []
    for y0 in range(INICIO, FIM + 1, 10):
        y1 = min(y0 + 9, FIM)
        url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
               f"?formato=json&dataInicial=01/01/{y0}&dataFinal=31/12/{y1}")
        r = requests.get(url, timeout=40)
        if r.status_code == 404 or not r.text.strip().startswith("["):
            continue  # janela sem dados (série começa depois)
        r.raise_for_status()
        rows.extend(r.json())
    df = pd.DataFrame(rows)
    s = pd.Series(pd.to_numeric(df["valor"], errors="coerce").values,
                  index=pd.to_datetime(df["data"], format="%d/%m/%Y"))
    return _mes(s.dropna())


def focus_ipca_12m() -> pd.Series:
    """Mediana Focus do IPCA 12 meses à frente (suavizada), média do mês."""
    url = ("https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
           "ExpectativasMercadoInflacao12Meses?$filter=Indicador%20eq%20'IPCA'%20and%20"
           "Suavizada%20eq%20'S'%20and%20baseCalculo%20eq%200&$format=json&$select=Data,Mediana")
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["value"])
    s = pd.Series(df["Mediana"].astype(float).values, index=pd.to_datetime(df["Data"]))
    s.index = s.index.to_period("M").to_timestamp()
    return s.groupby(level=0).mean().sort_index()


def sidra(tab: str, var: str, cls: str) -> pd.Series:
    url = f"https://apisidra.ibge.gov.br/values/t/{tab}/n1/all/v/{var}/p/{INICIO}01-{FIM}12/{cls}"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    rec = {}
    for row in r.json()[1:]:
        ym, v = str(row["D3C"]), pd.to_numeric(row["V"], errors="coerce")
        if len(ym) == 6 and pd.notna(v):
            rec[pd.Timestamp(int(ym[:4]), int(ym[4:]), 1)] = float(v)
    return pd.Series(rec).sort_index()


def fgv() -> tuple[pd.DataFrame, str]:
    sys.path.insert(0, str(FTM_SCRIPTS))
    import confianca  # leitor do ftm-dados (não grava nada ao importar)

    arqs, ser = confianca.ler()
    cols = {}
    for sigla, nome in FGV.items():
        d = ser[sigla]
        cols[nome] = pd.Series({pd.Timestamp(m + "-01"): v for m, v in d.items()}).sort_index()
    return pd.DataFrame(cols), arqs


def coletar(atualizar: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not atualizar:
        return pd.read_csv(CACHE, index_col=0, parse_dates=True)
    partes = []
    for code, nome in SGS.items():
        print(f"  BCB {code} ({nome})")
        partes.append(sgs(code).rename(nome))
    print("  Focus IPCA 12m")
    partes.append(focus_ipca_12m().rename("focus_ipca_12m"))
    for tab, var, cls, nome in SIDRA:
        print(f"  IBGE {tab} ({nome})")
        partes.append(sidra(tab, var, cls).rename(nome))
    df_fgv, arqs = fgv()
    print(f"  FGV Dados: {arqs}")
    df = pd.concat(partes + [df_fgv], axis=1, sort=True)
    df = df[df.index >= f"{INICIO}-01-01"]
    df.to_csv(CACHE, index_label="data")
    (RAIZ / "dados" / ".cache-ciclo-fontes.json").write_text(json.dumps(
        {"fgv_arquivos": arqs, "baixado_em": pd.Timestamp.now().isoformat(timespec="minutes")},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return df


if __name__ == "__main__":
    d = coletar(atualizar="--atualizar" in sys.argv)
    print(d.notna().sum().to_string())
    print("último mês com dado:\n" + d.apply(lambda c: c.last_valid_index()).astype(str).to_string())
