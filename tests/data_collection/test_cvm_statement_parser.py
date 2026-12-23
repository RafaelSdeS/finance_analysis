"""Offline check of cvm/statements._parse_statement_year on synthetic CVM rows.

CVM's account codes mean different things in the corporate and bank layouts, so the
parser has to read the description too; these rows cover both.
"""

import pandas as pd
import pytest

from src.data_collection.cvm import http, statements

CORP, BANK = "11.111.111/0001-11", "22.222.222/0001-22"


def _row(cnpj, code, desc, value, *, ini="2025-04-01", ordem="ÚLTIMO", escala="MIL"):
    return {"CNPJ_CIA": cnpj, "CD_CONTA": code, "DS_CONTA": desc, "VL_CONTA": str(value),
            "ORDEM_EXERC": ordem, "ESCALA_MOEDA": escala, "DT_REFER": "2025-06-30",
            "DT_INI_EXERC": ini, "DT_FIM_EXERC": "2025-06-30"}


FILES = {
    "itr_cia_aberta_DRE_con_2025.csv": [
        _row(CORP, "3.01", "Receita de Venda de Bens e/ou Serviços", 100),
        _row(CORP, "3.01", "Receita de Venda de Bens e/ou Serviços", 190, ini="2025-01-01"),  # YTD
        _row(CORP, "3.01", "Receita de Venda de Bens e/ou Serviços", 80, ordem="PENÚLTIMO"),
        _row(CORP, "3.05", "Resultado Antes do Resultado Financeiro e dos Tributos", 30),
        _row(CORP, "3.11", "Lucro/Prejuízo Consolidado do Período", 20),
        _row(BANK, "3.05", "Resultado antes dos Tributos sobre o Lucro", 70),  # pre-tax, not EBIT
        _row(BANK, "3.09", "Lucro ou Prejuízo Antes das Participações no Período", 60),
        _row(BANK, "3.13", "Lucro/Prejuízo Consolidado do Período", 50),
    ],
    "itr_cia_aberta_DRE_ind_2025.csv": [
        _row(CORP, "3.01", "Receita de Venda de Bens e/ou Serviços", 7),  # parent-only
    ],
    "itr_cia_aberta_BPP_con_2025.csv": [
        _row(CORP, "2.03", "Patrimônio Líquido Consolidado", 500_000, escala="UNIDADE"),
        _row(BANK, "2.03", "Provisões", 999),
        _row(BANK, "2.07", "Patrimônio Líquido Consolidado", 400),
    ],
}


@pytest.fixture
def parsed(monkeypatch):
    monkeypatch.setattr(http, "fetch_zip", lambda doc, year: object())
    monkeypatch.setattr(http, "read_csv", lambda zf, name: FILES.get(name, []))
    df = statements._parse_statement_year("ITR", 2025)
    assert set(df["report_type"]) == {"ITR"} and set(df["reference_date"]) == {pd.Timestamp("2025-06-30")}
    return df.set_index(["cnpj", "col"])["value"].to_dict()


def test_corporate_layout(parsed):
    corp = {col: v for (cnpj, col), v in parsed.items() if cnpj == "11111111000111"}
    # quarter row over YTD, current over prior year, consolidated over parent-only;
    # equity filed in single reais comes out in thousands like everything else
    assert corp == {"net_revenue": 100, "ebit": 30, "net_income": 20, "equity": 500}


def test_bank_layout(parsed):
    bank = {col: v for (cnpj, col), v in parsed.items() if cnpj == "22222222000122"}
    # no EBIT (3.05 is pre-tax for banks), last income line wins, equity at 2.07 not 2.03
    assert bank == {"net_income": 50, "equity": 400}


def test_unpublished_year_is_none(monkeypatch):
    monkeypatch.setattr(http, "fetch_zip", lambda doc, year: None)
    assert statements._parse_statement_year("ITR", 2025) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
