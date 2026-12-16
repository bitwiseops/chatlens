"""Test degli strati semantici con un modello finto: finestre, map-reduce, fallback.

Nessuna chiamata a Ollama: il client è sostituito da un oggetto che registra i prompt e
risponde da una coda.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from chatlens import load_config
from chatlens.parse import parse_chat
from chatlens.sentiment import analyze_sentiment
from chatlens.summarize import summarize
from chatlens.windows import make_windows, render_transcript

FIXTURE = Path(__file__).parent / "fixtures" / "sample_chat.txt"


class FakeClient:
    """Sta al posto di OllamaClient: risponde dalla coda, o con il fallback se è vuota."""

    def __init__(self, replies: list | None = None):
        self.replies = list(replies or [])
        self.prompts: list[str] = []

    def chat_json(self, prompt, system=None, fallback=None):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else fallback


@pytest.fixture(scope="module")
def df():
    return parse_chat(FIXTURE)


@pytest.fixture
def cfg():
    """Config reale, con finestre giornaliere e senza pausa di raffreddamento."""
    c = copy.deepcopy(load_config())
    c["windows"]["mode"] = "daily"
    c["llm"]["cooldown_s"] = 0
    return c


# --------------------------- finestre ---------------------------

def test_finestre_giornaliere_una_per_giorno(df, cfg):
    windows = make_windows(df, cfg=cfg)
    assert [w.label for w in windows] == ["2024-01-12", "2024-01-13"]
    assert sum(len(w.df) for w in windows) == len(df)


def test_finestra_mensile_unica(df, cfg):
    windows = make_windows(df, mode="monthly", cfg=cfg)
    assert [w.label for w in windows] == ["2024-01"]


def test_modalita_sconosciuta(df, cfg):
    with pytest.raises(ValueError, match="sconosciuta"):
        make_windows(df, mode="annuale", cfg=cfg)


def test_trascrizione_nasconde_i_media_e_taglia_i_messaggi_lunghi(df, cfg):
    cfg["llm"]["max_chars_per_message"] = 5
    window = make_windows(df, mode="monthly", cfg=cfg)[0]
    lines = render_transcript(window, cfg).splitlines()

    assert len(lines) == len(df)
    assert lines[0] == "[2024-01-12 09:05] Flavio: Buong"
    assert any(line.endswith("[media]") for line in lines)


def test_trascrizione_troncata_tiene_testa_e_coda(df, cfg):
    cfg["llm"]["max_messages_per_window"] = 2
    window = make_windows(df, mode="monthly", cfg=cfg)[0]
    lines = render_transcript(window, cfg).splitlines()

    assert len(lines) == 3  # primo messaggio, segnaposto, ultimo messaggio
    assert lines[0].startswith("[2024-01-12 09:05]")
    assert lines[1] == "[…finestra troncata…]"
    assert lines[2].startswith("[2024-01-13 21:30]")


# --------------------------- temi (map-reduce) ---------------------------

def test_summarize_una_chiamata_per_finestra_piu_una_di_aggregazione(df, cfg):
    client = FakeClient([
        {"temi": ["saluti"], "riassunto": "Si salutano."},
        {"temi": ["buonanotte"], "riassunto": "Si danno la buonanotte."},
        {"temi_ricorrenti": [{"tema": "saluti"}], "panoramica": "Scambi brevi e cordiali."},
    ])

    result = summarize(df, client=client, cfg=cfg)

    assert len(client.prompts) == 3  # 2 map + 1 reduce
    assert [f["finestra"] for f in result["finestre"]] == ["2024-01-12", "2024-01-13"]
    assert result["finestre"][0]["temi"] == ["saluti"]
    assert result["aggregato"]["panoramica"] == "Scambi brevi e cordiali."
    assert result["modalita"] == "daily"


def test_summarize_ogni_prompt_di_map_contiene_solo_la_sua_finestra(df, cfg):
    client = FakeClient()
    summarize(df, client=client, cfg=cfg)

    primo, secondo = client.prompts[0], client.prompts[1]
    assert "Buongiorno!" in primo and "Buonanotte" not in primo
    assert "Buonanotte" in secondo and "Buongiorno!" not in secondo
    assert "<<TRANSCRIPT>>" not in primo and "<<PERIODO>>" not in primo


def test_summarize_il_reduce_riceve_i_riassunti_e_non_la_chat(df, cfg):
    client = FakeClient([
        {"temi": ["saluti"], "riassunto": "RIASSUNTO-UNO"},
        {"temi": [], "riassunto": "RIASSUNTO-DUE"},
    ])
    summarize(df, client=client, cfg=cfg)

    reduce_prompt = client.prompts[-1]
    assert "RIASSUNTO-UNO" in reduce_prompt and "RIASSUNTO-DUE" in reduce_prompt
    assert "Buongiorno!" not in reduce_prompt  # il testo della chat resta nelle finestre


def test_summarize_regge_risposte_non_valide_del_modello(df, cfg):
    client = FakeClient(["non un oggetto", {"riassunto": "Solo riassunto."}, ["lista"]])

    result = summarize(df, client=client, cfg=cfg)

    assert result["finestre"][0]["temi"] == [] and result["finestre"][0]["riassunto"] == ""
    assert result["finestre"][1] == {
        "finestra": "2024-01-13",
        "periodo": "2024-01-13 – 2024-01-13",
        "riassunto": "Solo riassunto.",
        "temi": [],
    }
    assert result["aggregato"] == {"temi_ricorrenti": [], "panoramica": ""}


# --------------------------- sentiment ---------------------------

def test_sentiment_una_riga_per_finestra_con_schema_fisso(df, cfg):
    client = FakeClient([
        {"valenza": 0.6, "toni": ["affettuoso", "scherzoso"], "reciprocita": 0.8,
         "iniziativa": "Flavio", "calore": 0.7, "tensione": 0.1, "nota": "Scambio sereno."},
    ])

    series = analyze_sentiment(df, client=client, cfg=cfg)

    assert list(series.columns) == [
        "finestra", "inizio", "fine", "n_messaggi",
        "valenza", "reciprocita", "calore", "tensione", "iniziativa", "toni", "nota",
    ]
    assert len(series) == 2
    assert series["n_messaggi"].sum() == len(df)

    first = series.iloc[0]
    assert first["valenza"] == 0.6
    assert first["toni"] == "affettuoso, scherzoso"  # la lista diventa testo per il CSV


def test_sentiment_campi_mancanti_o_risposta_non_valida_usano_i_valori_neutri(df, cfg):
    client = FakeClient([{"valenza": -0.4, "campo_inventato": 1}, "testo libero"])

    series = analyze_sentiment(df, client=client, cfg=cfg)

    parziale, non_valida = series.iloc[0], series.iloc[1]
    assert parziale["valenza"] == -0.4 and parziale["iniziativa"] == "n/d"
    assert "campo_inventato" not in series.columns
    assert non_valida["valenza"] == 0.0 and non_valida["toni"] == ""
