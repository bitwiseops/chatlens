"""Test del client Ollama senza rete: estrazione del JSON, retry ed errori espliciti."""

from __future__ import annotations

import httpx
import pytest

from chatlens import llm
from chatlens.llm import OllamaClient, OllamaError, _extract_json

CFG = {
    "lingua": "it",
    "ollama": {
        "host": "http://localhost:11434/",
        "chat_model": "modello-di-test",
        "embed_model": "embed-di-test",
        "temperature": 0.15,
        "timeout_s": 5,
        "max_retries": 3,
    },
}


class FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://localhost:11434/api/chat")
            raise httpx.HTTPStatusError(
                "errore", request=request, response=httpx.Response(self.status_code, request=request)
            )

    def json(self) -> dict:
        return self._payload


def chat_reply(content: str) -> FakeResponse:
    return FakeResponse({"message": {"content": content}})


@pytest.fixture
def calls(monkeypatch):
    """Sostituisce httpx.post e time.sleep: registra le chiamate, risponde da una coda."""
    state = {"posts": [], "queue": [], "sleeps": []}

    def fake_post(url, json, timeout):
        state["posts"].append({"url": url, "json": json, "timeout": timeout})
        item = state["queue"].pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: state["sleeps"].append(s))
    return state


# --------------------------- _extract_json ---------------------------

def test_extract_json_semplice():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_dentro_un_fence_markdown():
    assert _extract_json('```json\n{"temi": ["lavoro"]}\n```') == {"temi": ["lavoro"]}


def test_extract_json_con_testo_attorno():
    assert _extract_json('Ecco il risultato: {"a": 1} Spero sia utile.') == {"a": 1}


def test_extract_json_ripara_la_virgola_pendente():
    assert _extract_json('{"temi": ["a", "b",], "riassunto": "x",}') == {
        "temi": ["a", "b"],
        "riassunto": "x",
    }


def test_extract_json_ignora_le_graffe_dentro_le_stringhe():
    assert _extract_json('{"nota": "usa {così} e \\"così\\""}') == {"nota": 'usa {così} e "così"'}


def test_extract_json_array():
    assert _extract_json('[1, 2, 3]') == [1, 2, 3]


@pytest.mark.parametrize("testo", ["", "nessun json qui", '{"a": 1', "{non valido}"])
def test_extract_json_senza_json_valido_ritorna_none(testo):
    assert _extract_json(testo) is None


# --------------------------- OllamaClient ---------------------------

def test_chat_manda_modello_temperatura_e_messaggi(calls):
    calls["queue"].append(chat_reply("ciao"))
    client = OllamaClient(CFG)

    assert client.chat("domanda", system="sei un analista") == "ciao"

    post = calls["posts"][0]
    assert post["url"] == "http://localhost:11434/api/chat"  # host senza barra finale
    assert post["json"]["model"] == "modello-di-test"
    assert post["json"]["options"] == {"temperature": 0.15}
    assert post["json"]["stream"] is False
    assert post["json"]["messages"] == [
        {"role": "system", "content": "sei un analista"},
        {"role": "user", "content": "domanda"},
    ]


def test_chat_json_chiede_il_formato_json_e_lo_legge(calls):
    calls["queue"].append(chat_reply('{"temi": ["viaggi"]}'))
    client = OllamaClient(CFG)

    assert client.chat_json("domanda") == {"temi": ["viaggi"]}
    assert calls["posts"][0]["json"]["format"] == "json"


def test_chat_json_ritorna_il_fallback_se_la_risposta_non_e_json(calls):
    calls["queue"].append(chat_reply("Mi dispiace, non posso."))
    client = OllamaClient(CFG)

    assert client.chat_json("domanda", fallback={"temi": []}) == {"temi": []}


def test_server_spento_errore_esplicito_senza_ritentare(calls):
    calls["queue"].append(httpx.ConnectError("connessione rifiutata"))
    client = OllamaClient(CFG)

    with pytest.raises(OllamaError, match="ollama serve"):
        client.chat("domanda")
    assert len(calls["posts"]) == 1


def test_errore_temporaneo_ritenta_e_poi_riesce(calls):
    calls["queue"] += [FakeResponse({}, status=500), httpx.ReadTimeout("lento"), chat_reply("ok")]
    client = OllamaClient(CFG)

    assert client.chat("domanda") == "ok"
    assert len(calls["posts"]) == 3
    assert calls["sleeps"] == [1.5, 3.0]  # backoff lineare


def test_errore_persistente_fallisce_dopo_max_retries(calls):
    calls["queue"] += [FakeResponse({}, status=500)] * 3
    client = OllamaClient(CFG)

    with pytest.raises(OllamaError, match="dopo 3 tentativi"):
        client.chat("domanda")
    assert len(calls["posts"]) == 3
