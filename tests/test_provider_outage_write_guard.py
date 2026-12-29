"""A provider outage must never overwrite a good index entry with an empty one.

#0619: five litellm-proxy connection-refused bursts in 14h. For every document
in flight the describe/enrichment call failed, the flow logged the degradation
— and then upserted chunks built from nothing over the previously enriched row.
54 docs were silently demoted to bare chunks while the run reported
`Completed()`.

The rule under test: never replace content with the ABSENCE of content because
the provider was down. A transient degradation (ConnectError, ReadTimeout, 5xx)
on an already-indexed document keeps the indexed version and defers the rewrite
to the degraded-ledger self-heal. Documents that were never indexed are still
written — a partial row beats no row — and permanent failures still overwrite,
because those say something true about the document.
"""

import json

import httpx
import pytest
from unittest.mock import MagicMock, patch

import flow_index_vault as fiv
from extractors import ExtractionResult, begin_degradation_capture, note_degradation
from lancedb_store import LanceDBStore


class _MockEmbed:
    def embed_texts(self, texts):
        return [[0.1] * 768 for _ in texts]

    def embed_query(self, q):
        return [0.1] * 768


class _GoodLLM:
    """Enriches normally."""

    def generate(self, prompt, max_tokens=512):
        return json.dumps({
            "summary": "Photo of bags left by the bins, reported as a theft risk.",
            "doc_type": ["image", "message"],
            "entities_people": [],
            "entities_places": [],
            "entities_orgs": [],
            "entities_dates": [],
            "topics": ["property", "theft", "security"],
            "keywords": ["bags", "bins"],
            "key_facts": ["Bags were left by the bins."],
            "suggested_tags": ["security"],
            "suggested_folder": "Properties/Security",
            "importance": 0.5,
        })


class _DownLLM:
    """The provider container is being recreated — the socket refuses/stalls."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def generate(self, prompt, max_tokens=512):
        raise self.exc


class _BrokenLLM:
    """Reachable, but its answer is unusable — permanent, says something real."""

    def generate(self, prompt, max_tokens=512):
        return json.dumps({"topics": ["whatever"]})  # no summary/doc_type


class _ReversedCorrectionLLM:
    """Returns a syntactically valid but source-contradicting correction."""

    def generate(self, prompt, max_tokens=512):
        from tests.test_enrichment import _complete_enrichment_json
        return _complete_enrichment_json(**(
            {
                "summary": "A critical correction: Shawn Brown, not Sean.",
                "doc_type": ["message"],
                "key_facts": ["Husband's name is Shawn Brown, not Sean."],
            }
        ))


@pytest.fixture
def runtime(tmp_path):
    logger_patch = patch("flow_index_vault.get_run_logger", return_value=MagicMock())
    logger_patch.start()
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    store = LanceDBStore(tmp_path / "index", "chunks")
    from llama_index.core.node_parser import SentenceSplitter

    fiv._RUNTIME.clear()
    fiv._RUNTIME.update({
        "store": store,
        "embed_provider": _MockEmbed(),
        "splitter": SentenceSplitter(chunk_size=512, chunk_overlap=20),
        "config": {
            "dedupe": {"enabled": False},
            "enrichment": {"max_input_chars": 4000},
            "pdf": {},
        },
    })
    yield docs_root, store
    logger_patch.stop()
    fiv._RUNTIME.clear()


def _write_doc(docs_root, rel: str, body: str) -> dict:
    path = docs_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return {
        "doc_id": "documents::002qy",
        "rel_path": rel,
        "abs_path": str(path),
        "mtime": path.stat().st_mtime,
        "size": path.stat().st_size,
        "ext": "md",
        "source_name": "documents",
    }


def _index(doc: dict, generator) -> None:
    fiv._RUNTIME["llm_generator"] = generator
    begin_degradation_capture()
    fiv.process_doc_task.fn(doc)


def _enable_postprocess() -> None:
    fiv._RUNTIME["config"]["enrichment"]["postprocess_enrichment"] = True


def _stored_row(store: LanceDBStore, doc_id: str) -> dict:
    rows = (
        store._vs.table.to_lance()
        .to_table(columns=["doc_id", "text", "metadata"])
        .to_pylist()
    )
    rows = [r for r in rows if r["doc_id"] == doc_id]
    assert rows, f"{doc_id} is not in the index"
    return rows[0]


def _stored_metadata(store: LanceDBStore, doc_id: str) -> dict:
    return _stored_row(store, doc_id)["metadata"]


@pytest.mark.parametrize("outage", [
    httpx.ConnectError("[Errno 111] Connection refused"),
    httpx.ReadTimeout("timed out"),
])
def test_transient_outage_keeps_the_enriched_row(runtime, outage):
    docs_root, store = runtime
    doc = _write_doc(docs_root, "quo-attachments/annie/theft.md", "Bags left by the bins.")

    _index(doc, _GoodLLM())
    good = _stored_metadata(store, doc["doc_id"])
    assert good["enr_summary"].startswith("Photo of bags")

    # Change enrichment input so the LLM is called again (#3050 input-hash cache).
    doc = _write_doc(
        docs_root,
        "quo-attachments/annie/theft.md",
        "Bags left by the bins. Neighbor reported overnight.",
    )
    _index(doc, _DownLLM(outage))

    after = _stored_metadata(store, doc["doc_id"])
    assert after["enr_summary"] == good["enr_summary"], (
        "a provider outage overwrote the enriched row with an empty one"
    )
    assert after["enr_topics"] == good["enr_topics"]


def test_explicit_correction_is_grounded_before_lancedb_write(runtime):
    """A reversed generated correction must not reach the stored metadata surface."""
    docs_root, store = runtime
    _enable_postprocess()
    doc = _write_doc(
        docs_root,
        "sor/task-2124.md",
        'Inbound: "Yes Sean Brown is my husband". Correcting husband name from "Shawn" to "Sean" Brown.',
    )

    _index(doc, _ReversedCorrectionLLM())

    stored = _stored_metadata(store, doc["doc_id"])
    expected = "Correction: Sean (not Shawn)."
    assert stored["enr_summary"] == expected
    assert json.loads(stored["enr_key_facts"]) == [expected]


def test_middle_correction_is_grounded_before_lancedb_write(runtime):
    """Grounding must inspect source text beyond the prompt's head/tail sample."""
    docs_root, store = runtime
    _enable_postprocess()
    doc = _write_doc(
        docs_root,
        "sor/task-2124-middle.md",
        "start " * 600
        + 'Correction: husband name from "Shawn" to "Sean". '
        + "end " * 600,
    )

    _index(doc, _ReversedCorrectionLLM())

    stored = _stored_metadata(store, doc["doc_id"])
    assert stored["enr_summary"] == "Correction: Sean (not Shawn)."


class _LatestCorrectionLLM:
    """Returns a summary that follows the document's latest correction."""

    def generate(self, prompt, max_tokens=512):
        from tests.test_enrichment import _complete_enrichment_json
        return _complete_enrichment_json(
            summary="The sender's name was corrected: it is Alan, not Allen.",
            doc_type=["message"],
            key_facts=["The sender's name is Alan, not Allen."],
        )


def test_superseded_correction_keeps_correct_summary_in_lancedb(runtime):
    """A later correction outranks an earlier one in the stored metadata (#1750)."""
    docs_root, store = runtime
    _enable_postprocess()
    doc = _write_doc(
        docs_root,
        "sor/task-superseded.md",
        'Inbound: "Yes it is Allen" - correcting name from "Alan" to "Allen".\n'
        "Sender clarified the name IS Alan, not Allen; our prior reply incorrectly "
        "corrected Alan\u2192Allen.\n"
        "CORRECTION: The correct name is Alan, NOT Allen.\n",
    )

    _index(doc, _LatestCorrectionLLM())

    stored = _stored_metadata(store, doc["doc_id"])
    assert stored["enr_summary"] == "The sender's name was corrected: it is Alan, not Allen."
    assert json.loads(stored["enr_key_facts"]) == ["The sender's name is Alan, not Allen."]


def test_transient_outage_is_counted_for_the_run_summary(runtime):
    docs_root, store = runtime
    doc = _write_doc(docs_root, "quo-attachments/annie/theft.md", "Bags left by the bins.")

    _index(doc, _GoodLLM())
    doc = _write_doc(
        docs_root,
        "quo-attachments/annie/theft.md",
        "Bags left by the bins. Neighbor reported overnight.",
    )
    _index(doc, _DownLLM(httpx.ConnectError("[Errno 111] Connection refused")))

    assert doc["doc_id"] in fiv._RUNTIME.get("provider_unavailable", set())


def test_transient_outage_on_any_provider_stage_keeps_the_row(runtime):
    """The guard is about transience, not about which provider failed:
    ocr_describe_failed must protect the row exactly like enrichment_failed."""
    docs_root, store = runtime
    doc = _write_doc(
        docs_root,
        "quo-attachments/annie/theft.md",
        "Bags left by the bins. A large pile of black bags sits by the gate.",
    )

    _index(doc, _GoodLLM())
    assert "large pile" in _stored_row(store, doc["doc_id"])["text"]

    def _degraded_extract(**kwargs):
        # Vision came back empty because the endpoint refused; only the caption
        # survives. Enrichment itself is healthy this time.
        note_degradation("ocr_describe_failed", transient=True)
        return ExtractionResult.from_text("Bags left by the bins.")

    with patch("flow_index_vault.extract_text", side_effect=_degraded_extract):
        _index(doc, _GoodLLM())

    assert "large pile" in _stored_row(store, doc["doc_id"])["text"], (
        "an OCR/vision outage truncated the indexed content"
    )


def test_ocr_page_cut_at_the_output_cap_keeps_the_row(runtime, monkeypatch):
    """#4816: an OCR model that loops on a page answers HTTP 200 with
    finish_reason=length. That text must not replace the page already indexed."""
    import pymupdf

    from providers.ocr.litellm_ocr import LiteLLMOCR

    docs_root, store = runtime
    doc = _write_doc(docs_root, "forms/w4.pdf", "")
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(doc["abs_path"])
    doc["ext"] = "pdf"
    answer = {}
    monkeypatch.setattr(
        "providers.fallback.litellm_fallback.httpx.post",
        lambda url, **kwargs: httpx.Response(
            200, json={"choices": [answer]}, request=httpx.Request("POST", url)
        ),
    )
    fiv._RUNTIME["ocr_provider"] = LiteLLMOCR(
        "http://lite/v1", "ocr", "vision", api_key="k"
    )

    answer.update(finish_reason="stop",
                  message={"content": "Withholding certificate, signed page."})
    _index(doc, _GoodLLM())
    assert "signed page" in _stored_row(store, doc["doc_id"])["text"]

    answer.update(finish_reason="length",
                  message={"content": "Withholding certificate" + " ." * 4000})
    _index(doc, _GoodLLM())

    stored = _stored_row(store, doc["doc_id"])["text"]
    assert "signed page" in stored
    assert ". . . ." not in stored


def test_first_index_still_writes_during_an_outage(runtime):
    """Nothing to protect: a partial row beats no row, and the degraded ledger
    re-processes it on a later run."""
    docs_root, store = runtime
    doc = _write_doc(docs_root, "quo-attachments/annie/theft.md", "Bags left by the bins.")

    _index(doc, _DownLLM(httpx.ConnectError("[Errno 111] Connection refused")))

    stored = _stored_metadata(store, doc["doc_id"])
    assert stored["enr_summary"] == ""


def test_contract_failure_preserves_the_existing_enriched_row(runtime):
    """Malformed enrichment cannot replace consumer-visible good metadata."""
    docs_root, store = runtime
    doc = _write_doc(docs_root, "quo-attachments/annie/theft.md", "Bags left by the bins.")

    _index(doc, _GoodLLM())
    # Enrichment input must change so #3050's hash cache does not skip the LLM.
    doc = _write_doc(
        docs_root,
        "quo-attachments/annie/theft.md",
        "Bags left by the bins. Updated description for permanent failure path.",
    )
    _index(doc, _BrokenLLM())

    assert _stored_metadata(store, doc["doc_id"])["enr_summary"].startswith(
        "Photo of bags"
    )
