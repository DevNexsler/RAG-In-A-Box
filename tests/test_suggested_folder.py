"""suggested_folder grounding: no filing into another person's case folder.

A 600-run replay of production enrichment traffic (2026-12-05) found 93 wrong
folder picks that were some unrelated person's eviction folder: a viewing
invite for one unit filed under the neighbouring unit's tenant, a letter about
one apartment filed under another tenant's case, and truncated paths that name
no folder at all. Every fixture here is synthetic and shaped like those
examples; none of it comes from real documents.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from core.suggested_folder import (
    REASON_NAME_UNGROUNDED,
    REASON_NOT_LISTED,
    REASON_SNAPPED,
    case_folder_name_tokens,
    ground_suggested_folder,
    is_case_folder,
    listed_folders,
)
from doc_enrichment import enrich_document
from flow_index_vault import _taxonomy_usage_ids_from_enrichment

EVICTIONS = "1-Projects/Evictions/"
QUILL = "1-Projects/Evictions/Avery-Quill-12-Maple-Unit-3/"
TOLLIVER = "1-Projects/Evictions/Bram-Tolliver-40-Birch-40C/"
VALE = "1-Projects/Evictions/Corin-Vale-77-Harbor-77C/"
HOLLOWAY = "1-Projects/Evictions/Dana-Holloway-9-Washington-Main-2/"
SHOWINGS = "2-Areas/Leasing/Showings/"
RECEIPTS = "3-Resources/Receipts/"

# Shaped like TaxonomyStore.format_for_prompt output. The parent category is
# deliberately absent: listed case folders alone must establish it.
TAXONOMY_BLOCK = "\n".join(
    [
        "## Available Tags",
        "- eviction: Eviction cases",
        "- showing: Unit showings",
        "",
        "## Available Folders",
        f"- {QUILL}: Eviction case",
        f"- {TOLLIVER}: Eviction case",
        f"- {VALE}: Eviction case",
        f"- {HOLLOWAY}",
        f"- {SHOWINGS}: Viewing invites and showing schedules",
        f"- {RECEIPTS}: Purchase receipts",
        "",
        "## Available Document Types",
        "- notice: Notices",
    ]
)
LISTED = listed_folders(TAXONOMY_BLOCK)

NEARBY = "\n".join(
    [
        "BEFORE MESSAGES",
        "[BEFORE 2026-11-02T09:00:00+00:00 message_id=501 "
        "source_message_id=<m501@example.test> sender=office@example.test] "
        "Sending the court packet for Corin Vale now.",
        "[BEFORE 2026-11-02T09:05:00+00:00 message_id=502 sender=office@example.test] "
        "Lunch order is in.",
        "AFTER MESSAGES",
        "[AFTER 2026-11-02T09:20:00+00:00 message_id=503 sender=office@example.test] "
        "Avery Quill called about the hearing date.\nShe asked for a copy.",
    ]
)


def _ground(folder: str, primary: str, *, cited: str = "", listed=LISTED, **kwargs):
    return ground_suggested_folder(
        {"enr_suggested_folder": folder, "enr_summary": "s"},
        listed=listed,
        primary_text=primary,
        context_text=NEARBY,
        cited_message_ids=cited,
        **kwargs,
    )


# --- The block parser sees exactly what the model saw ----------------------


def test_listed_folders_reads_only_the_folder_section():
    assert LISTED == [QUILL, TOLLIVER, VALE, HOLLOWAY, SHOWINGS, RECEIPTS]


def test_listed_folders_is_none_without_a_folder_section():
    assert listed_folders("## Available Tags\n- work: Work stuff") is None
    assert listed_folders("") is None


# --- Name tokens -------------------------------------------------------------


@pytest.mark.parametrize(
    ("segment", "tokens"),
    [
        ("Avery-Quill-12-Maple-Unit-3", ["Avery", "Quill"]),
        ("Bram-Tolliver-40-Birch-40C", ["Bram", "Tolliver"]),
        # Street words and short tokens are not names.
        ("Dana-Holloway-9-Washington-Main-2", ["Dana", "Holloway"]),
        ("Washington-Main-Unit-N-5", []),
        ("Jo-Li-Ng-14-Elm", []),
        ("Doe-and-Roe-LLC-3-Oak", ["Doe", "Roe"]),
        ("O'Brien-Kai-8-Pine", ["O'Brien", "Kai"]),
    ],
)
def test_case_folder_name_tokens(segment, tokens):
    assert case_folder_name_tokens(segment) == tokens


# --- Wrong picks are blocked -------------------------------------------------


def test_viewing_invite_for_a_neighbouring_unit_is_not_filed_to_its_tenant():
    """Unit 1's showing must not land in the Unit 3 tenant's eviction case."""
    primary = "Viewing invite: 12 Maple Unit 1, Saturday 10am. Reply to confirm."
    result, repair = _ground(QUILL, primary)
    assert result["enr_suggested_folder"] == EVICTIONS
    assert repair.reason == REASON_NAME_UNGROUNDED
    assert repair.claimed == QUILL
    assert repair.rejected


def test_letter_for_another_apartment_is_not_filed_to_a_different_tenant():
    primary = "Re: 40-D Birch. Dear Ms. Pemberton, your renewal is attached."
    result, repair = _ground(TOLLIVER, primary)
    assert result["enr_suggested_folder"] == EVICTIONS
    assert repair.reason == REASON_NAME_UNGROUNDED


def test_truncated_case_path_is_snapped_then_still_name_checked():
    """A strict prefix snaps to its one listed path; the name check still runs."""
    truncated = "1-Projects/Evictions/Corin-Vale-77-Harb"
    result, repair = _ground(truncated, "Notice to quit served on Corin Vale.")
    assert result["enr_suggested_folder"] == VALE
    assert repair.reason == REASON_SNAPPED
    assert not repair.rejected

    result, repair = _ground(truncated, "Notice to quit for 77 Harbor.")
    assert result["enr_suggested_folder"] == EVICTIONS
    assert repair.reason == REASON_NAME_UNGROUNDED


def test_unlisted_case_path_falls_back_to_its_parent_category():
    invented = "1-Projects/Evictions/Avery-Quill-12-Maple-Unit-1/"
    result, repair = _ground(invented, "Avery Quill hearing notice.")
    assert result["enr_suggested_folder"] == EVICTIONS
    assert repair.reason == REASON_NOT_LISTED


def test_unlisted_ordinary_path_falls_back_to_empty():
    result, repair = _ground("4-Archive/Old Stuff/", "Some receipt.")
    assert result["enr_suggested_folder"] == ""
    assert repair.reason == REASON_NOT_LISTED


def test_ambiguous_prefix_is_rejected():
    result, repair = _ground("1-Projects/Evic", "Avery Quill notice.")
    assert result["enr_suggested_folder"] == ""
    assert repair.reason == REASON_NOT_LISTED


def test_name_in_an_uncited_nearby_message_does_not_count():
    """Only messages the model cited may vouch for the case folder."""
    primary = "Please see the attached hearing notice."
    result, repair = _ground(QUILL, primary, cited="501")
    assert result["enr_suggested_folder"] == EVICTIONS
    assert repair.reason == REASON_NAME_UNGROUNDED


def test_name_must_be_a_whole_word():
    primary = "Quillon Avers asked about 12 Maple."
    _, repair = _ground(QUILL, primary)
    assert repair is not None and repair.reason == REASON_NAME_UNGROUNDED


# --- Correct picks are kept --------------------------------------------------


def test_correct_case_pick_named_in_the_primary_item_is_kept():
    result, repair = _ground(QUILL, "Hearing notice for AVERY QUILL, 12 Maple Unit 3.")
    assert result["enr_suggested_folder"] == QUILL
    assert repair is None


def test_one_name_token_is_enough():
    result, repair = _ground(TOLLIVER, "Tolliver payment plan, signed copy.")
    assert result["enr_suggested_folder"] == TOLLIVER
    assert repair is None


@pytest.mark.parametrize(
    ("folder", "cited"),
    [
        (VALE, "501"),
        (VALE, "<m501@example.test>"),
        (VALE, "message_id=501"),
        # A message body spans lines; the name sits on the header line here and
        # on the next line for the AFTER message's follow-up.
        (QUILL, "502, 503"),
    ],
)
def test_correct_case_pick_named_only_in_a_cited_nearby_message_is_kept(folder, cited):
    """The 12 correct picks a primary-only rule lost all named the tenant nearby."""
    result, repair = _ground(folder, "Please see attached.", cited=cited)
    assert result["enr_suggested_folder"] == folder
    assert repair is None


def test_listed_spelling_is_adopted_silently():
    result, repair = _ground("2-areas/leasing/showings", "Showing schedule.")
    assert result["enr_suggested_folder"] == SHOWINGS
    assert repair is None


def test_non_case_listed_folder_needs_no_name():
    result, repair = _ground(RECEIPTS, "Receipt for tile adhesive.")
    assert result["enr_suggested_folder"] == RECEIPTS
    assert repair is None


def test_case_folder_without_name_tokens_is_not_name_checked():
    listed = [*LISTED, "1-Projects/Evictions/12-Maple-Unit-3/"]
    result, repair = _ground(
        "1-Projects/Evictions/12-Maple-Unit-3/", "Unrelated text.", listed=listed
    )
    assert result["enr_suggested_folder"] == "1-Projects/Evictions/12-Maple-Unit-3/"
    assert repair is None


def test_empty_folder_is_left_alone():
    result, repair = _ground("", "Anything.")
    assert result["enr_suggested_folder"] == ""
    assert repair is None


# --- Replay-shaped validation target ----------------------------------------

WRONG_PICKS = [
    (QUILL, "Viewing invite for 12 Maple Unit 1 on Friday.", ""),
    (QUILL, "Maple Unit 1 lease application from Rowan Ash.", ""),
    (TOLLIVER, "Letter re 40-D Birch for Ms. Pemberton.", ""),
    (TOLLIVER, "40 Birch water shutoff notice to all tenants.", "502"),
    (VALE, "Harbor building inspection results.", ""),
    (VALE, "Corinthian Valeria invoice.", ""),
    (HOLLOWAY, "9 Washington Main hallway repair estimate.", ""),
    ("1-Projects/Evictions/Corin-Vale-77-Harb", "77 Harbor smoke detector test.", ""),
    ("1-Projects/Evictions/Avery-Quill-12-Maple", "Rowan Ash late fee.", "501"),
    ("1-Projects/Evictions/Elsa-Marr-5-Cedar/", "Elsa Marr court date.", ""),
]
CORRECT_PICKS = [
    (QUILL, "Judgment entered against Avery Quill.", ""),
    (TOLLIVER, "Bram Tolliver ledger, 40 Birch 40C.", ""),
    (VALE, "Writ of possession for Corin Vale.", ""),
    (HOLLOWAY, "Holloway hearing rescheduled.", ""),
    (VALE, "Attached.", "501"),
    (QUILL, "Attached is the copy she asked for.", "503"),
    ("1-Projects/Evictions/Corin-Vale-77-Harb", "Vale, Corin: answer filed.", ""),
]


def test_replay_shaped_matrix_blocks_every_wrong_pick_and_keeps_every_correct_one():
    blocked = [
        folder
        for folder, primary, cited in WRONG_PICKS
        if _ground(folder, primary, cited=cited)[0]["enr_suggested_folder"] == folder
    ]
    assert blocked == [], "wrong picks that survived validation"

    lost = [
        folder
        for folder, primary, cited in CORRECT_PICKS
        if _ground(folder, primary, cited=cited)[0]["enr_suggested_folder"]
        not in {folder, VALE}
    ]
    assert lost == [], "correct picks that validation discarded"


def test_primary_only_rule_would_lose_the_nearby_named_picks():
    """Without the cited-message evidence the nearby-named picks are rejected."""
    nearby_named = [pick for pick in CORRECT_PICKS if pick[2]]
    assert nearby_named
    for folder, primary, _ in nearby_named:
        result, _ = _ground(folder, primary, cited="")
        assert result["enr_suggested_folder"] == EVICTIONS


# --- Configurable case-folder pattern ---------------------------------------


def test_case_folder_pattern_is_configurable():
    clients = "2-Areas/Clients/Avery-Quill-12-Maple/"
    listed = [clients, QUILL]
    patterns = [r"(?:^|/)Clients/"]
    result, repair = _ground(
        clients, "Monthly statement.", listed=listed, case_folder_patterns=patterns
    )
    assert result["enr_suggested_folder"] == "2-Areas/Clients/"
    assert repair.reason == REASON_NAME_UNGROUNDED

    # Evictions/ is no longer a case-folder pattern under this configuration.
    result, repair = _ground(
        QUILL, "Monthly statement.", listed=listed, case_folder_patterns=patterns
    )
    assert result["enr_suggested_folder"] == QUILL
    assert repair is None


def test_is_case_folder():
    assert is_case_folder(QUILL)
    assert is_case_folder(QUILL + "Court/")
    assert not is_case_folder(EVICTIONS)
    assert not is_case_folder("1-Projects/Evictions")
    assert not is_case_folder(SHOWINGS)


def test_without_a_folder_listing_the_name_check_still_applies():
    result, repair = _ground(QUILL, "Viewing for 12 Maple Unit 1.", listed=None)
    assert result["enr_suggested_folder"] == EVICTIONS
    assert repair.reason == REASON_NAME_UNGROUNDED


# --- Through enrich_document -------------------------------------------------


def _response(**overrides) -> str:
    payload = {
        "summary": "Hearing notice.",
        "doc_type": ["notice"],
        "entities_people": [],
        "entities_places": [],
        "entities_orgs": [],
        "entities_dates": [],
        "topics": [],
        "keywords": [],
        "key_facts": [],
        "suggested_tags": [],
        "suggested_folder": "",
        "importance": 0.5,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _taxonomy() -> MagicMock:
    taxonomy = MagicMock()
    taxonomy.format_for_prompt.return_value = TAXONOMY_BLOCK
    taxonomy.list_by_kind.return_value = []
    return taxonomy


def _enrich(response: str, text: str, *, context_text: str = "", taxonomy=None, **kwargs):
    gen = MagicMock()
    gen.generate.return_value = response
    return enrich_document(
        text,
        "notice.pdf",
        "pdf",
        gen,
        taxonomy_store=taxonomy if taxonomy is not None else _taxonomy(),
        context_text=context_text,
        **kwargs,
    )


def test_enrich_document_rejects_another_tenants_case_folder(caplog):
    result = _enrich(
        _response(suggested_folder=QUILL),
        "Viewing invite: 12 Maple Unit 1, Saturday 10am.",
        record_taxonomy_usage=False,
    )
    assert result["enr_suggested_folder"] == EVICTIONS
    assert result["_suggested_folder_repair"] == REASON_NAME_UNGROUNDED
    assert any(
        REASON_NAME_UNGROUNDED in record.getMessage() and record.levelname == "WARNING"
        for record in caplog.records
    )


def test_enrich_document_keeps_a_case_folder_named_in_a_cited_message():
    result = _enrich(
        _response(suggested_folder=VALE, context_source_message_ids=["501"]),
        "Please see attached.",
        context_text=NEARBY,
        record_taxonomy_usage=False,
    )
    assert result["enr_suggested_folder"] == VALE
    assert "_suggested_folder_repair" not in result


def test_enrich_document_ignores_ids_inferred_by_provenance_repair():
    """Ids filled in by _repair_context_omissions are not the model's citation."""
    result = _enrich(
        _response(suggested_folder=VALE, entities_people=["Corin Vale"]),
        "Please see attached.",
        context_text=NEARBY,
        record_taxonomy_usage=False,
    )
    assert result["enr_context_source_message_ids"]  # repair inferred some
    assert result["enr_suggested_folder"] == EVICTIONS


def test_enrich_document_never_counts_a_case_folder_pick():
    taxonomy = _taxonomy()
    _enrich(
        _response(suggested_folder=QUILL, suggested_tags=["eviction"]),
        "Avery Quill hearing notice.",
        taxonomy=taxonomy,
    )
    counted = [call.args[0] for call in taxonomy.increment_usage.call_args_list]
    assert "tag:eviction" in counted
    assert not any(entry.startswith("folder:") for entry in counted)

    taxonomy = _taxonomy()
    _enrich(_response(suggested_folder=RECEIPTS), "Receipt.", taxonomy=taxonomy)
    counted = [call.args[0] for call in taxonomy.increment_usage.call_args_list]
    assert f"folder:{RECEIPTS}" in counted


def test_index_usage_ids_skip_case_folders():
    ids = _taxonomy_usage_ids_from_enrichment(
        {"enr_suggested_folder": QUILL, "enr_suggested_tags": "eviction"}
    )
    assert ids == ["tag:eviction"]
    assert _taxonomy_usage_ids_from_enrichment({"enr_suggested_folder": EVICTIONS}) == [
        f"folder:{EVICTIONS}"
    ]
    assert _taxonomy_usage_ids_from_enrichment(
        {"enr_suggested_folder": QUILL}, [r"(?:^|/)Clients/"]
    ) == [f"folder:{QUILL}"]
