"""Context provenance: context_* names and addresses must come from a nearby message.

The extraction prompt carries the taxonomy's folder list, and case folders are
named after tenants and their addresses. On real traffic the model cited a
folder as if it were a nearby message (2026-12-05 replay, failure mode 2). All
names, addresses and messages here are synthetic.
"""

import json
from unittest.mock import MagicMock

from doc_enrichment import _context_messages, _place_tokens, enrich_document
from tests.test_enrichment import _complete_enrichment_json

# A case folder names a tenant and an address, so a folder list is a roster.
TAXONOMY_BLOCK = (
    "## Available Folders\n"
    "- Evictions/Quill-Marta-48-N-Elm-Unit-2/: eviction case\n"
    "- Evictions/Barrow-Owen-9-Lark-Rd-Unit-B/: eviction case\n"
    "- Reports/Rent-Roll-2024-Q1/: quarterly rent roll\n"
    "\n"
    "## Available Tags\n"
    "- property-photo: photos of properties\n"
)

PHOTO_TEXT = "Photo of a front door with a brass number plate."

# The only nearby message names a building number and a unit, but no person.
BARE_UNIT_CONTEXT = (
    "BEFORE MESSAGES\n"
    "[BEFORE 2026-11-30T10:00:00+00:00 message_id=901 source_message_id=m-901 "
    "sender=Front Desk] 48 # 5"
)

CONTEXT_FIELDS = (
    "enr_context_entities_people",
    "enr_context_entities_places",
    "enr_context_entities_orgs",
    "enr_context_entities_dates",
    "enr_context_topics",
    "enr_context_key_facts",
    "enr_context_relationship",
    "enr_context_confidence",
    "enr_context_source_message_ids",
    "enr_context_warning",
)


class _Taxonomy:
    """The two taxonomy methods enrichment calls, rendering a fixed block."""

    def __init__(self, block: str = TAXONOMY_BLOCK):
        self.block = block

    def format_for_prompt(self, **_kwargs) -> str:
        return self.block

    def list_by_kind(self, *_args, **_kwargs) -> list:
        return []


def _enrich(response: dict, *, text: str = PHOTO_TEXT, context_text: str = "",
            taxonomy: _Taxonomy | None = None, title: str = "photo.jpg") -> dict:
    gen = MagicMock()
    gen.generate.return_value = _complete_enrichment_json(**response)
    return enrich_document(
        text,
        title,
        "img",
        gen,
        context_text=context_text,
        taxonomy_store=taxonomy or _Taxonomy(),
        record_taxonomy_usage=False,
    )


def _facts(value: str) -> list[str]:
    return json.loads(value) if value else []


def _stored_text(result: dict, fields) -> str:
    return " ".join(result.get(field, "") for field in fields)


class TestFolderOnlyNames:
    def test_name_only_in_folder_list_is_dropped_from_every_context_field(self):
        response = {
            "summary": "Photo of a front door.",
            "doc_type": ["image"],
            "entities_people": ["Marta Quill"],
            "key_facts": [
                "Photo shows a front door with a brass number plate.",
                "This is the front door of Marta Quill's unit.",
            ],
            "context_entities_people": ["Marta Quill"],
            "context_entities_places": ["48 N Elm St Unit 2"],
            "context_key_facts": [
                "The property at 48 N Elm St is associated with tenant Marta Quill."
            ],
            "context_relationship": "The nearby message gives the unit of the photo.",
            "context_confidence": "medium",
            "context_source_message_ids": ["m-901"],
        }

        result = _enrich(response, context_text=BARE_UNIT_CONTEXT)

        assert _facts(result["enr_key_facts"]) == [
            "Photo shows a front door with a brass number plate."
        ]
        assert result["enr_context_entities_people"] == ""
        assert result["enr_context_entities_places"] == ""
        assert _facts(result["enr_context_key_facts"]) == []
        # Nothing the context claims survived, so neither does the claim of a link.
        assert result["enr_context_confidence"] == ""
        assert result["enr_context_relationship"] == ""
        assert result["enr_context_source_message_ids"] == ""
        assert "Provenance check dropped" in result["enr_context_warning"]
        # The note says what was dropped without repeating it.
        stored = _stored_text(result, (*CONTEXT_FIELDS, "enr_key_facts")).lower()
        assert "quill" not in stored and "marta" not in stored

    def test_wrong_unit_from_folder_is_dropped_and_the_cited_unit_kept(self):
        response = {
            "summary": "Photo of a front door.",
            "doc_type": ["image"],
            "context_entities_places": ["48 N Elm St Unit 2", "Unit 5"],
            "context_key_facts": [
                "The photo is of Unit 5.",
                "The photo is of Unit 2 at 48 N Elm St.",
            ],
            "context_relationship": "The nearby message gives the unit of the photo.",
            "context_confidence": "medium",
            "context_source_message_ids": ["m-901"],
        }

        result = _enrich(response, context_text=BARE_UNIT_CONTEXT)

        assert result["enr_context_entities_places"] == "Unit 5"
        assert _facts(result["enr_context_key_facts"]) == ["The photo is of Unit 5."]
        assert result["enr_context_confidence"] == "medium"
        assert result["enr_context_source_message_ids"] == "m-901"
        assert (
            "(1 from context_entities_places, 1 from context_key_facts)"
            in result["enr_context_warning"]
        )

    def test_name_assembled_from_two_people_is_dropped(self):
        """A first name from one person and a surname from another is nobody."""
        context_text = (
            "[BEFORE source_message_id=m-1] Marta Quill and Owen Barrow "
            "both signed the move-out checklist."
        )
        response = {
            "summary": "Move-out checklist photo.",
            "doc_type": ["image"],
            "context_entities_people": ["Marta Quill", "Marta Barrow", "Owen Barrow"],
            "context_confidence": "high",
            "context_relationship": "The message names who signed.",
            "context_source_message_ids": ["m-1"],
        }

        result = _enrich(response, context_text=context_text)

        assert result["enr_context_entities_people"] == "Marta Quill, Owen Barrow"

    def test_folder_name_that_is_not_a_person_is_left_alone(self):
        # "Rent-Roll-2024-Q1" is a report folder, not a tenant case.
        response = {
            "summary": "Rent roll.",
            "doc_type": ["report"],
            "key_facts": ["Rent Roll totals were reconciled for the quarter."],
        }

        result = _enrich(response, text="Quarterly totals were reconciled.")

        assert _facts(result["enr_key_facts"]) == [
            "Rent Roll totals were reconciled for the quarter."
        ]


class TestSourcedNamesAreKept:
    def test_name_in_a_cited_nearby_message_is_kept(self):
        context_text = (
            "BEFORE MESSAGES\n"
            "[BEFORE 2026-11-30T10:00:00+00:00 message_id=902 source_message_id=m-902 "
            "sender=Front Desk] QUILL, MARTA dropped off the keys for unit #5."
        )
        response = {
            "summary": "Photo of a key tag.",
            "doc_type": ["image"],
            "key_facts": ["Marta Quill returned the keys."],
            "context_entities_people": ["Marta Quill"],
            "context_entities_places": ["Unit 5"],
            "context_key_facts": ["Marta Quill returned the keys for Unit 5."],
            "context_relationship": "The message says whose keys are in the photo.",
            "context_confidence": "high",
            "context_source_message_ids": ["m-902"],
        }

        result = _enrich(response, text="Photo of a key tag.", context_text=context_text)

        assert result["enr_context_entities_people"] == "Marta Quill"
        assert result["enr_context_entities_places"] == "Unit 5"
        assert _facts(result["enr_context_key_facts"]) == [
            "Marta Quill returned the keys for Unit 5."
        ]
        assert _facts(result["enr_key_facts"]) == ["Marta Quill returned the keys."]
        assert result["enr_context_confidence"] == "high"
        assert result["enr_context_source_message_ids"] == "m-902"
        assert result["enr_context_warning"] == ""

    def test_message_sender_counts_as_the_message(self):
        context_text = (
            "[AFTER source_message_id=m-7 sender=Owen Barrow] Here is the leak."
        )
        response = {
            "summary": "Photo of a ceiling stain.",
            "doc_type": ["image"],
            "context_entities_people": ["Owen Barrow"],
            "context_key_facts": ["Owen Barrow reported the leak."],
            "context_confidence": "high",
            "context_relationship": "Sent right after the photo.",
            "context_source_message_ids": ["m-7"],
        }

        result = _enrich(response, text="Ceiling stain.", context_text=context_text)

        assert result["enr_context_entities_people"] == "Owen Barrow"
        assert _facts(result["enr_context_key_facts"]) == ["Owen Barrow reported the leak."]

    def test_invalid_citations_fall_back_to_any_nearby_message(self):
        context_text = (
            "[BEFORE source_message_id=m-1] Lunch at noon?\n"
            "[AFTER source_message_id=m-2] That stairwell photo is 12 Oak Ave, "
            "Owen Barrow's building."
        )
        response = {
            "summary": "Photo of a stairwell.",
            "doc_type": ["image"],
            "context_entities_people": ["Owen Barrow"],
            "context_entities_places": ["12 Oak Avenue"],
            "context_confidence": "medium",
            "context_relationship": "The next message names the building.",
            "context_source_message_ids": ["m-does-not-exist"],
        }

        result = _enrich(response, text="Stairwell.", context_text=context_text)

        assert result["enr_context_entities_people"] == "Owen Barrow"
        assert result["enr_context_entities_places"] == "12 Oak Avenue"
        assert result["enr_context_source_message_ids"] == "m-does-not-exist"

    def test_value_found_only_in_an_uncited_message_is_kept_and_cited(self):
        context_text = (
            "[BEFORE source_message_id=m-1] The stairwell photos are next.\n"
            "[AFTER source_message_id=m-2] Owen Barrow took them."
        )
        response = {
            "summary": "Photo of a stairwell.",
            "doc_type": ["image"],
            "context_entities_people": ["Owen Barrow"],
            "context_confidence": "medium",
            "context_relationship": "Nearby messages describe the photos.",
            "context_source_message_ids": ["m-1"],
        }

        result = _enrich(response, text="Stairwell.", context_text=context_text)

        assert result["enr_context_entities_people"] == "Owen Barrow"
        assert result["enr_context_source_message_ids"] == "m-1, m-2"

    def test_name_in_the_primary_text_is_kept(self):
        text = "Lease addendum signed by Marta Quill for 48 N Elm Street, Unit 2."
        context_text = "[BEFORE source_message_id=m-1] addendum for unit 2 attached"
        response = {
            "summary": "Signed lease addendum.",
            "doc_type": ["lease"],
            "entities_people": ["Marta Quill"],
            "key_facts": ["Marta Quill signed the lease addendum for 48 N Elm St."],
            "context_key_facts": [
                "The nearby message sends Marta Quill's addendum for Unit 2 at 48 N Elm St."
            ],
            "context_confidence": "high",
            "context_relationship": "The message attaches this addendum.",
            "context_source_message_ids": ["m-1"],
        }

        result = _enrich(response, text=text, context_text=context_text)

        assert _facts(result["enr_key_facts"]) == [
            "Marta Quill signed the lease addendum for 48 N Elm St."
        ]
        assert _facts(result["enr_context_key_facts"]) == [
            "The nearby message sends Marta Quill's addendum for Unit 2 at 48 N Elm St."
        ]
        assert result["enr_context_warning"] == ""

    def test_name_in_the_title_is_kept(self):
        response = {
            "summary": "Signed notice.",
            "doc_type": ["notice"],
            "key_facts": ["Notice addressed to Marta Quill."],
        }

        result = _enrich(
            response, text="Notice to vacate.", title="Notice - Marta Quill.pdf"
        )

        assert _facts(result["enr_key_facts"]) == ["Notice addressed to Marta Quill."]


class TestNoNearbyContext:
    def test_no_nearby_context_leaves_every_context_field_empty(self):
        response = {
            "summary": "Photo of a front door.",
            "doc_type": ["image"],
            "key_facts": [
                "Photo shows a front door.",
                "The door belongs to Marta Quill's unit.",
            ],
            "context_entities_people": ["Marta Quill"],
            "context_entities_places": ["48 N Elm St Unit 2"],
            "context_key_facts": ["The property is associated with Marta Quill."],
            "context_topics": ["eviction"],
            "context_relationship": "Folder matches the property.",
            "context_confidence": "low",
            "context_source_message_ids": ["folder"],
            "context_warning": "Inferred from folder list.",
        }

        result = _enrich(response, context_text="")

        for field in CONTEXT_FIELDS:
            assert result[field] == "", field
        assert _facts(result["enr_key_facts"]) == ["Photo shows a front door."]


class TestMatching:
    def test_messages_split_on_headers_and_keep_continuation_lines(self):
        messages = _context_messages(
            "BEFORE MESSAGES\n"
            "[BEFORE message_id=1 source_message_id=s-1] first line\n"
            "second line Owen\n"
            "AFTER MESSAGES\n"
            "[AFTER message_id=2] other"
        )

        assert [m.ids for m in messages] == [("1", "s-1"), ("2",)]
        assert "owen" in messages[0].name_words
        assert messages[0].provenance_id == "s-1"
        assert messages[1].provenance_id == "2"

    def test_place_spellings_are_unified(self):
        assert _place_tokens("48 North Elm Street, Apt. #2") == ("48", "n", "elm", "unit", "2")
        assert _place_tokens("48 N Elm St Unit 2") == ("48", "n", "elm", "unit", "2")
        assert _place_tokens("48 # 5") == ("48", "unit", "5")

    def test_part_of_a_word_is_not_a_name(self):
        context_text = "[BEFORE source_message_id=m-1] The annex lee side is wet."
        response = {
            "summary": "Wet wall.",
            "doc_type": ["image"],
            "context_entities_people": ["Ann Lee"],
            "context_confidence": "low",
            "context_relationship": "Mentions the wall.",
            "context_source_message_ids": ["m-1"],
        }

        result = _enrich(response, text="Wet wall.", context_text=context_text)

        assert result["enr_context_entities_people"] == ""
        assert result["enr_context_confidence"] == ""

    def test_one_word_role_listed_as_a_person_does_not_drop_facts(self):
        context_text = "[BEFORE source_message_id=m-1] Leak under the sink again."
        response = {
            "summary": "Photo of a sink.",
            "doc_type": ["image"],
            "entities_people": ["Tenant"],
            "context_key_facts": ["Tenant reported a leak under the sink."],
            "context_confidence": "medium",
            "context_relationship": "The message describes the photo.",
            "context_source_message_ids": ["m-1"],
        }

        result = _enrich(response, text="Sink cabinet.", context_text=context_text)

        assert _facts(result["enr_context_key_facts"]) == [
            "Tenant reported a leak under the sink."
        ]


class TestPromptMarksTaxonomyAsBackground:
    """The folder list is a filing menu, not evidence about the document."""

    def _prompt(self, context_text: str) -> str:
        gen = MagicMock()
        gen.generate.return_value = _complete_enrichment_json()
        enrich_document(
            PHOTO_TEXT,
            "photo.jpg",
            "img",
            gen,
            context_text=context_text,
            taxonomy_store=_Taxonomy(),
            record_taxonomy_usage=False,
        )
        return gen.generate.call_args[0][0]

    def test_both_prompts_say_the_taxonomy_is_not_evidence(self):
        for context_text in ("", BARE_UNIT_CONTEXT):
            prompt = self._prompt(context_text)
            instruction = prompt.index("background reference data for classification only")
            assert "is NOT evidence about it" in prompt
            assert "Never copy a name, address, unit or fact from the taxonomy" in prompt
            assert "otherwise choose its broader parent folder" in prompt
            # The warning comes before the folder list it is about.
            assert instruction < prompt.index("## Available Folders")
