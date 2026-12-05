"""Ground the model's ``suggested_folder`` in the prompt and the document.

The enrichment prompt shows the model a selection of taxonomy folders that
deliberately includes look-alike case folders (semantic neighbours plus the
most-used entries). A 600-run replay of production traffic found 162 wrong
folder picks, 93 of them some *other* person's eviction folder: a viewing
invite for one unit filed under the neighbouring unit's tenant's case, a
truncated path that names no real folder, and so on. Every model tested made
these errors at similar rates, so the fix is deterministic validation after
parsing, not a prompt or model change.

Two checks run on the parsed value:

1. **Listed path.** The folder must be one the prompt actually listed (trailing
   slash and case normalized). A strict string prefix of exactly one listed
   path is snapped to that path; anything else is rejected.
2. **Case-folder name grounding.** For a person/case folder (configurable;
   by default anything directly under ``Evictions/``), the name tokens of the
   case segment -- the tokens before the first token holding a digit, minus
   street words and tokens shorter than three characters -- must appear as a
   whole word in the primary item, or in a nearby message the model cited in
   ``context_source_message_ids``.

A rejected folder falls back to the case folder's parent category (for
example ``1-Projects/Evictions/``) when that can be established, else to "".
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

# Each pattern matches the *parent category* of a case folder; the path segment
# right after the match is the case segment ("<Name>-<address>").
DEFAULT_CASE_FOLDER_PATTERNS: tuple[str, ...] = (r"(?:^|/)Evictions/",)

# Tokens that appear in case-folder names but are not a person's name: common
# street names, street suffixes, unit words and directions.
_NON_NAME_TOKENS = frozenset(
    {
        # Common street names.
        "lincoln", "linden", "main", "morris", "washington",
        # Unit / suffix / direction words.
        "apt", "apartment", "ave", "avenue", "basement", "blvd", "boulevard",
        "court", "drive", "east", "floor", "front", "highway", "hwy", "lane",
        "lower", "north", "parkway", "pkwy", "place", "rear", "road", "south",
        "street", "suite", "terrace", "unit", "upper", "west",
        # Connectives and entity suffixes ("Doe-and-Roe", "Acme-LLC").
        "and", "the", "etal", "inc", "llc",
    }
)

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_CONTEXT_HEADER_RE = re.compile(
    r"(?m)^\[[^\]\n]*\b(?:source_message_id|message_id)=[^\]\n]*\]"
)
_CONTEXT_ID_RE = re.compile(r"\b(?:source_message_id|message_id)=([^\]\s]+)")

REASON_SNAPPED = "snapped_to_listed_prefix"
REASON_NOT_LISTED = "not_in_listed_folders"
REASON_NAME_UNGROUNDED = "case_name_not_in_document"


class FolderRepair(NamedTuple):
    """One change made to ``enr_suggested_folder`` and why."""

    claimed: str
    stored: str
    reason: str

    @property
    def rejected(self) -> bool:
        return self.reason != REASON_SNAPPED


def listed_folders(taxonomy_block: str) -> list[str] | None:
    """Folder paths an enrichment prompt listed under "Available Folders".

    Parses the block rendered by ``TaxonomyStore.format_for_prompt`` so the
    result is exactly what the model saw, including any ``max_chars`` cut.
    Returns None when the prompt listed no folders (no taxonomy store, or an
    empty folder section): there is then nothing to match against.
    """
    folders: list[str] = []
    in_section = False
    for line in (taxonomy_block or "").splitlines():
        if line.startswith("## "):
            in_section = line.strip() == "## Available Folders"
            continue
        if not in_section or not line.startswith("- "):
            continue
        name = line[2:]
        if ": " in name:
            name = name.split(": ", 1)[0]
        name = name.strip()
        if name:
            folders.append(name)
    return folders or None


def is_case_folder(path: str, patterns: Iterable[str] | None = None) -> bool:
    """Whether ``path`` is (or lies inside) a person/case folder."""
    return _split_case_folder(path, _compile(patterns)) is not None


def case_folder_name_tokens(case_segment: str) -> list[str]:
    """Name tokens of a case segment such as ``Jane-Doe-12-Main-Unit-3``."""
    tokens: list[str] = []
    for token in _WORD_RE.findall(case_segment):
        if any(char.isdigit() for char in token):
            break
        if len(token) < 3 or token.casefold() in _NON_NAME_TOKENS:
            continue
        tokens.append(token)
    return tokens


def ground_suggested_folder(
    enrichment: dict[str, str],
    *,
    listed: list[str] | None,
    primary_text: str,
    context_text: str = "",
    cited_message_ids: str = "",
    case_folder_patterns: Iterable[str] | None = None,
) -> tuple[dict[str, str], FolderRepair | None]:
    """Validate ``enr_suggested_folder``; return the enrichment and any repair.

    ``listed`` is the folder list the prompt showed (None skips the listed-path
    check). ``cited_message_ids`` is the model's own
    ``context_source_message_ids`` value, read before any provenance repair
    infers ids on the model's behalf.
    """
    claimed = (enrichment.get("enr_suggested_folder") or "").strip()
    if not claimed:
        return enrichment, None
    patterns = _compile(case_folder_patterns)

    chosen = claimed
    reason = ""
    if listed is not None:
        matched, reason = _match_listed(claimed, listed)
        if matched is None:
            return _store(
                enrichment, claimed, _fallback(claimed, listed, patterns), reason
            )
        chosen = matched

    case = _split_case_folder(chosen, patterns)
    if case is not None:
        parent, segment = case
        tokens = case_folder_name_tokens(segment)
        evidence = _evidence_texts(primary_text, context_text, cited_message_ids)
        if tokens and not any(_has_word(text, token) for token in tokens for text in evidence):
            return _store(
                enrichment,
                claimed,
                _listed_parent(parent, listed),
                REASON_NAME_UNGROUNDED,
            )

    if chosen == claimed:
        return enrichment, None
    if reason:
        return _store(enrichment, claimed, chosen, reason)
    # Only the trailing slash or letter case differed: adopt the listed
    # spelling silently, it is the same folder.
    repaired = dict(enrichment)
    repaired["enr_suggested_folder"] = chosen
    return repaired, None


def _store(
    enrichment: dict[str, str], claimed: str, stored: str, reason: str
) -> tuple[dict[str, str], FolderRepair]:
    repaired = dict(enrichment)
    repaired["enr_suggested_folder"] = stored
    return repaired, FolderRepair(claimed, stored, reason)


def _key(path: str) -> str:
    return path.strip().rstrip("/").casefold()


def _match_listed(claimed: str, listed: list[str]) -> tuple[str | None, str]:
    key = _key(claimed)
    if not key:
        return None, REASON_NOT_LISTED
    for path in listed:
        if _key(path) == key:
            return path, ""
    extensions = [path for path in listed if _key(path).startswith(key)]
    if len(extensions) == 1:
        return extensions[0], REASON_SNAPPED
    return None, REASON_NOT_LISTED


def _fallback(claimed: str, listed: list[str], patterns: list[re.Pattern[str]]) -> str:
    case = _split_case_folder(claimed, patterns)
    if case is None:
        return ""
    return _listed_parent(case[0], listed)


def _listed_parent(parent: str, listed: list[str] | None) -> str:
    """The parent category, spelled as listed, or "" if the listing never shows it.

    A parent counts as shown when it is listed itself or is a path prefix of a
    listed folder: a listed case folder proves its category exists.
    """
    if listed is None:
        return parent
    parent_key = _key(parent)
    for path in listed:
        if _key(path) == parent_key:
            return path
    for path in listed:
        stripped = path.strip()
        if _key(stripped).startswith(parent_key + "/"):
            return stripped[: len(parent_key)] + "/"
    return ""


def _compile(patterns: Iterable[str] | None) -> list[re.Pattern[str]]:
    if patterns is None:
        patterns = DEFAULT_CASE_FOLDER_PATTERNS
    elif isinstance(patterns, str):
        patterns = [patterns]
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns if pattern]


def _split_case_folder(
    path: str, patterns: list[re.Pattern[str]]
) -> tuple[str, str] | None:
    """Return (parent category with trailing slash, case segment) or None."""
    normalized = path.strip().rstrip("/") + "/"
    for pattern in patterns:
        match = pattern.search(normalized)
        if match is None:
            continue
        segment = normalized[match.end():].lstrip("/").split("/", 1)[0]
        if segment:
            return normalized[: match.end()].rstrip("/") + "/", segment
    return None


def _has_word(text: str, token: str) -> bool:
    return (
        re.search(rf"(?<![^\W_]){re.escape(token)}(?![^\W_])", text, re.IGNORECASE)
        is not None
    )


def _evidence_texts(primary_text: str, context_text: str, cited_message_ids: str) -> list[str]:
    texts = [primary_text or ""]
    cited = {_normalize_id(value) for value in (cited_message_ids or "").split(",")}
    cited.discard("")
    if cited and context_text:
        texts.extend(
            body
            for ids, body in _context_messages(context_text)
            if ids & cited
        )
    return texts


def _context_messages(context_text: str) -> list[tuple[set[str], str]]:
    """Split a nearby-context block into (message ids, message text) pairs."""
    headers = list(_CONTEXT_HEADER_RE.finditer(context_text))
    messages: list[tuple[set[str], str]] = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(context_text)
        ids = {_normalize_id(value) for value in _CONTEXT_ID_RE.findall(header.group(0))}
        ids.discard("")
        messages.append((ids, context_text[header.end():end]))
    return messages


def _normalize_id(value: str) -> str:
    value = value.strip()
    for prefix in ("source_message_id=", "message_id="):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return value.strip().strip("<>").strip()
