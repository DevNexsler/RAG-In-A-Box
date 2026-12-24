"""Access keys: which documents a caller's Bearer token may read.

A caller holds a list of keys. A department key claims folders (paths relative
to ``documents_root``) and, optionally, indexed source types. Whatever no key
claims is company-wide and needs the ``company`` key. The shared ``API_KEY``
caller is not a keyed caller: it has no ``Caller`` and nothing here limits it.

The HTTP auth middleware resolves the token to a ``Caller`` and binds it for the
request. Two things read it:

- the store, which adds ``Caller.sql_filter()`` to every caller-facing read, and
  the file routes, which ask ``Caller.allows_path()``;
- ``check_access()``, the gate every MCP tool and REST route passes through with
  its declared access class.

No ``access_keys`` section in config.yaml means no policy, no keyed callers and
no change in behaviour. See docs/access-keys.md.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import hmac
import logging
import os
import posixpath
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

logger = logging.getLogger(__name__)

COMPANY_KEY = "company"

# Access classes. Every MCP tool and REST route declares exactly one.
SCOPED = "scope-enforced"  # reads documents; the caller's filter limits what it sees
NO_DOCUMENT_DATA = "no-document-data"  # nothing about documents in the answer
COMPANY_ONLY = "company-key"  # data that has no folder: needs the company key
FULL_ACCESS_ONLY = "full-access-only"  # writes, operator views, other stores' SQL
ACCESS_CLASSES = frozenset({SCOPED, NO_DOCUMENT_DATA, COMPANY_ONLY, FULL_ACCESS_ONLY})

# Where the auth middleware leaves the caller on the ASGI scope. An MCP tool runs
# in its session's task, not the request's, so it reads the caller from the
# request that carried the call instead of inheriting a context variable.
ASGI_SCOPE_KEY = "doc_organizer.access_caller"

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_KEY_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")
# How long the symlink survey of documents_root is reused.
_SURVEY_TTL_S = 60.0
_NOTHING = "(1 = 0)"


class AccessDenied(Exception):
    """A keyed caller asked for something its keys do not cover."""


class AccessKeysConfigError(ValueError):
    """The access_keys section or the callers file is invalid."""


@dataclass(frozen=True)
class Caller:
    """A keyed caller: a named token and the keys it holds."""

    name: str
    keys: frozenset[str]
    policy: "Policy"

    def allows_path(self, rel_path: str) -> bool:
        return self.policy.allows_path(self.keys, rel_path)

    def can_list(self, rel_dir: str) -> bool:
        return self.policy.can_list(self.keys, rel_dir)

    def sql_filter(self, metadata_fields: set[str]) -> str:
        return self.policy.sql_filter(self.keys, metadata_fields)


_CALLER: contextvars.ContextVar[Caller | None] = contextvars.ContextVar(
    "access_caller", default=None
)


def current_caller() -> Caller | None:
    """The keyed caller being served, or None for full access."""
    return _CALLER.get()


@contextlib.contextmanager
def acting_as(caller: Caller | None) -> Iterator[None]:
    token = _CALLER.set(caller)
    try:
        yield
    finally:
        _CALLER.reset(token)


def check_access(access_class: str | None, what: str) -> None:
    """The gate: raise AccessDenied unless the current caller may use ``what``.

    A full-access caller passes everything. A keyed caller passes scope-enforced
    and no-document-data surfaces, passes company-key surfaces only with the
    company key, and is refused everything else, an unclassified surface included.
    """
    caller = current_caller()
    if caller is None or access_class in (SCOPED, NO_DOCUMENT_DATA):
        return
    if access_class == COMPANY_ONLY and COMPANY_KEY in caller.keys:
        return
    logger.warning("Access refused: caller=%s surface=%s class=%s", caller.name, what, access_class)
    raise AccessDenied(f"{what} is not available to this access key")


def _normalize_rel(rel_path: str) -> str | None:
    """A clean documents_root-relative path, or None if it is not one."""
    text = str(rel_path).replace("\\", "/")
    if text.startswith("/"):
        return None
    clean = posixpath.normpath(text)
    if clean == ".":
        return ""
    if clean == ".." or clean.startswith("../"):
        return None
    return clean


def _is_under(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip("/") + "/")


def _sql_quote(value: str) -> str:
    return value.replace("'", "''")


def _under_sql(column: str, folder: str) -> str:
    """SQL for "column is folder or lies under it".

    A range, not LIKE: every path under ``Staff/`` sorts from ``Staff/`` up to
    (not including) ``Staff0``, the next character after the slash. ``Staff-Old``
    is outside it, and no character of a folder name needs escaping.
    """
    quoted = _sql_quote(folder)
    return (
        f"({column} = '{quoted}' OR "
        f"({column} >= '{quoted}/' AND {column} < '{quoted}0'))"
    )


def _any_sql(clauses: list[str]) -> str:
    return "(" + " OR ".join(clauses) + ")" if clauses else _NOTHING


def _find_symlinks(root: Path) -> list[tuple[str, str]]:
    """Every symlink under root as (root-relative path, real target).

    Follows symlinked directories, as the indexer's scan does, so a link reached
    through another link is found under the path the index would give it.
    """
    found: list[tuple[str, str]] = []
    stack: list[tuple[str, str, frozenset[str]]] = [(str(root), "", frozenset())]
    while stack:
        directory, rel, ancestors = stack.pop()
        real = os.path.realpath(directory)
        if real in ancestors:
            continue  # a link back into its own ancestry
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            child = f"{rel}/{entry.name}" if rel else entry.name
            if entry.is_symlink():
                found.append((child, os.path.realpath(entry.path)))
            try:
                is_dir = entry.is_dir()
            except OSError:
                is_dir = False
            if is_dir:
                stack.append((entry.path, child, ancestors | {real}))
    return found


class Policy:
    """The key map and the keyed callers, as loaded from configuration."""

    def __init__(
        self,
        documents_root: str | Path,
        folder_claims: Mapping[str, frozenset[str]],
        source_type_claims: Mapping[str, frozenset[str]],
        callers: list[tuple[str, str, frozenset[str]]],
    ) -> None:
        self.documents_root = Path(documents_root)
        self._claims = dict(folder_claims)  # folder -> keys that open it
        self._type_claims = dict(source_type_claims)  # source_type -> keys
        self._callers = [
            (token_sha256, Caller(name, keys, self)) for token_sha256, name, keys in callers
        ]
        self._survey: tuple[float, dict[str, str], list[tuple[str, str]]] | None = None
        self._survey_lock = threading.Lock()

    # --- loading -----------------------------------------------------------

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "Policy | None":
        """Build the policy from config["access_keys"]; None when the section is absent."""
        section = config.get("access_keys")
        if section is None:
            return None
        if not isinstance(section, Mapping):
            raise AccessKeysConfigError("access_keys must be a mapping")
        keys_cfg = section.get("keys") or {}
        if not isinstance(keys_cfg, Mapping):
            raise AccessKeysConfigError("access_keys.keys must map each key to its folders")

        folder_claims: dict[str, set[str]] = {}
        type_claims: dict[str, set[str]] = {}
        for key, spec in keys_cfg.items():
            if not isinstance(key, str) or not _KEY_NAME.match(key):
                raise AccessKeysConfigError(f"invalid access key name: {key!r}")
            if key == COMPANY_KEY:
                raise AccessKeysConfigError(
                    f"'{COMPANY_KEY}' is every folder no other key claims; it cannot claim folders"
                )
            spec = spec or {}
            if not isinstance(spec, Mapping) or set(spec) - {"folders", "source_types"}:
                raise AccessKeysConfigError(
                    f"access_keys.keys.{key} takes 'folders' and 'source_types' lists only"
                )
            for folder in _string_list(spec.get("folders"), f"access_keys.keys.{key}.folders"):
                written = folder.strip().rstrip("/").replace("\\", "/")
                clean = _normalize_rel(written)
                if not clean or clean != written:
                    raise AccessKeysConfigError(
                        f"access_keys.keys.{key}.folders: {folder!r} is not a plain path "
                        "under documents_root"
                    )
                folder_claims.setdefault(clean, set()).add(key)
            for source_type in _string_list(
                spec.get("source_types"), f"access_keys.keys.{key}.source_types"
            ):
                type_claims.setdefault(source_type, set()).add(key)

        known_keys = set(keys_cfg) | {COMPANY_KEY}
        callers = _load_callers(section.get("callers_file"), known_keys)
        return cls(
            config["documents_root"],
            {folder: frozenset(keys) for folder, keys in folder_claims.items()},
            {source_type: frozenset(keys) for source_type, keys in type_claims.items()},
            callers,
        )

    @property
    def caller_names(self) -> list[str]:
        return [caller.name for _, caller in self._callers]

    # --- authentication ----------------------------------------------------

    def authenticate(self, authorization: bytes) -> Caller | None:
        """The keyed caller for an Authorization header value, or None."""
        if not authorization.startswith(b"Bearer "):
            return None
        digest = hashlib.sha256(authorization[len(b"Bearer "):]).hexdigest()
        match = None
        for token_sha256, caller in self._callers:
            if hmac.compare_digest(digest, token_sha256):
                match = caller
        return match

    # --- the rule ----------------------------------------------------------

    def _opens(self, keys: frozenset[str], folder: str) -> bool:
        return bool(self._claims[folder] & keys)

    def _governing_claim(self, rel: str) -> str | None:
        """The deepest claimed folder that contains rel."""
        parts = rel.split("/")
        for end in range(len(parts), 0, -1):
            candidate = "/".join(parts[:end])
            if candidate in self._claims:
                return candidate
        return None

    def _lexically_allowed(self, keys: frozenset[str], rel: str) -> bool:
        claim = self._governing_claim(rel)
        if claim is None:
            return COMPANY_KEY in keys
        return self._opens(keys, claim)

    def allows_path(self, keys: frozenset[str], rel_path: str) -> bool:
        """Whether a caller holding ``keys`` may read this documents_root-relative path.

        The path is judged by the deepest claimed folder containing it. A path
        that passes through a symlink is judged at its real location as well:
        it needs a key for every claimed folder that really contains it.
        """
        rel = _normalize_rel(rel_path)
        if not rel or not self._lexically_allowed(keys, rel):
            return False
        root_real = os.path.realpath(self.documents_root)
        real = os.path.realpath(os.path.join(root_real, rel))
        if real == os.path.join(root_real, rel):
            return True
        real_claims, _ = self._surveyed()
        return all(
            self._opens(keys, folder)
            for folder, folder_real in real_claims.items()
            if _is_under(real, folder_real)
        )

    def can_list(self, keys: frozenset[str], rel_dir: str) -> bool:
        """Whether a directory may be listed: it is readable, or it leads to a
        folder the caller's keys open (so that folder can be reached)."""
        rel = _normalize_rel(rel_dir)
        if rel is None:
            return False
        if rel == "" or self.allows_path(keys, rel):
            return True
        return any(
            _is_under(folder, rel) and self._opens(keys, folder) for folder in self._claims
        )

    def sql_filter(self, keys: frozenset[str], metadata_fields: set[str]) -> str:
        """The same rule as a Lance SQL predicate over index rows."""
        if "rel_path" not in metadata_fields:
            return _NOTHING  # no path to judge a row by
        column = "metadata.rel_path"
        folders = sorted(self._claims)

        def children(parent: str | None) -> list[str]:
            # Claims nested directly inside `parent` (None: the top-level claims).
            def enclosing(folder: str) -> str | None:
                return self._governing_claim(posixpath.dirname(folder)) if "/" in folder else None

            return [folder for folder in folders if enclosing(folder) == parent]

        # Each claimed folder's own region is the folder minus the claims nested
        # in it; the company region is everything outside every claim.
        regions = [
            f"({_under_sql(column, folder)} AND NOT "
            f"{_any_sql([_under_sql(column, child) for child in children(folder)])})"
            for folder in folders
            if self._opens(keys, folder)
        ]
        if COMPANY_KEY in keys:
            regions.append(
                f"(NOT {_any_sql([_under_sql(column, top) for top in children(None)])})"
            )
        path_rule = _any_sql(regions)

        _, aliases = self._surveyed()
        closed_aliases = sorted(
            {alias for alias, folder in aliases if not self._opens(keys, folder)}
        )
        if closed_aliases:
            path_rule = (
                f"({path_rule} AND NOT "
                f"{_any_sql([_under_sql(column, alias) for alias in closed_aliases])})"
            )

        if not self._type_claims:
            return path_rule
        if "source_type" not in metadata_fields:
            return _NOTHING
        type_column = "metadata.source_type"

        def in_list(source_types: list[str]) -> str:
            return ", ".join(f"'{_sql_quote(source_type)}'" for source_type in source_types)

        claimed = sorted(self._type_claims)
        unclaimed = f"({type_column} IS NULL OR {type_column} NOT IN ({in_list(claimed)}))"
        open_types = [
            source_type for source_type in claimed if self._type_claims[source_type] & keys
        ]
        by_type = [f"{type_column} IN ({in_list(open_types)})"] if open_types else []
        return _any_sql(by_type + [f"({unclaimed} AND {path_rule})"])

    # --- symlinks ----------------------------------------------------------

    def _surveyed(self) -> tuple[dict[str, str], list[tuple[str, str]]]:
        """(real path of each claimed folder, aliases).

        An alias is (path, claimed folder): a path under documents_root that
        reaches that claimed folder's contents through a symlink. The index
        knows a document only by the path it was scanned under, so the row
        filter has to name those paths.
        """
        if not self._claims:
            return {}, []
        with self._survey_lock:
            now = time.monotonic()
            if self._survey is not None and now - self._survey[0] < _SURVEY_TTL_S:
                return self._survey[1], self._survey[2]
            root_real = os.path.realpath(self.documents_root)
            real_claims = {
                folder: os.path.realpath(os.path.join(root_real, folder))
                for folder in self._claims
            }
            aliases: list[tuple[str, str]] = []
            for link, target in _find_symlinks(self.documents_root):
                for folder, folder_real in real_claims.items():
                    if _is_under(target, folder_real):
                        aliases.append((link, folder))
                    elif _is_under(folder_real, target):
                        inside = os.path.relpath(folder_real, target).replace(os.sep, "/")
                        aliases.append((f"{link}/{inside}", folder))
            self._survey = (now, real_claims, aliases)
            return real_claims, aliases


def _string_list(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise AccessKeysConfigError(f"{where} must be a list of non-empty strings")
    return value


def _load_callers(
    callers_file: Any, known_keys: set[str]
) -> list[tuple[str, str, frozenset[str]]]:
    """Read the callers file: one name, token hash and key list per caller."""
    if callers_file is None:
        return []
    path = Path(str(callers_file))
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise AccessKeysConfigError(f"cannot read access_keys.callers_file {path}: {exc}") from exc
    entries = (raw or {}).get("callers") if isinstance(raw, Mapping) else None
    if not isinstance(entries, list):
        raise AccessKeysConfigError(f"{path}: expected a top-level 'callers' list")

    callers: list[tuple[str, str, frozenset[str]]] = []
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"{path}: callers[{index}]"
        if not isinstance(entry, Mapping) or set(entry) != {"name", "token_sha256", "keys"}:
            raise AccessKeysConfigError(f"{where} needs exactly name, token_sha256 and keys")
        name, token_sha256 = entry["name"], entry["token_sha256"]
        if not isinstance(name, str) or not name.strip() or name in seen_names:
            raise AccessKeysConfigError(f"{where}: name must be unique, non-empty text")
        if not isinstance(token_sha256, str) or not _SHA256_HEX.match(token_sha256):
            raise AccessKeysConfigError(
                f"{where}: token_sha256 must be 64 lowercase hex characters "
                "(the SHA-256 of the token, never the token itself)"
            )
        if token_sha256 in seen_hashes:
            raise AccessKeysConfigError(f"{where}: this token already belongs to another caller")
        keys = _string_list(entry["keys"], f"{where}.keys")
        unknown = sorted(set(keys) - known_keys)
        if not keys or unknown:
            raise AccessKeysConfigError(
                f"{where}: keys must name at least one of {sorted(known_keys)}"
                + (f"; unknown: {unknown}" if unknown else "")
            )
        seen_names.add(name)
        seen_hashes.add(token_sha256)
        callers.append((token_sha256, name, frozenset(keys)))
    return callers
