"""Access keys: the rule itself — config, path matching, the row filter.

No server here; see test_access_keys_server.int.test.py for callers over HTTP.
"""

import hashlib
import os

import pytest
import yaml

from core import access_keys
from core.access_keys import AccessKeysConfigError, Policy
from tests import access_keys_support as world

COMPANY = frozenset({"company"})
STAFF = frozenset({"company", "staff"})
COLLECTIONS = frozenset({"collections"})
RESTRICTED = frozenset({"restricted"})


def _policy(tmp_path, keys=world.KEY_MAP, callers=None):
    config = {"documents_root": str(tmp_path), "access_keys": {"keys": keys}}
    if callers is not None:
        callers_file = tmp_path / "callers.yaml"
        callers_file.write_text(yaml.safe_dump({"callers": callers}))
        config["access_keys"]["callers_file"] = str(callers_file)
    return Policy.from_config(config)


# --- configuration ---------------------------------------------------------


def test_no_section_means_no_policy(tmp_path):
    assert Policy.from_config({"documents_root": str(tmp_path)}) is None


def test_token_resolves_to_its_caller_and_keys(tmp_path):
    policy = _policy(tmp_path, callers=[{
        "name": "collector-2", "keys": ["company", "collections"],
        "token_sha256": hashlib.sha256(b"right-token").hexdigest(),
    }])

    caller = policy.authenticate(b"Bearer right-token")

    assert (caller.name, caller.keys) == ("collector-2", frozenset({"company", "collections"}))
    assert policy.authenticate(b"Bearer wrong-token") is None
    assert policy.authenticate(b"right-token") is None  # not a Bearer header
    assert policy.authenticate(b"") is None


@pytest.mark.parametrize("keys", [
    {"company": {"folders": ["Open"]}},  # company is what nobody claims
    {"staff": {"folders": ["../outside"]}},
    {"staff": {"folders": ["Staff/../Finance"]}},
    {"staff": {"folders": ["/etc"]}},
    {"staff": {"folders": [""]}},
    {"staff": {"folders": "Staff"}},  # a string, not a list
    {"staff": {"folder": ["Staff"]}},  # misspelled option
    {"Staff Dept": {"folders": ["Staff"]}},
])
def test_invalid_key_map_is_refused(tmp_path, keys):
    with pytest.raises(AccessKeysConfigError):
        _policy(tmp_path, keys=keys)


@pytest.mark.parametrize("caller", [
    {"name": "a", "keys": ["company"], "token_sha256": "not-a-hash"},
    {"name": "a", "keys": ["company"], "token_sha256": "A" * 64},  # a raw token pasted in
    {"name": "a", "keys": ["finance"], "token_sha256": "0" * 64},  # key not in the map
    {"name": "a", "keys": [], "token_sha256": "0" * 64},
    {"name": "a", "keys": ["company"], "token": "plaintext"},
])
def test_invalid_callers_file_is_refused(tmp_path, caller):
    with pytest.raises(AccessKeysConfigError):
        _policy(tmp_path, callers=[caller])


def test_missing_callers_file_is_refused(tmp_path):
    config = {"documents_root": str(tmp_path),
              "access_keys": {"callers_file": str(tmp_path / "absent.yaml"), "keys": {}}}
    with pytest.raises(AccessKeysConfigError):
        Policy.from_config(config)


def test_two_callers_cannot_share_a_token(tmp_path):
    same = hashlib.sha256(b"t").hexdigest()
    with pytest.raises(AccessKeysConfigError):
        _policy(tmp_path, callers=[
            {"name": "a", "keys": ["company"], "token_sha256": same},
            {"name": "b", "keys": ["staff"], "token_sha256": same},
        ])


# --- the path rule ---------------------------------------------------------


@pytest.mark.parametrize("rel_path, company, staff, collections, restricted", [
    ("Open/handbook.md", True, True, False, False),
    ("New-Folder/unknown.md", True, True, False, False),  # unclaimed: company-wide
    ("Staff/payroll.md", False, True, False, False),
    ("Staff/2026/payroll.md", False, True, False, False),
    ("Staff-Old/archive.md", True, True, False, False),  # look-alike, not Staff/
    ("Staffing/plan.md", True, True, False, False),
    ("staff/payroll.md", True, True, False, False),  # folder names are case-sensitive
    ("Collections/ledger.md", False, False, True, False),
    ("Collections/Restricted/id.md", False, False, False, True),  # deepest claim decides
    ("Collections/Restricted-notes.md", False, False, True, False),
    ("Open/../Staff/payroll.md", False, True, False, False),  # judged where it leads
    ("Staff/../Open/handbook.md", True, True, False, False),
    ("../outside.md", False, False, False, False),
    ("/etc/passwd", False, False, False, False),
    ("", False, False, False, False),
])
def test_a_path_is_judged_by_its_deepest_claimed_folder(
    tmp_path, rel_path, company, staff, collections, restricted
):
    policy = _policy(tmp_path)

    assert [policy.allows_path(keys, rel_path) for keys in (COMPANY, STAFF, COLLECTIONS, RESTRICTED)] == [
        company, staff, collections, restricted,
    ]


def test_a_symlink_into_a_claimed_folder_does_not_open_it(tmp_path):
    (tmp_path / "Staff").mkdir()
    (tmp_path / "Staff" / "payroll.md").write_text("pay")
    (tmp_path / "Open").mkdir()
    os.symlink(tmp_path / "Staff", tmp_path / "Open" / "people")
    os.symlink(tmp_path / "Staff" / "payroll.md", tmp_path / "Open" / "pay.md")
    os.symlink(tmp_path / "Open", tmp_path / "Mirror")  # a link to an unclaimed folder
    policy = _policy(tmp_path)

    for alias in ("Open/people/payroll.md", "Open/pay.md", "Mirror/people/payroll.md"):
        assert not policy.allows_path(COMPANY, alias), alias
        assert policy.allows_path(STAFF, alias), alias
    (tmp_path / "Open" / "handbook.md").write_text("all")
    assert policy.allows_path(COMPANY, "Mirror/handbook.md")


def test_a_claimed_folder_that_is_itself_a_symlink_stays_claimed(tmp_path):
    elsewhere = tmp_path / "nas" / "hr"
    elsewhere.mkdir(parents=True)
    (elsewhere / "payroll.md").write_text("pay")
    root = tmp_path / "documents"
    (root / "Open").mkdir(parents=True)
    os.symlink(elsewhere, root / "Staff")
    os.symlink(elsewhere, root / "Open" / "hr")  # a second way in
    policy = _policy(root)

    assert policy.allows_path(STAFF, "Staff/payroll.md")
    assert not policy.allows_path(COMPANY, "Staff/payroll.md")
    assert not policy.allows_path(COMPANY, "Open/hr/payroll.md")


def test_a_directory_is_listable_when_it_leads_to_an_open_folder(tmp_path):
    policy = _policy(tmp_path)

    assert policy.can_list(RESTRICTED, "Collections")  # the way to Collections/Restricted
    assert policy.can_list(RESTRICTED, "Collections/Restricted")
    assert not policy.can_list(RESTRICTED, "Staff")
    assert not policy.can_list(COMPANY, "Staff")
    assert not policy.can_list(COMPANY, "Open/../Staff")
    assert policy.can_list(COMPANY, "")


# --- the row filter --------------------------------------------------------

_ROW_PATHS = [
    "Open/handbook.md", "Staff/payroll.md", "Staff/2026/q1/payroll.md", "Staff-Old/archive.md",
    "Staff0/x.md", "Staffing/plan.md", "staff/payroll.md", "Staff", "Staff.md",
    "Collections/ledger.md", "Collections/Restricted/id.md", "Collections/Restricted-notes.md",
    "Collections/Restricted", "It's Ours/secret.md", "It's Ours-2/public.md", "root-note.md",
]
_ROW_KEY_MAP = {**world.KEY_MAP, "owners": {"folders": ["It's Ours"]}}


@pytest.fixture(scope="module")
def path_store(tmp_path_factory):
    rows = {f"documents::{n:05d}": (path, "md", f"zebra {n}") for n, path in enumerate(_ROW_PATHS)}
    return world.build_store(tmp_path_factory.mktemp("rows"), rows)


@pytest.mark.parametrize("keys", [
    {"company"}, {"staff"}, {"company", "staff"}, {"collections"}, {"restricted"},
    {"collections", "restricted"}, {"owners"}, {"company", "staff", "collections", "restricted", "owners"},
], ids=lambda keys: "+".join(sorted(keys)))
def test_the_row_filter_selects_exactly_the_paths_the_rule_allows(tmp_path, path_store, keys):
    """The index filter and the file-path check are one rule written twice; a
    row is returned exactly when its path would be readable."""
    policy = _policy(tmp_path, keys=_ROW_KEY_MAP)
    caller = access_keys.Caller("t", frozenset(keys), policy)

    with access_keys.acting_as(caller):
        listed = {doc["rel_path"] for doc in path_store.list_recent_docs(limit=1000)}

    assert listed == {path for path in _ROW_PATHS if policy.allows_path(caller.keys, path)}


def test_rows_indexed_under_a_symlink_alias_are_filtered_too(tmp_path):
    root = tmp_path / "documents"
    (root / "Staff").mkdir(parents=True)
    (root / "Open").mkdir()
    os.symlink(root / "Staff", root / "Open" / "people")
    store = world.build_store(tmp_path / "index", {
        "documents::alias": ("Open/people/payroll.md", "md", "zebra payroll"),
        "documents::open1": ("Open/handbook.md", "md", "zebra handbook"),
    })
    policy = _policy(root)

    def listed(keys):
        with access_keys.acting_as(access_keys.Caller("t", keys, policy)):
            return {doc["doc_id"] for doc in store.list_recent_docs(limit=10)}

    assert listed(COMPANY) == {"documents::open1"}
    assert listed(STAFF) == {"documents::open1", "documents::alias"}


def test_a_claimed_source_type_follows_its_key_not_the_company_key(tmp_path):
    store = world.build_store(tmp_path / "index")
    policy = _policy(tmp_path)

    def visible(keys):
        with access_keys.acting_as(access_keys.Caller("t", frozenset(keys), policy)):
            return set(store.list_doc_ids())

    assert visible({"company"}) == world.COMPANY_SEES
    assert visible({"staff", "collections"}) == world.TWO_KEY_SEES
    assert "sor::c1" not in visible({"company", "staff"})
    assert visible({"company", "staff", "collections", "restricted"}) == world.EVERYTHING


def test_every_store_read_applies_the_callers_filter(tmp_path):
    store = world.build_store(tmp_path / "index")
    policy = _policy(tmp_path)
    hidden, shown = "documents::staf1", "documents::open1"

    with access_keys.acting_as(access_keys.Caller("t", COMPANY, policy)):
        where = store._build_where_clause()
        assert {hit.doc_id for hit in store.keyword_search("zebra", 50, where)} == world.COMPANY_SEES
        assert {hit.doc_id for hit in store.vector_search([0.1] * 768, 50, where)} == world.COMPANY_SEES
        assert store.get_chunk(hidden, "c:0") is None
        assert store.get_doc_chunks(hidden) == []
        assert store.get_chunk(shown, "c:0").doc_id == shown
        assert set(store.list_doc_ids()) == world.COMPANY_SEES
        assert store.count_chunks() == len(world.COMPANY_SEES)
        facets = store.facets()
        assert facets["total_docs"] == facets["total_chunks"] == len(world.COMPANY_SEES)
        assert {facet["value"] for facet in facets["folders"]} == {"Open", "Staff-Old"}

    # No caller bound: the full index, as before access keys existed.
    assert store._build_where_clause() is None
    assert store.get_chunk(hidden, "c:0").doc_id == hidden
    assert store.count_chunks() == len(world.EVERYTHING)


def test_a_table_without_paths_shows_a_keyed_caller_nothing():
    policy = Policy("/nonexistent", {}, {}, [])

    assert policy.sql_filter(COMPANY, set()) == "(1 = 0)"


# --- the gate --------------------------------------------------------------


@pytest.mark.parametrize("access_class, company_only, two_keys", [
    (access_keys.SCOPED, True, True),
    (access_keys.NO_DOCUMENT_DATA, True, True),
    (access_keys.COMPANY_ONLY, True, False),
    (access_keys.FULL_ACCESS_ONLY, False, False),
    (None, False, False),  # not classified yet: refused
])
def test_the_gate_per_access_class(tmp_path, access_class, company_only, two_keys):
    policy = _policy(tmp_path)

    def passes(keys):
        with access_keys.acting_as(access_keys.Caller("t", frozenset(keys), policy)):
            try:
                access_keys.check_access(access_class, "surface")
            except access_keys.AccessDenied:
                return False
            return True

    assert (passes({"company"}), passes({"staff", "collections"})) == (company_only, two_keys)
    access_keys.check_access(access_class, "surface")  # full access: never refused
