# Access keys

Access keys limit which documents a caller can read. They are off until
config.yaml has an `access_keys` section. Without it the server behaves as it
always has: one shared `API_KEY`, and every caller sees everything.

## The model

- A **key** is a name: `company`, or a department key you define such as
  `collections`, `staff`, `finance`, `restricted`.
- A department key **claims folders**: paths under `documents_root`. A folder
  claim covers everything below it.
- Whatever no key claims is **company-wide** and needs the `company` key. That
  includes a folder created tomorrow, the root of the tree, and indexed rows
  that have no folder (messages, system-of-record rows).
- A **caller** is a Bearer token with a list of keys. It sees a document when
  it holds a key for the deepest claimed folder containing it, or the `company`
  key when no folder claims it.
- The shared `API_KEY` is not a keyed caller. It keeps full access, unchanged.

Keys do not add up to more than they name. A caller with `[staff, collections]`
and no `company` sees those two departments and nothing company-wide.

When one claimed folder sits inside another, the inner one decides. With
`finance` on `Finance` and `restricted` on `Finance/Tax-IDs`, a `finance`
caller reads `Finance/` but not `Finance/Tax-IDs/`.

## Configuration

In config.yaml:

```yaml
access_keys:
  callers_file: "/app/access-callers.yaml"   # token hashes; keep it out of git
  keys:
    collections:
      folders:
        - "Projects/Evictions"
        - "Areas/Collections"
      source_types: ["sor_collection"]       # optional, see below
    finance:
      folders: ["Areas/Finance"]
    staff:
      folders: []                            # a key can exist before it claims anything
    restricted:
      folders: ["Areas/Finance/Tax-IDs"]
```

Folder paths are relative to `documents_root`, written exactly as they appear on
disk (case-sensitive), with no `..` and no leading slash. `company` cannot claim
folders: it is, by definition, whatever is left.

`source_types` claims indexed rows that have no folder, by their `source_type`
(for example the rows a Postgres source indexes). A claimed type needs that key
instead of `company`. Leave it out and those rows stay company-wide.

The callers file, at the path `callers_file` names:

```yaml
callers:
  - name: collections-agent
    token_sha256: "<64 hex characters>"
    keys: [company, collections]
```

It holds the SHA-256 of each token, never the token. A relative `callers_file`
is resolved from the server's working directory, like config.yaml.

The server reads both files at startup. It refuses to start if the section or
the callers file is invalid (unknown key, bad hash, `..` in a folder), or if
callers are configured while `API_KEY` is unset.

## Add a caller

```bash
TOKEN=$(openssl rand -hex 32)                       # the agent's Bearer token
printf '%s' "$TOKEN" | sha256sum | cut -d' ' -f1    # goes in the callers file
```

1. Add an entry to the callers file with a unique `name`, the hash, and the keys.
2. Give the token to the agent as its Bearer token. Store it nowhere else.
3. Restart the server. The startup log names the keyed callers it loaded.

To revoke a caller, delete its entry and restart. To change its keys, edit
`keys` and restart.

In Docker, mount the callers file next to config.yaml, for example
`./access-callers.yaml:/app/access-callers.yaml:ro`.

## Change the folder map

Edit `access_keys.keys` in config.yaml and restart. Nothing is re-indexed: the
map is applied when a caller reads, using each document's stored path.

Claiming a folder hides it from every keyed caller that lacks the key, from the
next restart. Removing a claim makes the folder company-wide again.

## What a keyed caller can do

Every MCP tool and REST route declares one access class. A test fails when a new
one is added without a class (see [How to test](#how-to-test)).

| Class | For a keyed caller | Surfaces |
|---|---|---|
| scope-enforced | Works, limited to the caller's documents | `file_search`, `comm_lookup`, `file_get_chunk`, `file_get_doc_chunks`, `file_list_documents`, `file_recent`, `file_facets`, `file_folders`; `POST /api/search`, `GET /api/documents`, `GET /api/documents/{rel_path}` |
| company-key | Works only with the `company` key | `context_builder` (FactBook and Comm-Data-Store have no folders) |
| no-document-data | Works | `file_taxonomy_list`, `file_taxonomy_get`, `file_taxonomy_search`; `/health`, `/health/providers` |
| full-access-only | Refused | `sor_query`, `sor_schema`, `file_status`, `file_audit_log`, `file_taxonomy_add`/`update`/`delete`/`import`, `file_index_update`, `file_index_document`; `POST /api/upload`, `POST` and `GET /api/documents/accept`, `POST /api/index/document` |

A document outside the caller's keys answers exactly like one that does not
exist: no search hit, no listing entry, `not_found` from the chunk tools, 404
from the download route. Counts (`total`, facets, folder file counts) cover only
what the caller can see.

Refused tools return an MCP error; refused routes return 403 `forbidden`.

Why some surfaces are refused:

- **Writes** (upload, accept, index, taxonomy edits): a read-limited caller has
  no use for them, and a write is not limited by a read filter.
- **`sor_query`, `sor_schema`**: the system of record enforces its own keys by
  database login, and this server has a single login. A keyed agent uses its
  own.
- **`file_status`, `file_audit_log`**: whole-index counts, health and every
  document's path, for operators.

## Limits

- Changes need a restart.
- Folder names match exactly, case included.
- A document reached through a symlink is checked where it really is: it also
  needs a key for every claimed folder that really contains it. The server looks
  for symlinks under `documents_root` at most once a minute, so a new link into
  a claimed folder can take a minute to be recognised in search results.
  Downloads and folder listings check the real path on every request.
- The index filter uses each document's path within its own source. With one
  filesystem source, the normal setup, that is the path under `documents_root`.
- With dedupe on, a document keeps a list of where its byte-identical copies
  were found (`dup_locations`). If a copy of a company-wide file also sits in a
  claimed folder, that list shows the copy's path. The content is the same file
  the caller can already read.
- The stdio transport has no tokens and so no keyed callers: it is full access,
  as before.
- `context_builder` reads FactBook and Comm-Data-Store with the server's own
  credentials. Today both are company-wide. If either gains department keys,
  revisit its class in `mcp_server.TOOL_ACCESS`.

## Where it is enforced

- `core/access_keys.py`: the rule (`Policy`), the caller of the current request
  (`current_caller`), and the gate (`check_access`).
- `mcp_server.py`: the auth middleware resolves the token to a caller;
  `TOOL_ACCESS` classifies every tool; the tool wrapper binds the caller of
  each call and passes the gate.
- `lancedb_store.py`: `_access_scope` adds the caller's filter to every
  caller-facing read, so a tool cannot return rows outside the caller's keys.
- `api_server.py`: `_route` gates every route; download and listing check
  `Caller.allows_path`.

## How to test

```bash
.venv/bin/python -m pytest tests/test_access_keys.py \
  tests/test_access_keys_contract.py \
  tests/test_access_keys_server.int.test.py -q
```

- `test_access_keys.py`: the rule: config validation, path matching (look-alike
  names, `..`, nested claims, symlinks), and that the index filter selects
  exactly the paths the rule allows.
- `test_access_keys_contract.py`: completeness. Every published MCP tool is in
  `TOOL_ACCESS`, every tool runs behind the gate, every REST route has a class.
- `test_access_keys_server.int.test.py`: three callers against the real server
  app: search, listing, chunk fetch, download, refused surfaces, unknown token,
  and the unchanged behaviour without the section.

To check a deployment by hand, call the same request with two tokens:

```bash
curl -s -H "Authorization: Bearer $KEYED_TOKEN" "$BASE/api/documents?directory=Areas/Finance"
# 404 for a caller without the finance key; the listing for one with it
```

Adding a tool or route: give it a class. Use scope-enforced only if it reads
documents through `LanceDBStore` or checks `Caller.allows_path`; a tool that
reads files or another store by itself is not covered by the store filter.
