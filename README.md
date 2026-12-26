# flywire-copilot

[![CI](https://github.com/grffn9/flywire-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/grffn9/flywire-copilot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

An [MCP](https://modelcontextprotocol.io) server that lets an AI assistant (Claude Desktop,
Cursor or any MCP client) answer questions about the *Drosophila* connectome. It reads
FlyWire's FAFB and BANC data through [CAVE](https://github.com/CAVEconnectome/CAVEclient), and
answers say which data versions, filters and data source they came from, so results can be
cited and checked.

Built by Griffin Munhall during a summer 2026 internship with the Princeton FlyWire group.

## What you can ask

- "What are the main inputs to all Mi1 neurons?" (population partner roll-up)
- "What is DNp01, and what does it connect to?" (term lookup, then a neuron summary)
- "Find the descending neurons on the left side." (search by cell type, class, hemisphere)
- "Is there a path from this neuron to DNp01 within three synapses?" (paths, traversal)
- "What neurotransmitter does this neuron use?" (predicted neurotransmitters)
- "Is this root ID still current?" (ID and version resolution, FAFB and BANC)
- "Give me a Neuroglancer link and a CSV of these neurons."

Connectivity and annotation questions are answered from FAFB. In this release BANC answers
identifier and version questions only.

## What it does to keep answers honest

- **Read-only.** No tool can write to the connectome.
- **Versioned.** Every successful answer about a dataset carries the materialization, segmentation, synapse table and
  annotation versions used. The `reproducibility_report` prompt turns them into a citable summary.
- **Explicit filters.** Autapses, background ID 0 and synapses with cleft score at or below 50
  are dropped by default, and connectivity answers report how many synapses and partners each
  filter removed. The local connections export had its cleft cutoff applied before download, so
  answers from it can't count those.
- **No silent truncation.** Shortened results say so, a query that hits the synapse row cap is
  an error, and a path search that runs out of budget says it didn't finish instead of "no path".
  Empty searches come back with the query, the filters and alternatives to try.
- **Named sources.** Partner counts come from either the live synapse table or a local copy of
  the Codex connections export. The two don't reconcile by any threshold, so each answer names
  its source.
- **Cost guards.** Large partner queries are chunked and run sequentially to stay under the
  materialization engine's row cap; above 1,000 seed neurons the assistant must acknowledge the
  cost first. Traversal stops at 2 hops unless acknowledged and 4 at most; path searches use 3
  hops by default and 8 at most.
- **Safe IDs.** 18-digit root and supervoxel IDs travel as decimal strings, since JSON numbers would silently
  round them.

## Example

Two responses recorded on 20 August 2026 against live CAVE (FlyWire's public FAFB release,
materialization 783), trimmed for length.

**"Find the giant fiber neurons (DNp01)."** The assistant calls
`find_neurons {"dataset": "fafb", "type": "DNp01"}`:

```json
{
  "status": "ok",
  "dataset": "flywire_fafb_public",
  "result": {
    "root_ids": ["720575940632499757", "720575940622838154"],
    "total_matched": 2,
    "returned": 2,
    "matched_facets": { "type": { "cell_type": 2 } },
    "annotation_coverage_gaps_in_selection": { "cell_class": 2, "cell_sub_class": 2, "status": 2 }
  },
  "versions": {
    "materialization_version": 783,
    "materialization_timestamp": "2023-09-30 05:10:01.441140+00:00",
    "segmentation_source": "graphene://https://prod.flywire-daf.com/segmentation/1.0/flywire_public",
    "synapse_table": "synapses_nt_v1",
    "annotation_source": "mirror",
    "annotation_version": {
      "source": ".../flywire_annotations/.../Supplemental_file1_neuron_annotations.tsv",
      "fetched_at": "2026-08-20T14:30:51.219608+00:00",
      "sha256": "9a4f8b2f843196074431ebd7cd883536afa1be86c8a4ce90970441e8be81d1be",
      "rows": 139248
    }
  },
  "filters_applied": { "facets": { "type": "DNp01" }, "regex": false, "limit": 50 }
}
```

One giant fiber per hemisphere, as expected. The response also says which annotation fields
are missing for these two neurons, and pins the exact annotation file by hash.

**"How many descending neurons are there?"** A search on `super_class: descending` with a small
limit doesn't pretend the first page is the whole answer:

```json
{
  "result": {
    "root_ids": ["720575940624402173"],
    "total_matched": 1303,
    "returned": 1,
    "annotation_coverage_gaps_in_selection": { "hemibrain_type": 875, "top_nt": 13, "status": 1284 }
  }
}
```

The current server also marks a response like this `ok_truncated` and says how to get the rest.

## Tools, resources and prompts

| Name | What it does |
| --- | --- |
| **Tools** | |
| `resolve_entity` | Looks up cell type names, abbreviations and group names. |
| `find_neurons` | Searches for neurons by cell type, class, hemisphere and other fields. |
| `get_neuron_summary` | Identity, annotations and in/out degree for a neuron. |
| `get_annotations` | Cell type and other annotations for specific neurons. |
| `get_partners` | Upstream or downstream partners of a neuron or a whole population, optionally grouped by cell type. |
| `traverse_connectivity` | Walks several synaptic steps up- or downstream from seed neurons. |
| `find_paths` | Direct or multi-step paths from one population to another. |
| `get_subgraph` | Connectivity matrix within a set of neurons. |
| `get_neurotransmitters` | Predicted neurotransmitters for specific neurons. |
| `compare_datasets` | Counts matching neurons in each dataset and lists the field mappings used. Only FAFB has annotations in this release, so other datasets come back as unavailable. |
| `resolve_ids` | Checks whether root IDs are current and finds their latest versions. |
| `make_neuroglancer_link` | Builds a 3D view link for selected neurons. |
| `export_table` | Saves a result as CSV. |
| **Resources** | |
| `cave://datasets` | Available datasets and which tools work with each. |
| `cave://connections` | Status of the local connections mirror. |
| `cave://field-map` | Maps database column names to biological terms. |
| `cave://filter-defaults` | The default quality filters and why. |
| `cave://{dataset}/tables` | Annotation tables and their columns. |
| `cave://{dataset}/versions` | Current materialization and data version timestamps. |
| **Prompts** | |
| `reproducibility_report` | Summarizes the data versions behind an answer, for citing. |
| `clarify_scope` | Helps pin down an ambiguous population before running heavy queries. |

## Install

Needs Python 3.11 or newer and a FlyWire account.

```bash
git clone https://github.com/grffn9/flywire-copilot.git
cd flywire-copilot
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Save your CAVE token. Get it from [codex.flywire.ai/auth_token](https://codex.flywire.ai/auth_token),
then run:

```bash
python -c "from caveclient import CAVEclient; CAVEclient().auth.save_token(token='PASTE-YOUR-TOKEN-HERE')"
```

Check the setup. This tests your Python version and CAVE connection and runs a small query:

```bash
cave-mcp-check
```

### Connect it to your assistant

Find the installed command with `which cave-mcp` (macOS/Linux) or `where cave-mcp` (Windows) and
add it to your client's MCP config:

```json
{
  "mcpServers": {
    "flywire-cave": {
      "command": "/path/to/.venv/bin/cave-mcp",
      "args": ["--transport", "stdio"]
    }
  }
}
```

Restart the assistant and ask it "What connectome tools do you have available?" to confirm.

### Faster population questions (optional)

Questions about whole cell types, such as the inputs to all Mi1 neurons, touch thousands of
neurons and can take minutes against live CAVE, long enough for some assistants to time out. A
local copy of the Codex **Connections (Unfiltered)** export answers them without querying CAVE:

1. Download it from the [Codex downloads page](https://codex.flywire.ai/api/download)
   (about 280 MB; about 160 MB on disk once loaded).
2. Run `cave-mcp-connections` and follow the prompts, then restart the server.

The server uses the local copy when its version matches the query and falls back to live CAVE
when it doesn't, or when the copy can't be read. Each answer says which one it used.

### Hosting for others

```bash
cave-mcp --transport http --host 0.0.0.0 --port 8443 \
         --ssl-certfile cert.pem --ssl-keyfile key.pem \
         --allowed-host cave-mcp.your-domain.edu:8443
```

DNS rebinding protection is on, so remote clients are refused unless their host is listed with
`--allowed-host`.

**The HTTP server has no login.** Anyone who can reach it can run queries with your CAVE token,
write export files on your machine and create Neuroglancer links. Only run it on a private
network or behind a proxy that checks who is calling.

## Develop

```bash
pip install -e ".[dev]"
pytest          # offline suite against a fake CAVE backend, no token needed
ruff check .
mypy
```

CI runs lint, type checks and the tests on Ubuntu and Windows with Python 3.11 and 3.12, plus a
coverage job that requires 85%. Checks against live FlyWire data are in
`scripts/live_tests.py`; they need a CAVE token and are run by hand.

```
src/cave_mcp/
  tools/        MCP tools (partners, traversal, entities, IDs, neurotransmitters, export, links)
  resources/    cave:// resources
  prompts/      reproducibility and scope prompts
  services/     CAVE backend, annotation and connections mirrors, guards, traversal engine
  transports/   stdio and HTTP
tests/          offline test suite
scripts/        live checks against FlyWire
```

## License

MIT. See [LICENSE](LICENSE).
