# flywire-copilot

**Ask an AI assistant questions about the fly connectome.**

This is an [MCP](https://modelcontextprotocol.io) server: it plugs *Drosophila* connectome data from FlyWire's FAFB and BANC into an AI assistant.

---

## Contents

- [Functionality](#functionality)
- [Install](#install)
- [Faster Population Questions](#faster-population-questions)
- [Reading Answers](#reading-answers)
- [Developers](#developers)
- [Status](#status)

---

## Functionality

What it can do:

| Tool / Resource / Prompt | What it does |
|---|---|
| **Tools** | |
| `get_annotations` | Look up cell types and other annotations for a specific neuron. |
| `get_partners` | Find the input (upstream) and output (downstream) connected partners of a population. |
| `compare_datasets` | Compare neuron counts or properties between different connectome datasets. |
| `resolve_entity` | Look up biological terminology, abbreviations, or group names. |
| `find_neurons` | Search the dataset for neurons matching criteria like cell type or hemisphere. |
| `export_table` | Save queried data or lists as a CSV/spreadsheet file. |
| `resolve_ids` | Check if a neuron ID is up-to-date and find its latest valid version. |
| `make_neuroglancer_link` | Create a 3D visualization link for selected neurons. |
| `get_neurotransmitters` | Get the predicted neurotransmitters for specific neurons. |
| `get_neuron_summary` | Get a quick overview of a neuron's identity and basic connectivity. |
| `traverse_connectivity` | Walk multiple synaptic steps downstream or upstream from seed neurons. |
| `find_paths` | Discover direct or multi-step paths connecting one population to another. |
| `get_subgraph` | Extract the connectivity matrix within a specific population of neurons. |
| **Resources** | |
| `cave://connections` | Status of the local high-speed connections mirror. |
| `cave://datasets` | Lists available datasets and which tools work with them. |
| `cave://field-map` | Translates database column names to common biological terminology. |
| `cave://filter-defaults` | Explains the default filters used to ensure result quality. |
| `cave://{dataset}/tables` | Lists available annotation tables and their structures. |
| `cave://{dataset}/versions` | Shows the current materialization/database version timestamps. |
| **Prompts** | |
| `reproducibility_report` | Asks the assistant to generate a summary of data versions for citing results. |
| `clarify_scope` | Asks the assistant to help clarify an ambiguous biological population request. |

**Note:** Connectivity and annotation questions are answered from FAFB; BANC answers identifier and version questions only in this release.

---

## Installation

The server is written in Python. You'll need **Python 3.11 or newer** installed on your machine.

### 1. Download and Install

Open your terminal or command prompt and run the following commands to download the code and install it into an isolated virtual environment:

**Windows (PowerShell):**
```bash
git clone https://github.com/PrincetonUniversity/flywire-cave-mcp.git
cd flywire-cave-mcp
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

**macOS / Linux:**
```bash
git clone https://github.com/PrincetonUniversity/flywire-cave-mcp.git
cd flywire-cave-mcp
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

*(Note: If you downloaded a zip of this repository instead of using git, just navigate to the extracted folder and skip the `git clone` line).*

### 2. Set Up Your CAVE Access Token

To query FlyWire data, the server needs your CAVE access token.
1. Go to **[Codex Auth Token](https://codex.flywire.ai/auth_token)** and log in.
2. Generate and copy your token.
3. Save it to your computer by running:
```bash
python -c "from caveclient import CAVEclient; CAVEclient().auth.save_token(token='PASTE-YOUR-TOKEN-HERE')"
```

### 3. Check Your Setup

Run the following command to make sure everything is working:
```bash
cave-mcp-check
```
This tests your Python version, CAVE connection, and runs a quick test query.

### 4. Connect to Your AI Assistant

To use the tools, you need to tell your MCP-compatible AI assistant (like Claude Desktop, Cursor, or others) where to find this server. 

First, get the exact location of the installed server:
```bash
# Windows
where cave-mcp

# macOS / Linux
which cave-mcp
```

Next, add the server to your assistant's configuration file (refer to your specific assistant's documentation for where its `mcp.json` or config file is located). Add a configuration similar to this:

```json
{
  "mcpServers": {
    "flywire-cave": {
      "command": "/PASTE/THE/PATH/YOU/COPIED/HERE",
      "args": ["--transport", "stdio"]
    }
  }
}
```
Restart your AI assistant. You can test the connection by asking it, *"What connectome tools do you have available?"*

---

## Speeding Up Large Queries

Asking questions about entire cell types (e.g., *"What are the main inputs to all Mi1 neurons?"*) requires checking thousands of connections. Asking CAVE directly can take several minutes, which may cause your AI assistant to time out. 

To answer these questions in under a second, you can download a local copy of the **Connections (Unfiltered)** data export. 

1. Download the export from the **[Codex Data Downloads page](https://codex.flywire.ai/api/download)**.
2. Load it into the server by running:
```bash
cave-mcp-connections
```
Follow the interactive prompts to complete the setup, then restart your server. 

**How it works:** The server will automatically use this fast local data when possible. If your query requires live synaptic data that isn't in the snapshot, it will smoothly fall back to querying CAVE directly. The server always tells you (and the AI assistant) which data source was used for every answer.

---

## Understanding the Results

When the AI assistant answers your biology questions, the server provides it with rich context to ensure scientific accuracy and reproducibility. You can ask the assistant to *"give me the reproducible details"* and it will share:

- **Versions used:** The exact data versions (materialization, segmentation, synapse table, and annotation releases) so you can safely cite the results.
- **Filters applied:** Any thresholds (like minimum synapse counts) applied to the data.
- **Excluded data:** How many synapses or connections were filtered out.
- **Data completeness:** Whether the results are complete, truncated due to size, or empty.
- **Important notes:** Any caveats you should know about how to interpret the results.

---

## For Developers

To install developer tools (like testing and linting frameworks):
```bash
pip install -e ".[dev]"
```

Run the offline test suite (which uses a fake CAVE backend):
```bash
pytest
```

**Hosting Remotely:** If you want to host this server for others over the web instead of running it locally, you can serve it via HTTP:
```bash
cave-mcp --transport http --host 0.0.0.0 --port 8443 \
         --ssl-certfile cert.pem --ssl-keyfile key.pem \
         --allowed-host cave-mcp.your-domain.edu:8443
```
*Note: DNS-rebinding protection is built-in. `--allowed-host` is required.*
