"""Tests version resolution, mirror downloads, entity resolution, partner queries, and ID resolution live against flywire_fafb_public."""

from __future__ import annotations

import asyncio
import json
import sys
import time

from cave_mcp.server import create_server

# Descending neuron used for testing (do not use 720575940621838909 as it has no synapses).
DN = "720575940624402173"


async def main() -> int:
    server = create_server()

    async def call(name: str, args: dict) -> dict:
        res = await server.call_tool(name, args)
        if isinstance(res, tuple):
            res = res[0]
        payload = json.loads(next(b.text for b in res if getattr(b, "type", "") == "text"))
        return payload

    print("== resolve_ids ==")
    out = await call("resolve_ids", {"dataset": "fafb", "ids": [DN]})
    print(json.dumps(out.get("result", out), indent=2)[:600])
    assert out["status"] == "ok", out
    assert out["versions"]["materialization_version"] >= 783

    print("== resolve_entity('DNp01') ==  (first run downloads the mirror)")
    out = await call("resolve_entity", {"term": "DNp01", "dataset": "fafb"})
    print(json.dumps(out.get("result", out), indent=2)[:600])
    # Exceeding the display limit of near-misses results in a truncated success, and the total candidate count is retained.
    assert out["status"] in ("ok", "ok_truncated"), out
    assert out["result"]["total_candidates"] >= len(out["result"]["candidates"])
    assert any(c["match_kind"] == "exact" for c in out["result"]["candidates"]), out

    print("== get_partners ==")
    out = await call(
        "get_partners",
        {
            "root_ids": [DN],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 10,
            "limit": 5,
        },
    )
    print(
        json.dumps(
            {
                "status": out["status"],
                "versions": out.get("versions"),
                "total": out.get("result", {}).get("total_partner_rows"),
                "top": out.get("result", {}).get("partners", [])[:2],
                "excluded": out.get("excluded"),
            },
            indent=2,
            default=str,
        )[:1200]
    )
    # A truncated response is explicitly marked in the envelope rather than appearing complete.
    assert out["status"] in ("ok", "ok_truncated", "ok_empty"), out

    print("== get_partners (population seed + cell-type roll-up) ==")
    out = await call(
        "get_partners",
        {
            "dataset": "fafb",
            "facets": {"type": "DNp01"},
            "direction": "both",
            "group_by": "cell_type",
            "min_synapses": 5,
            "limit": 5,
        },
    )
    print(
        json.dumps(
            {
                "status": out["status"],
                "seed": out.get("result", {}).get("seed"),
                "cost": out.get("result", {}).get("cost"),
                "top_inputs": [
                    (g["group"], g["total_synapses"])
                    for g in out.get("result", {}).get("groups", {}).get("incoming", [])[:5]
                ],
                "totals": out.get("result", {}).get("totals"),
            },
            indent=2,
            default=str,
        )[:1200]
    )
    assert out["status"] in ("ok", "ok_truncated"), out
    # LC4 and LPLC2 should dominate the giant fiber's input; if not, there is an error in grouping or joining.
    inputs = {g["group"] for g in out["result"]["groups"]["incoming"][:5]}
    assert {"LC4", "LPLC2"} <= inputs, inputs

    print("== traverse_connectivity (direction='both') ==")
    out = await call(
        "traverse_connectivity",
        {
            "seed_ids": [DN],
            "dataset": "fafb",
            "depth": 1,
            "direction": "both",
            "min_synapses": 20,
            "limit": 5,
        },
    )
    print(
        json.dumps(
            {
                "status": out["status"],
                "hops": [
                    {"hop": h["hop"], "new": h["new_neuron_count"], "edges": h["edge_count"]}
                    for h in out.get("result", {}).get("hops", [])
                ],
            },
            indent=2,
        )[:600]
    )
    assert out["status"] in ("ok", "ok_truncated"), out
    assert out["result"]["hops"], out

    # Skip if no export is installed since it is optional, allowing tests to pass without it.
    print("== connections mirror ==")
    status = json.loads(next(iter(await server.read_resource("cave://connections"))).content)
    print(
        json.dumps(
            {k: status[k] for k in ("cached", "enabled", "snapshot_version", "rows")}, indent=2
        )
    )
    if status["cached"]:
        args = {
            "dataset": "fafb",
            "facets": {"type": "Mi1"},
            "group_by": "type",
            "direction": "both",
            "min_synapses": 1,
            "limit": 5,
        }
        t0 = time.time()
        fast = await call("get_partners", args)
        print(
            f"  mirror: {fast['status']} in {time.time() - t0:.1f}s, "
            f"{fast['result']['cost']['synapse_queries']} synapse queries"
        )
        assert fast["status"] in ("ok", "ok_truncated"), fast
        assert fast["filters_applied"]["source"] == "connections", fast
        assert fast["result"]["cost"]["synapse_queries"] == 0, fast
        # Verify the shape of the result, as incorrectly ingested mirrors may still return numbers.
        assert fast["result"]["groups"]["incoming"][0]["group"] == "L1", fast
        assert fast["result"]["groups"]["outgoing"][0]["group"] == "Pm01", fast
    else:
        print("  not installed - skipping (run `cave-mcp-connections` to enable)")

    print("== make_neuroglancer_link ==")
    out = await call("make_neuroglancer_link", {"root_ids": [DN], "dataset": "fafb"})
    print(json.dumps(out.get("result", out), indent=2)[:400])
    assert out["status"] == "ok", out
    # Validate the URL structure, since incorrect URLs might still upload and render a blank viewer.
    assert "://" in out["result"]["url"], out

    print("\nLIVE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
