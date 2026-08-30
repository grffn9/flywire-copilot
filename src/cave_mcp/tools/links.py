"""Neuroglancer link generation tool."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cave_mcp.errors import UpstreamError, tool_guard
from cave_mcp.models import ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import parse_point, parse_root_ids

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


# Valid Neuroglancer data-source schemes.
_NGL_SCHEMES = ("graphene://", "precomputed://", "n5://", "zarr://", "brainmaps://")


def _layer_source(source: str | None, scheme: str) -> str:
    """Ensures the source is prefixed with the specified scheme if not already fully qualified."""
    if not source:
        return ""
    if source.startswith(_NGL_SCHEMES):
        return source
    return f"{scheme}://{source}"


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def make_neuroglancer_link(
        root_ids: list[str],
        dataset: str,
        annotation_points: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build a shareable Neuroglancer link showing the given neurons
        (root IDs as decimal strings), optionally with point annotations
        ("x,y,z" strings). The state is uploaded to the CAVE state server and
        the returned URL is the artifact a researcher can open directly."""
        ids = parse_root_ids(root_ids)
        key, cfg = app.dataset(dataset)
        points = [parse_point(p, what="annotation_points entry") for p in annotation_points or []]

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            # Prevent link generation when no segmentation source is available, as it would result
            # in an empty viewer.
            if not stamp.segmentation_source:
                raise UpstreamError(
                    f"CAVE reported no segmentation source for '{cfg.datastack}', so a "
                    "Neuroglancer link would open an empty viewer.",
                    suggestions=[
                        "Retry once - this is usually a transient info-service failure.",
                        "Read cave://{dataset}/versions to see what the server resolved.",
                    ],
                )
            info = app.backend.get_datastack_info(cfg.datastack)
            image_source = (info.get("aligned_volume") or {}).get("image_source")
            layers: list[dict[str, Any]] = []
            if image_source:
                layers.append(
                    {
                        "type": "image",
                        "source": _layer_source(image_source, "precomputed"),
                        "name": "imagery",
                    }
                )
            layers.append(
                {
                    "type": "segmentation",
                    "source": _layer_source(stamp.segmentation_source, "graphene"),
                    "segments": [str(i) for i in ids],
                    "name": "segmentation",
                }
            )
            if points:
                layers.append(
                    {
                        "type": "annotation",
                        "name": "points",
                        "annotations": [
                            {"type": "point", "point": p, "id": f"pt{i}"}
                            for i, p in enumerate(points)
                        ],
                    }
                )
            state = {
                "layers": layers,
                "layout": "xy-3d",
                "selectedLayer": {"layer": "segmentation", "visible": True},
            }
            state_id = app.backend.upload_state(cfg.datastack, state)
            url = app.backend.build_neuroglancer_url(cfg.datastack, state_id)
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result={
                    "url": url,
                    "state_id": state_id,
                    "segments_shown": [str(i) for i in ids],
                    "annotation_point_count": len(points),
                },
            )

        return await to_thread(work)
