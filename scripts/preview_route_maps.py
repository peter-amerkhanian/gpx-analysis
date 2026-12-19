"""Build notebook-friendly previews of every map for one built route.

Example notebook usage from the repository root::

    from scripts.preview_route_maps import (
        build_route_map_previews,
        display_route_map_previews,
        recompute_route_preview,
    )
    from IPython.display import display

    maps = build_route_map_previews("OAK_Hills_Skyline_Loop")
    display_route_map_previews(maps)

    preview = recompute_route_preview(
        "OAK_Hills_Skyline_Loop",
        map_names=["descent_chunk"],
    )
    preview["analytics"]["descent_sections"]
    display_route_map_previews(preview["maps"])

    The map-only helper reads the route's existing ``segments.geojson`` output.
    ``recompute_route_preview`` reruns GPX metrics and analytics, then returns
    the computed data and selected maps. Use ``save_dir`` to optionally write
    standalone HTML files while iterating on map styling.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import geopandas as gpd
import folium

from gpx_analysis import (
    aggregate_by_hazard,
    aggregate_by_road_quality,
    attach_chunk_section_details,
    compute_coast_speed,
    compute_step_metrics,
    detect_hazards,
    detect_chunks,
    make_chunk_map,
    make_descent_chunk_map,
    make_grade_map,
    make_hazard_map,
    make_road_quality_map,
    make_route_overview_map,
    points_frame,
    points_to_segments,
    prepare_segment_display_columns,
    read_simple_gpx,
    detect_descent_chunks,
    summarize_chunk_sections,
    summarize_descent_chunk_sections,
)
from gpx_analysis.site import (
    ENRICHED_SEGMENTS_CACHE_NAME,
    RouteConfig,
    compute_route_summary,
    load_or_build_enriched_segments,
    load_routes,
)
from gpx_analysis.viz import DEFAULT_HAZARD_PROFILE


DEFAULT_ROUTES_DATA_DIR = Path("quarto/data/routes")
DEFAULT_ROOT = Path(".")
DEFAULT_ROUTES_MANIFEST = Path("routes.yml")


def build_route_map_previews(
    route_slug: str,
    *,
    data_dir: Path = DEFAULT_ROUTES_DATA_DIR,
    save_dir: Path | None = None,
    tiles: str | None = None,
    map_names: Iterable[str] | None = None,
) -> dict[str, folium.Map]:
    """Return selected route maps keyed by name, optionally saving them as HTML.

    ``route_slug`` is the directory name under ``quarto/data/routes``.
    Pass ``tiles`` to apply one basemap to all previews; by default each map
    uses its configured default. ``map_names`` accepts any of ``overview``,
    ``grade``, ``hazard``, ``road_quality``, ``chunk``, or ``descent_chunk``;
    omit it to build all maps.
    """
    segments_path = data_dir / route_slug / "segments.geojson"
    if not segments_path.exists():
        raise FileNotFoundError(
            f"Built route segments not found at {segments_path}. "
            "Build the route site first, or pass the correct data_dir."
        )

    segments = gpd.read_file(segments_path)
    tile_override = {"tiles": tiles} if tiles is not None else {}
    map_builders = {
        "overview": make_route_overview_map,
        "grade": make_grade_map,
        "hazard": make_hazard_map,
        "road_quality": make_road_quality_map,
        "chunk": make_chunk_map,
        "descent_chunk": make_descent_chunk_map,
    }
    selected_names = list(map_builders) if map_names is None else list(map_names)
    unknown_names = sorted(set(selected_names) - set(map_builders))
    if unknown_names:
        valid_names = ", ".join(map_builders)
        raise ValueError(f"Unknown map name(s): {', '.join(unknown_names)}. Choose from: {valid_names}.")
    if not selected_names:
        raise ValueError("Select at least one map name.")

    maps = {
        name: map_builders[name](segments, **tile_override)
        for name in dict.fromkeys(selected_names)
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for name, map_object in maps.items():
            map_object.save(str(save_dir / f"{name}.html"))

    return maps


def recompute_route_preview(
    route_slug: str,
    *,
    root: Path = DEFAULT_ROOT,
    routes_manifest: Path = DEFAULT_ROUTES_MANIFEST,
    data_dir: Path = DEFAULT_ROUTES_DATA_DIR,
    cache_enrichment: bool = True,
    map_names: Iterable[str] | None = None,
    save_dir: Path | None = None,
    tiles: str | None = None,
    hazard_profile: str = DEFAULT_HAZARD_PROFILE,
    Crr: float | None = None,
    hazard_options: Mapping[str, object] | None = None,
    chunk_options: Mapping[str, object] | None = None,
    descent_chunk_options: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Recompute one route's metrics and analytics, then build selected maps.

    This follows the route build's GPX -> metrics -> enrichment -> hazards and
    chunk analytics path. OSM/MTC enrichment is reused from the route cache by
    default; set ``cache_enrichment=False`` to rebuild that enrichment too.
    Set ``Crr`` to pass a trial rolling-resistance coefficient directly; omit it
    to use the coasting-speed model's configured default.
    ``hazard_options``, ``chunk_options``, and ``descent_chunk_options`` are
    forwarded to their respective detection functions, so thresholds and
    minimum chunk lengths are recalculated from the current GPX data.
    The returned dictionary contains ``points``, ``segments``, ``analytics``,
    and ``maps`` for interactive notebook inspection.
    """
    route_configs = load_routes(root / routes_manifest, root)
    matches = [route for route in route_configs if route.slug == route_slug]
    if not matches:
        choices = ", ".join(route.slug for route in route_configs)
        raise ValueError(f"Unknown route slug {route_slug!r}. Available routes: {choices}.")
    route: RouteConfig = matches[0]

    points = read_simple_gpx(str(root / route.source), reverse=route.reverse)
    raw_step_metrics = compute_step_metrics(points)
    if Crr is None:
        step_metrics = compute_coast_speed(raw_step_metrics)
    else:
        step_metrics = compute_coast_speed(raw_step_metrics, Crr=Crr)
    points_gdf = points_frame(step_metrics)
    step_segments = points_to_segments(points_gdf)
    route_dir = data_dir / route_slug
    cache_path = route_dir / ENRICHED_SEGMENTS_CACHE_NAME
    if cache_enrichment:
        segments = load_or_build_enriched_segments(step_segments, cache_path)
    else:
        from gpx_analysis.geo import enrich_segments_with_mtc_streets, enrich_segments_with_osm_edges

        segments = enrich_segments_with_osm_edges(step_segments)
        segments = enrich_segments_with_mtc_streets(segments)

    for column in ("coast_speed_mps", "coast_speed_mph"):
        if column not in segments.columns and column in step_segments.columns and len(segments) == len(step_segments):
            segments[column] = step_segments[column].to_numpy()

    segments = detect_hazards(segments, **dict(hazard_options or {"rolling_window": 3}))
    hazard_segments = segments.copy()
    segments = detect_chunks(segments, **dict(chunk_options or {}))
    for column in ("hazard", "hazard_grade", "avg_step_grade", "avg_bearing_change"):
        if column in hazard_segments.columns:
            segments[column] = hazard_segments[column]
    segments = detect_descent_chunks(segments, **dict(descent_chunk_options or {}))
    segments = prepare_segment_display_columns(segments, hazard_profile=hazard_profile)
    segments = attach_chunk_section_details(segments)

    hazard_summary = aggregate_by_hazard(
        hazard_segments,
        column="step_dist_m",
        hazard_profile=hazard_profile,
    )
    analytics = {
        "route_summary": compute_route_summary(step_metrics, segments),
        "hazards": hazard_summary,
        "road_quality": aggregate_by_road_quality(segments).reset_index(),
        "chunk_sections": summarize_chunk_sections(segments),
        "descent_sections": summarize_descent_chunk_sections(segments),
    }
    maps = _build_selected_maps(
        segments,
        map_names=map_names,
        tiles=tiles,
        save_dir=save_dir,
    )
    return {"points": points_gdf, "segments": segments, "analytics": analytics, "maps": maps}


def _build_selected_maps(
    segments: gpd.GeoDataFrame,
    *,
    map_names: Iterable[str] | None,
    tiles: str | None,
    save_dir: Path | None,
) -> dict[str, folium.Map]:
    """Build and optionally save selected map previews from segment data."""
    map_builders = {
        "overview": make_route_overview_map,
        "grade": make_grade_map,
        "hazard": make_hazard_map,
        "road_quality": make_road_quality_map,
        "chunk": make_chunk_map,
        "descent_chunk": make_descent_chunk_map,
    }
    selected_names = list(map_builders) if map_names is None else list(map_names)
    unknown_names = sorted(set(selected_names) - set(map_builders))
    if unknown_names:
        valid_names = ", ".join(map_builders)
        raise ValueError(f"Unknown map name(s): {', '.join(unknown_names)}. Choose from: {valid_names}.")
    if not selected_names:
        raise ValueError("Select at least one map name.")

    tile_override = {"tiles": tiles} if tiles is not None else {}
    maps = {
        name: map_builders[name](segments, **tile_override)
        for name in dict.fromkeys(selected_names)
    }
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for name, map_object in maps.items():
            map_object.save(str(save_dir / f"{name}.html"))
    return maps


def display_route_map_previews(maps: dict[str, folium.Map]) -> None:
    """Display a set of previews inline in a Jupyter notebook."""
    from IPython.display import Markdown, display

    for name, map_object in maps.items():
        display(Markdown(f"### {name.replace('_', ' ').title()}"))
        display(map_object)
