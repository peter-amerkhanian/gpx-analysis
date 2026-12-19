# gpx-analysis

This repo turns curated GPX rides into a published Quarto site of BART-accessible route notes, maps, and comparison tables.

The project has three layers:

- `gpx_analysis/` is the Python package that parses GPX tracks, computes route metrics, classifies ride hazards, enriches segments with local OpenStreetMap data, and prepares site-facing outputs.
- `routes.yml` is the manifest that defines which routes are included in the site.
- `quarto/` and `docs/` are the publishing layers: generated Quarto source lives in `quarto/`, and rendered site output is written to `docs/`.

## End-To-End Flow

The main build path is:

1. Add or update GPX files under `gpx_data/`.
2. Register each published route in `routes.yml` with a `source` and optional metadata like title, reverse direction, Strava link, and images.
3. Run `build_quarto_data.py`.
4. The build script loads the manifest, analyzes each GPX route, writes per-route data artifacts into `quarto/data/routes/<slug>/`, and regenerates the Quarto pages and navbar config.
5. Quarto renders the generated site from `quarto/` into `docs/`.

In code, `build_quarto_data.py` orchestrates the pipeline:

- `gpx_analysis.io.read_simple_gpx()` parses GPX track points into a flat DataFrame.
- `gpx_analysis.physics.compute_step_metrics()` computes per-step distance, elevation delta, grade, bearing, and turn signals.
- `gpx_analysis.physics.compute_coast_speed()` estimates per-step coasting speed from the grade and distance metrics.
- `gpx_analysis.geo.points_to_segments()` converts points into route segments.
- `gpx_analysis.geo.enrich_segments_with_osm_edges()` matches route segments to a locally cached Bay Area OSM network and adds attributes like `osm_highway`, `osm_name`, and `road_type`.
- `gpx_analysis.geo.enrich_segments_with_mtc_streets()` matches route segments to local MTC Vital Signs road-quality data.
- `gpx_analysis.hazards.detect_hazards()` labels each enriched segment with ride/hazard categories.
- `gpx_analysis.chunks.detect_chunks()` groups enriched segments into sustained climb/rest chunks.
- `gpx_analysis.descent_chunks.detect_descent_chunks()` groups sustained fast descents from `coast_speed_mph`.
- `gpx_analysis.geo.add_bart_station()` finds the nearest BART station to the start and end of each route.
- `gpx_analysis.reporting.aggregate_by_hazard()` summarizes route distance by hazard class.
- `gpx_analysis.viz.make_grade_map()`, `make_chunk_map()`, `make_road_quality_map()`, and `make_route_overview_map()` build the embedded Folium maps.
- `gpx_analysis.site.data.build_route()` writes the data bundle for each route.
- `gpx_analysis.site.render.*` regenerates route pages, the dashboard page, and `_quarto.yml`.

## Data Pipeline Outputs

For each route slug, the build writes a folder under `quarto/data/routes/<slug>/` containing:

- `summary.json`: route metadata, total distance, climbing, max elevation, and start/end coordinates and BART stations
- `hazards.json`: aggregate miles and percentages by hazard bucket
- `points.geojson`: per-point GPX data after analysis
- `segments.geojson`: per-segment geometry plus hazard and OSM enrichment columns
- `segments_enriched.geojson`: cached OSM/MTC-enriched segments reused by later builds; delete it to force fresh road-data matching
- `profile.svg`: route elevation profile
- `overview_map.html`: simple route overview map
- `map.html`: smooth grade map used as the main route map
- `descent_chunk_map.html`: descending chunk map
- `chunk_map.html`: climbing/ascent chunk map
- `road_quality_map.html`: MTC road-quality map

It also writes:

- `quarto/data/routes.json`: site-wide route index consumed by the dashboard
- `quarto/routes/*.qmd`: generated per-route Quarto pages
- `quarto/index.qmd`: generated routes dashboard page
- `quarto/_quarto.yml`: generated site navbar config

When you run Quarto, those generated sources render into `docs/`, which is the publishable static site.

## Repo Structure

- `gpx_analysis/`: reusable route-analysis package
- `gpx_analysis/geo/`: geospatial helpers for point/segment construction, BART lookup, OSM matching, MTC matching, and traffic-control lookup
- `gpx_analysis/viz/`: Folium map builders, display-column helpers, palettes, geometry helpers, and overlays
- `gpx_analysis/site/`: site-specific build helpers for route bundles, route tags, profiles, summaries, caching, and Quarto page generation
- `gpx_data/`: curated GPX source files
- `data/`: non-GPX reference data, including BART stations and the local OSM cache
- `quarto/`: generated Quarto source plus checked-in site assets
- `docs/`: rendered Quarto output
- `build_quarto_data.py`: main data/site generation script
- `download_bay_area_osm.py`: one-time or occasional builder for the local Bay Area OSM cache
- `routes.yml`: route manifest
- `sandbox.ipynb`: exploratory notebook for local analysis
- `DRAFT_coast_speed_openstax_explained.qmd`: standalone draft document, not part of the main route site

## Setup

This project uses `uv` and requires Python 3.12+.

```powershell
uv sync
```

## OSM Cache Prerequisite

Route enrichment depends on a local OpenStreetMap cache under `data/osm/`. If those parquet files are missing, route builds that need OSM enrichment will fail.

Build or refresh that cache with:

```powershell
uv run python download_bay_area_osm.py
```

That script downloads the configured Alameda and Contra Costa county network with OSMnx, writes GeoParquet node/edge files, and also creates tiled parquet shards so route-scoped reads stay fast.

## MTC Vital Signs Prerequisite

Road quality enrichment also depends on a local MTC Vital Signs streets file under `data/vital-signs/`.

Download the GeoJSON manually from:

`https://data.bayareametro.gov/dataset/Vital-Signs-Street-Pavement-Condition-Streets-and-/s7d2-ex4k/about_data`

Then place it at:

`data/vital-signs/Streets_and_Roads_2026.geojson`

If the source download has a different filename, rename it to match that exact path. The first time MTC street enrichment runs, the project will automatically convert that GeoJSON into `data/vital-signs/Streets_and_Roads_2026.parquet` for faster subsequent reads.

## Build Commands

Regenerate all route data and Quarto source:

```powershell
uv run build_quarto_data.py
```

Preview the site locally:

```powershell
uv run quarto preview quarto
```

For CSS or client-side behavior changes, leave `uv run quarto preview quarto` running and edit the checked-in Quarto files directly. For template or partial changes under `quarto/templates/` or `quarto/partials/`, rerun `uv run build_quarto_data.py` so the generated `.qmd` pages pick up the new layout.

Render the site into `docs/` without starting preview:

```powershell
uv run quarto render quarto
```

## Editing Guide

Edit these by hand:

- `routes.yml` to add, remove, rename, reverse, or annotate routes
- `gpx_data/*.gpx` to change the source rides
- `gpx_analysis/` when changing analysis logic, hazard rules, enrichment, or visual output
- `quarto/partials/*.qmd` for shared page structure and section layout
- `quarto/templates/*.j2` for page-level Quarto templates rendered by Python
- `quarto/styles.css` and `quarto/scripts/*` for presentation and client-side behavior
- checked-in assets under `quarto/images/` if you add route media

Treat these as generated artifacts:

- `quarto/routes/*.qmd`
- `quarto/index.qmd`
- `quarto/_quarto.yml`
- `quarto/data/**`
- `docs/**`

If you want a structural change to the route pages or dashboard to persist, prefer editing `quarto/templates/` and `quarto/partials/` first. Use `gpx_analysis/site/` when you need to change the data passed into those templates.

## Maps

Route pages currently render a Quarto tabset with:

- an overview map
- a smooth grade map
- a descent chunk map
- an ascent chunk map
- a street-quality map

The grade, descent chunk, and ascent chunk maps show gravel segments by default as a brown route-underlay layer that can be toggled in the layer control. The street-quality map does not show that gravel overlay by default, because gravel is already represented by the road-quality styling. Route-number markers are also a toggleable map layer.

## Route Manifest

`routes.yml` is the source of truth for published routes. Each route supports:

- `source`: GPX path relative to the repo root
- `title`: optional display title
- `reverse`: optional boolean to reverse point order before analysis
- `links.strava_effort`: optional external ride link shown on the route page
- `media.hero_image`: optional image path relative to `quarto/`
- `media.gallery`: optional list of image paths relative to `quarto/`

The slug is the source filename without its extension. For example, `gpx_data/OAK_Hills_Skyline_Loop.gpx` produces `OAK_Hills_Skyline_Loop`. Renaming the file changes the route URL.

The loader validates duplicate slugs, missing GPX files, and missing media files before the build continues.

## Route Tags

`route_tags.yml` defines named road or route sections that can be surfaced on the site when a route contains a long enough contiguous run. The callable helper `gpx_analysis.site.data.route_tag_segments_table()` returns the intermediate segment table used for those labels, which is useful for notebook debugging.

## Hazard Model

The current site build uses the default `simplified` hazard profile from `gpx_analysis.viz`.

Raw step-level classifications include things like:

- `steep_climb`
- `climb`
- `flat`
- `light_descent`
- `steep_descent`
- `ultra_steep_descent`
- `turn_on_descent`
- `turn_on_steep_descent`

For the published site, those are collapsed into:

- `steep_climb`
- `climb`
- `mellow`
- `descent`
- `danger_zone`

That simplified profile is used consistently for route summaries, tables, and Folium map colors.
