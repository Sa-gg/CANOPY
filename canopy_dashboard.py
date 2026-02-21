#!/usr/bin/env python3
"""
CANOPY – Deforestation Monitoring Dashboard (standalone script)

Generates an interactive HTML map from NDVI GeoTIFF rasters.
Run:  python canopy_dashboard.py [--current FILE] [--baseline FILE] [--threshold 0.4]

Output: canopy_dashboard.html  (open in any browser)
"""

import argparse
import base64
import os
import sys
from io import BytesIO

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.warp import transform as warp_transform
from scipy.ndimage import label as ndimage_label

import folium
from folium.plugins import MiniMap, MousePosition, MeasureControl
from branca.colormap import LinearColormap
import matplotlib.pyplot as plt
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="CANOPY – Generate a deforestation monitoring dashboard from NDVI rasters."
    )
    p.add_argument("--current", default="ndvi_current.tif",
                   help="Path to current NDVI GeoTIFF (default: ndvi_current.tif)")
    p.add_argument("--baseline", default=None,
                   help="Path to baseline NDVI GeoTIFF for change detection (optional)")
    p.add_argument("--threshold", type=float, default=0.4,
                   help="NDVI threshold – pixels below this are flagged (default: 0.4)")
    p.add_argument("--drop", type=float, default=0.25,
                   help="Minimum NDVI drop from baseline to flag (default: 0.25)")
    p.add_argument("--min-patch", type=int, default=4,
                   help="Minimum connected pixels to keep a patch (default: 4)")
    p.add_argument("--output", default="canopy_dashboard.html",
                   help="Output HTML file (default: canopy_dashboard.html)")
    p.add_argument("--zoom", type=int, default=11,
                   help="Initial map zoom level (default: 11)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
def load_raster(path: str) -> tuple:
    """Return (data_array, transform, crs, bounds_wgs84)."""
    src = rasterio.open(path)
    data = src.read(1).astype(np.float32)
    if src.nodata is not None:
        data[data == src.nodata] = np.nan
    bounds_wgs84 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return data, src.transform, src.crs, bounds_wgs84


# ─────────────────────────────────────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────────────────────────────────────
def detect_deforestation(ndvi_current, ndvi_baseline, threshold, drop_threshold, min_patch):
    mask = ndvi_current < threshold

    ndvi_drop = None
    if ndvi_baseline is not None:
        ndvi_drop = ndvi_baseline - ndvi_current
        mask = mask | (ndvi_drop > drop_threshold)

    mask[np.isnan(ndvi_current)] = False

    structure = np.ones((3, 3), dtype=int)
    labelled, n = ndimage_label(mask, structure=structure)

    # Remove small patches
    sizes = np.bincount(labelled.ravel())
    for i in np.where(sizes < min_patch)[0]:
        labelled[labelled == i] = 0
    mask = labelled > 0
    labelled, n = ndimage_label(mask, structure=structure)

    return mask, labelled, n, ndvi_drop


def compute_patch_stats(labelled, n, ndvi_current, ndvi_drop, transform, crs, pixel_area_ha):
    stats = []
    for pid in range(1, n + 1):
        pmask = labelled == pid
        rows, cols = np.where(pmask)
        n_px = len(rows)
        cr, cc = int(rows.mean()), int(cols.mean())
        cx, cy = rasterio.transform.xy(transform, cr, cc)
        lons, lats = warp_transform(crs, "EPSG:4326", [cx], [cy])
        mean_ndvi = float(np.nanmean(ndvi_current[pmask]))
        min_ndvi = float(np.nanmin(ndvi_current[pmask]))
        drop = float(np.nanmean(ndvi_drop[pmask])) if ndvi_drop is not None else None

        stats.append({
            "id": pid, "lat": lats[0], "lon": lons[0],
            "area_ha": round(n_px * pixel_area_ha, 2),
            "pixels": n_px,
            "mean_ndvi": round(mean_ndvi, 3),
            "min_ndvi": round(min_ndvi, 3),
            "ndvi_drop": round(drop, 3) if drop is not None else "N/A",
        })
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Map building
# ─────────────────────────────────────────────────────────────────────────────
def build_map(ndvi_current, deforestation_mask, patch_stats,
              bounds_wgs84, pixel_area_ha, num_features,
              zoom_start=11):

    lon_min, lat_min, lon_max, lat_max = bounds_wgs84
    center = [(lat_min + lat_max) / 2, (lon_min + lon_max) / 2]

    m = folium.Map(location=center, zoom_start=zoom_start,
                   tiles=None, control_scale=True)

    # Base layers
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite (Esri)", overlay=False
    ).add_to(m)
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="OpenTopoMap", name="Terrain", overlay=False
    ).add_to(m)

    # ── NDVI overlay ──────────────────────────────────────────────────
    ndvi_norm = np.clip((ndvi_current + 0.1) / 1.0, 0, 1)
    cmap = plt.colormaps.get_cmap("RdYlGn")
    ndvi_rgba = (cmap(ndvi_norm) * 255).astype(np.uint8)
    ndvi_rgba[np.isnan(ndvi_current), 3] = 0
    ndvi_rgba[~np.isnan(ndvi_current), 3] = 180

    img = Image.fromarray(ndvi_rgba, "RGBA")
    buf = BytesIO()
    img.save(buf, format="PNG")

    folium.raster_layers.ImageOverlay(
        image=f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}",
        bounds=[[lat_min, lon_min], [lat_max, lon_max]],
        opacity=0.85, name="🟢 NDVI Layer", interactive=False, zindex=1,
    ).add_to(m)

    # ── Deforestation overlay ─────────────────────────────────────────
    d_rgba = np.zeros((*deforestation_mask.shape, 4), dtype=np.uint8)
    d_rgba[deforestation_mask, :] = [220, 30, 30, 180]

    img2 = Image.fromarray(d_rgba, "RGBA")
    buf2 = BytesIO()
    img2.save(buf2, format="PNG")

    folium.raster_layers.ImageOverlay(
        image=f"data:image/png;base64,{base64.b64encode(buf2.getvalue()).decode()}",
        bounds=[[lat_min, lon_min], [lat_max, lon_max]],
        opacity=0.9, name="🔴 Deforestation Alerts", interactive=False, zindex=2,
    ).add_to(m)

    # ── Alert markers ─────────────────────────────────────────────────
    alert_group = folium.FeatureGroup(name="📍 Alert Details (click)", show=True)
    for p in patch_stats:
        severity = ("🔴 HIGH" if p["mean_ndvi"] < 0.2 else
                    "🟠 MEDIUM" if p["mean_ndvi"] < 0.3 else "🟡 LOW")
        popup_html = f"""
        <div style="font-family:Arial,sans-serif;width:240px;font-size:13px;">
          <h4 style="margin:2px 0 6px;color:#B22222;">⚠ Deforestation Alert #{p['id']}</h4>
          <table style="width:100%;border-collapse:collapse;">
            <tr><td style="padding:3px;"><b>Severity</b></td><td>{severity}</td></tr>
            <tr><td style="padding:3px;"><b>Area</b></td><td>{p['area_ha']} ha</td></tr>
            <tr><td style="padding:3px;"><b>Pixels</b></td><td>{p['pixels']}</td></tr>
            <tr><td style="padding:3px;"><b>Mean NDVI</b></td><td>{p['mean_ndvi']}</td></tr>
            <tr><td style="padding:3px;"><b>Min NDVI</b></td><td>{p['min_ndvi']}</td></tr>
            <tr><td style="padding:3px;"><b>NDVI Drop</b></td><td>{p['ndvi_drop']}</td></tr>
            <tr><td style="padding:3px;"><b>Lat</b></td><td>{p['lat']:.5f}°</td></tr>
            <tr><td style="padding:3px;"><b>Lon</b></td><td>{p['lon']:.5f}°</td></tr>
          </table>
        </div>
        """
        icon_color = ("red" if p["mean_ndvi"] < 0.2 else
                      "orange" if p["mean_ndvi"] < 0.3 else "beige")
        folium.Marker(
            location=[p["lat"], p["lon"]],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"Alert #{p['id']} – {p['area_ha']} ha ({severity})",
            icon=folium.Icon(color=icon_color, icon="exclamation-triangle", prefix="fa"),
        ).add_to(alert_group)
    alert_group.add_to(m)

    # ── Controls ──────────────────────────────────────────────────────
    folium.LayerControl(collapsed=False).add_to(m)
    MiniMap(toggle_display=True).add_to(m)
    MousePosition(position="bottomleft", separator=" | ",
                  prefix="Cursor:", num_digits=5).add_to(m)
    MeasureControl(position="bottomright").add_to(m)

    # ── Legend / colormap ─────────────────────────────────────────────
    LinearColormap(
        colors=["#8B0000", "#FF4500", "#FFD700", "#ADFF2F", "#228B22", "#006400"],
        vmin=-0.1, vmax=0.9, caption="NDVI"
    ).add_to(m)

    # ── Title banner ──────────────────────────────────────────────────
    total_ha = deforestation_mask.sum() * pixel_area_ha
    n_high = sum(1 for p in patch_stats if p["mean_ndvi"] < 0.2)
    n_med  = sum(1 for p in patch_stats if 0.2 <= p["mean_ndvi"] < 0.3)
    n_low  = sum(1 for p in patch_stats if p["mean_ndvi"] >= 0.3)

    m.get_root().html.add_child(folium.Element("""
    <div style="position:fixed;top:10px;left:60px;z-index:9999;
                background:rgba(255,255,255,0.92);padding:10px 20px;
                border-radius:8px;border:2px solid #228B22;
                box-shadow:2px 2px 6px rgba(0,0,0,0.3);
                font-family:Arial,sans-serif;">
        <span style="font-size:18px;font-weight:bold;color:#228B22;">🌿 CANOPY</span>
        <span style="font-size:13px;color:#555;"> – Deforestation Monitoring Dashboard</span><br>
        <span style="font-size:11px;color:#888;">Toggle layers · Click markers · Use ruler to measure</span>
    </div>
    """))

    m.get_root().html.add_child(folium.Element(f"""
    <div style="position:fixed;bottom:30px;left:10px;z-index:9999;
                background:rgba(255,255,255,0.92);padding:12px 16px;
                border-radius:8px;border:1px solid #ccc;
                box-shadow:2px 2px 6px rgba(0,0,0,0.2);
                font-family:Arial,sans-serif;font-size:12px;">
        <b style="font-size:13px;">📊 Summary</b><br>
        Patches: <b>{num_features}</b><br>
        Total area: <b>{total_ha:,.1f} ha</b><br>
        🔴 High: <b>{n_high}</b> · 🟠 Med: <b>{n_med}</b> · 🟡 Low: <b>{n_low}</b>
    </div>
    """))

    return m


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Validate input
    if not os.path.isfile(args.current):
        sys.exit(f"ERROR: File not found: {args.current}")

    print("🌿 CANOPY – Deforestation Monitoring Dashboard")
    print("=" * 50)

    # Load rasters
    print(f"Loading current NDVI: {args.current}")
    ndvi_current, transform, crs, bounds_wgs84 = load_raster(args.current)

    ndvi_baseline = None
    baseline_path = args.baseline
    if baseline_path is None:
        # Auto-detect baseline if not specified
        candidates = ["ndvi_baseline.tif", "baseline.tif"]
        for c in candidates:
            if os.path.isfile(c):
                baseline_path = c
                break

    if baseline_path and os.path.isfile(baseline_path):
        print(f"Loading baseline NDVI: {baseline_path}")
        ndvi_baseline, _, _, _ = load_raster(baseline_path)
    else:
        print("No baseline raster – using absolute threshold only.")

    pixel_w = abs(transform.a)
    pixel_h = abs(transform.e)
    pixel_area_ha = (pixel_w * pixel_h) / 10_000

    # Detect
    print(f"\nDetecting deforestation (NDVI < {args.threshold}, "
          f"drop > {args.drop}, min patch = {args.min_patch} px)...")
    mask, labelled, n, ndvi_drop = detect_deforestation(
        ndvi_current, ndvi_baseline, args.threshold, args.drop, args.min_patch
    )

    total_ha = mask.sum() * pixel_area_ha
    print(f"  → {n} patches found, {total_ha:,.1f} ha total")

    # Stats
    stats = compute_patch_stats(labelled, n, ndvi_current, ndvi_drop,
                                transform, crs, pixel_area_ha)

    # Build map
    print("\nBuilding interactive map...")
    m = build_map(ndvi_current, mask, stats, bounds_wgs84,
                  pixel_area_ha, n, args.zoom)

    # Save
    m.save(args.output)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\n✓ Dashboard saved: {os.path.abspath(args.output)}")
    print(f"  Size: {size_mb:.1f} MB")
    print(f"  Open in any web browser – no Python required!")


if __name__ == "__main__":
    main()
