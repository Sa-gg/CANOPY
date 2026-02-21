"""
Generate synthetic NDVI raster data for demonstration.

Creates two GeoTIFF files in the same CRS and extent as the existing
Latest_Deforestation_Alert_NNNP.tif (EPSG:32651, UTM Zone 51N):

  - ndvi_baseline.tif  : Simulated "healthy forest" NDVI (earlier date)
  - ndvi_current.tif   : Simulated "current" NDVI with deforestation patches

NDVI values are float32 in range [-1, 1].
"""

import numpy as np
import rasterio
from rasterio.transform import from_bounds

# ---------------------------------------------------------------------------
# Spatial parameters  (matching the existing alert raster)
# ---------------------------------------------------------------------------
LEFT, BOTTOM, RIGHT, TOP = 456240.0, 1171750.0, 521880.0, 1227070.0
CRS = "EPSG:32651"

# Down-sample for speed; ~100 m pixels instead of ~10 m
WIDTH = 656
HEIGHT = 553
TRANSFORM = from_bounds(LEFT, BOTTOM, RIGHT, TOP, WIDTH, HEIGHT)

PIXEL_AREA_M2 = ((RIGHT - LEFT) / WIDTH) * ((TOP - BOTTOM) / HEIGHT)  # ~10 000 m²

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Baseline NDVI – mostly dense vegetation (0.5–0.9) with water/roads
# ---------------------------------------------------------------------------
baseline = np.random.uniform(0.55, 0.90, (HEIGHT, WIDTH)).astype(np.float32)

# Add smooth spatial structure (Gaussian blur approximation via averaging)
for _ in range(5):
    baseline[1:, :] = 0.7 * baseline[1:, :] + 0.3 * baseline[:-1, :]
    baseline[:, 1:] = 0.7 * baseline[:, 1:] + 0.3 * baseline[:, :-1]

# Add a river corridor (low NDVI)
river_col = WIDTH // 3
baseline[:, river_col - 3 : river_col + 3] = np.random.uniform(
    -0.1, 0.1, (HEIGHT, 6)
).astype(np.float32)

# ---------------------------------------------------------------------------
# 2. Current NDVI – introduce deforestation patches
# ---------------------------------------------------------------------------
current = baseline.copy()

def add_deforestation_patch(arr, row, col, h, w, severity=0.15):
    """Burn a rectangular low-NDVI patch into the array."""
    r1, r2 = max(0, row), min(HEIGHT, row + h)
    c1, c2 = max(0, col), min(WIDTH, col + w)
    arr[r1:r2, c1:c2] = np.random.uniform(
        severity - 0.05, severity + 0.10, (r2 - r1, c2 - c1)
    ).astype(np.float32)

# Several deforestation patches of varying size
patches = [
    (120, 400, 40, 50, 0.10),   # large clearcut
    (300, 150, 25, 30, 0.15),   # medium patch
    (80,  500, 15, 20, 0.20),   # small degradation
    (450, 250, 35, 45, 0.12),   # large clearcut
    (200, 50,  20, 25, 0.18),   # medium patch
    (380, 520, 10, 12, 0.22),   # small patch
    (500, 100, 18, 22, 0.14),   # edge patch
]

for r, c, h, w, sev in patches:
    add_deforestation_patch(current, r, c, h, w, sev)

# Add general noise / slight degradation across the scene
current += np.random.normal(0, 0.02, current.shape).astype(np.float32)
current = np.clip(current, -1.0, 1.0)

# ---------------------------------------------------------------------------
# 3. Write GeoTIFFs
# ---------------------------------------------------------------------------
profile = {
    "driver": "GTiff",
    "dtype": "float32",
    "width": WIDTH,
    "height": HEIGHT,
    "count": 1,
    "crs": CRS,
    "transform": TRANSFORM,
    "nodata": -9999.0,
    "compress": "deflate",
}

for fname, data in [("ndvi_baseline.tif", baseline), ("ndvi_current.tif", current)]:
    with rasterio.open(fname, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(ns="NDVI", description=f"Synthetic {fname}")
    print(f"  ✓ {fname}  ({data.shape[1]}x{data.shape[0]}, "
          f"min={data.min():.3f}, max={data.max():.3f})")

print(f"\nPixel size ≈ {PIXEL_AREA_M2:.0f} m²  |  Extent covers "
      f"{(RIGHT-LEFT)/1000:.1f} × {(TOP-BOTTOM)/1000:.1f} km")
print("Done – files ready for deforestation analysis.")
