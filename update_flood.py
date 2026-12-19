#!/usr/bin/env python3
"""
Daily Sentinel-1 flood detection for the Lower Shire (Malawi).
Uses Microsoft Planetary Computer STAC + stackstac + Otsu threshold on VH.
Writes latest_flood.geojson in EPSG:4326.
"""

import json
import datetime
import numpy as np
import planetary_computer
import pystac_client
import stackstac
import rasterio.features
import rasterio.transform
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

# ---------- CONFIG ----------
STAC_URL      = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION    = "sentinel-1-rtc"
AOI_BBOX      = [34.3, -17.0, 35.5, -15.8]   # [lon_min, lat_min, lon_max, lat_max]
RESOLUTION    = 100                           # metres; 100 m is fast & reliable
MAX_DAYS_BACK = 14
OUTPUT        = "latest_flood.geojson"

def otsu_threshold(values, nbins=256, value_range=(-30, 0)):
    """Simple Otsu threshold on a 1-D array."""
    hist, edges = np.histogram(values, bins=nbins, range=value_range)
    centres = (edges[:-1] + edges[1:]) / 2
    hist = hist.astype(float) / hist.sum()
    omega = np.cumsum(hist)
    mu    = np.cumsum(hist * centres)
    mu_t  = mu[-1]
    sigma = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return centres[np.argmax(sigma)]

def main():
    catalog = pystac_client.Client.open(
        STAC_URL, modifier=planetary_computer.sign_inplace
    )
    end   = datetime.datetime.utcnow()
    start = end - datetime.timedelta(days=MAX_DAYS_BACK)

    search = catalog.search(
        collections=[COLLECTION],
        bbox=AOI_BBOX,
        datetime=f"{start:%Y-%m-%d}/{end:%Y-%m-%d}",
        limit=10,
        sortby=[{"field": "datetime", "direction": "desc"}],
    )
    items = [i for i in search.items() if "vh" in i.assets]

    if not items:
        print("No Sentinel-1 RTC items with VH found in the last", MAX_DAYS_BACK, "days.")
        return

    item = items[0]
    print(f"Using item {item.id}  ({item.datetime})")

     stack = stackstac.stack(
        [item],
        assets=["vh"],
        epsg=4326,
        resolution=RESOLUTION,
        bounds_latlon=AOI_BBOX,
        dtype=np.float32,
        fill_value=np.nan,
        rescale=False, 
    )
    vh = stack.sel(band="vh").isel(time=0).compute().values

    # Convert linear gamma0 to dB if needed
    if np.nanmax(vh) < 1.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            vh_db = 10 * np.log10(vh)
    else:
        vh_db = vh

    vh_db = np.where(np.isfinite(vh_db), vh_db, np.nan)
    valid = vh_db[np.isfinite(vh_db)]
    if valid.size == 0:
        print("No valid pixels.")
        return

    thr = otsu_threshold(valid)
    print(f"Otsu threshold: {thr:.2f} dB")

    water = (vh_db < thr) & np.isfinite(vh_db)

    height, width = water.shape
    transform = rasterio.transform.from_bounds(
        AOI_BBOX[0], AOI_BBOX[1], AOI_BBOX[2], AOI_BBOX[3], width, height
    )

    polygons = [
        shape(geom)
        for geom, val in rasterio.features.shapes(water.astype(np.uint8), transform=transform)
        if val == 1
    ]

    if not polygons:
        print("No flood polygons detected.")
        return

    merged = unary_union(polygons).simplify(0.0001, preserve_topology=True)

    features = []
    detection_date = item.datetime.strftime("%Y-%m-%d")
    geoms = merged.geoms if hasattr(merged, "geoms") else [merged]

    for poly in geoms:
        if poly.is_empty:
            continue
        features.append({
            "type": "Feature",
            "properties": {
                "source": "satellite",
                "detection_date": detection_date,
                "satellite": "Sentinel-1 RTC",
                "item_id": item.id,
            },
            "geometry": mapping(poly),
        })

    with open(OUTPUT, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)

    print(f"Wrote {len(features)} polygon(s) to {OUTPUT}")

if __name__ == "__main__":
    main()
