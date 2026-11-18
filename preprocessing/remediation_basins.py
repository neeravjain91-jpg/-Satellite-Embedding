"""
preprocessing/remediation_basins.py

Single canonical, mutually exclusive, exhaustive sub-basin partition for the
North Indian Ocean study domain (5.00-30.00 N, 45.00-105.00 E, 0.25 deg grid).

Resolves the adversarial review finding MAJ-03 (three conflicting 77.0/77.5/80.0 E
and lat<=23/25/30 N sub-basin definitions across scripts, tables, and figures).

Canonical Definition (v1.0, Remediation):
- Domain:        lat in [5.00, 30.00] N, lon in [45.00, 105.00] E
- Arabian Sea:   lat in [5.00, 30.00] N, lon in [45.00, 77.50] E  (lon <= 77.50)
- Bay of Bengal: lat in [5.00, 30.00] N, lon in (77.50, 105.00] E (lon >  77.50)

Properties enforced programmatically:
1. Mutually exclusive: Arabian Sea AND Bay of Bengal == empty set (0 overlap).
2. Exhaustive over canonical domain: Arabian Sea OR Bay of Bengal == 100% of
   domain points (0 unassigned cells within [5, 30] N x [45, 105] E).
"""

import numpy as np
from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS

DOMAIN_LAT_MIN = 5.0
DOMAIN_LAT_MAX = 30.0
DOMAIN_LON_MIN = 45.0
DOMAIN_LON_MAX = 105.0
SUBBASIN_SPLIT_LON = 77.5

BASIN_DEFINITIONS = {
    "arabian_sea": {
        "name": "Arabian Sea",
        "lat_bounds": [DOMAIN_LAT_MIN, DOMAIN_LAT_MAX],
        "lon_bounds": [DOMAIN_LON_MIN, SUBBASIN_SPLIT_LON],
        "lon_rule": "45.00 <= lon <= 77.50",
        "lat_rule": "5.00 <= lat <= 30.00",
    },
    "bay_of_bengal": {
        "name": "Bay of Bengal",
        "lat_bounds": [DOMAIN_LAT_MIN, DOMAIN_LAT_MAX],
        "lon_bounds": [SUBBASIN_SPLIT_LON, DOMAIN_LON_MAX],
        "lon_rule": "77.50 < lon <= 105.00",
        "lat_rule": "5.00 <= lat <= 30.00",
    },
}


def get_basin_masks(lats, lons):
    """
    Returns mutually exclusive boolean masks for Arabian Sea and Bay of Bengal
    over any aligned 1D/ND arrays of latitude and longitude coordinates.
    """
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    in_domain = (
        (lats_arr >= DOMAIN_LAT_MIN - 1e-9)
        & (lats_arr <= DOMAIN_LAT_MAX + 1e-9)
        & (lons_arr >= DOMAIN_LON_MIN - 1e-9)
        & (lons_arr <= DOMAIN_LON_MAX + 1e-9)
    )
    as_mask = in_domain & (lons_arr <= SUBBASIN_SPLIT_LON + 1e-9)
    bob_mask = in_domain & (lons_arr > SUBBASIN_SPLIT_LON + 1e-9)

    # Hard invariant: zero overlap
    assert not np.any(as_mask & bob_mask), "Basin masks overlap!"
    # Hard invariant: exhaustive over in-domain points
    assert np.array_equal(as_mask | bob_mask, in_domain), "Unassigned in-domain points detected!"
    return as_mask, bob_mask


def get_canonical_grid_basin_masks(geo_ocean_mask=None):
    """
    Returns 2D [101, 241] mutually exclusive basin masks on the canonical grid,
    plus summary cell counts (optionally intersected with geo_ocean_mask).
    """
    lat_grid, lon_grid = np.meshgrid(CANONICAL_LATS, CANONICAL_LONS, indexing="ij")
    as_2d, bob_2d = get_basin_masks(lat_grid, lon_grid)

    summary = {
        "split_longitude_deg_e": SUBBASIN_SPLIT_LON,
        "total_grid_cells": int(as_2d.size),
        "grid_arabian_sea_cells": int(as_2d.sum()),
        "grid_bay_of_bengal_cells": int(bob_2d.sum()),
        "grid_overlap_cells": int((as_2d & bob_2d).sum()),
        "grid_unassigned_cells": int((~(as_2d | bob_2d)).sum()),
    }
    if geo_ocean_mask is not None:
        geo = np.asarray(geo_ocean_mask, dtype=bool)
        as_oc = as_2d & geo
        bob_oc = bob_2d & geo
        summary.update({
            "ocean_total_cells": int(geo.sum()),
            "ocean_arabian_sea_cells": int(as_oc.sum()),
            "ocean_bay_of_bengal_cells": int(bob_oc.sum()),
            "ocean_overlap_cells": int((as_oc & bob_oc).sum()),
            "ocean_unassigned_cells": int((geo & ~(as_oc | bob_oc)).sum()),
        })
        return as_oc, bob_oc, summary
    return as_2d, bob_2d, summary
