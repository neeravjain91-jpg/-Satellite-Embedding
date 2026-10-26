import copernicusmarine
import pandas as pd
import datetime

datasets = [
    ("GLORYS", "cmems_mod_glo_phy_my_0.083deg_P1D-m", "thetao"),
    ("OSTIA", "METOFFICE-GLO-SST-L4-REP-OBS-SST", "analysed_sst"),
    ("SSS", "cmems_obs-mob_glo_phy-sss_my_multi_P1D", "sos"),
    ("DUACS", "c3s_obs-sl_glo_phy-ssh_my_twosat-l4-duacs-0.25deg_P1D", "sla")
]

for label, ds_id, vname in datasets:
    print(f"\nChecking {label} ({ds_id})...")
    try:
        cat = copernicusmarine.describe(dataset_id=ds_id)
        found = False
        for p in cat.products:
            for ds in p.datasets:
                if ds.dataset_id == ds_id:
                    for v in ds.versions:
                        for part in v.parts:
                            for s in part.services:
                                for var in s.variables:
                                    if var.short_name == vname:
                                        for c in var.coordinates:
                                            if hasattr(c, "coordinate_id") and c.coordinate_id == "time":
                                                t_min = pd.to_datetime(c.minimum_value, unit="ms")
                                                t_max = pd.to_datetime(c.maximum_value, unit="ms")
                                                print(f"  {label} Time Range: {t_min.strftime('%Y-%m-%d')} to {t_max.strftime('%Y-%m-%d')}")
                                                found = True
                                                break
                                        if found: break
                                if found: break
                            if found: break
                        if found: break
        if not found:
            print(f"  {label}: Could not parse time coordinate.")
    except Exception as e:
        print(f"  {label} Error: {e}")
