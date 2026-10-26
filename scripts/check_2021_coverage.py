import copernicusmarine

dataset_ids = [
    "cmems_mod_glo_phy_my_0.083deg_P1D-m",
    "cmems_mod_glo_phy-thetao_my_0.083deg_P1D-m",
    "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
    "cmems_obs-mob_glo_phy-sss_my_multi_P1D",
    "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.25deg_P1D"
]

print("=== CHECKING COPERNICUS MARINE DATASETS TEMPORAL EXTENT ===")
for ds_id in dataset_ids:
    try:
        desc = copernicusmarine.describe(dataset_id=ds_id)
        # Try to find time range
        print(f"\nDataset: {ds_id}")
        if isinstance(desc, dict):
            print("  Title:", desc.get("title"))
            print("  Time extent:", desc.get("time_extent"))
            print("  Variables:", list(desc.get("variables", {}).keys()) if isinstance(desc.get("variables"), dict) else None)
        else:
            print("  Returned:", type(desc))
    except Exception as e:
        print(f"\nDataset: {ds_id}\n  Error: {e}")
