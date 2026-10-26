import requests

cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"

for short_name in [
    "OSCAR_L4_OC_FINAL_V2.0",
    "OSCAR_L4_OC_INTERIM_V2.0",
    "OSCAR_L4_OC_NRT_V2.0",
    "CCMP_WIND_VECTOR_L4_V3.0",
    "CCMP_RT_WIND_VECTOR_L4_V3.0",
    "CCMP_WIND_VECTOR_L4_V3.1",
    "CCMP_WIND_VECTOR_L4_V2.0"
]:
    params = {
        "short_name": short_name,
        "temporal": "2021-01-01T00:00:00Z,2021-01-10T23:59:59Z",
        "page_size": 5
    }
    try:
        r = requests.get(cmr_url, params=params, timeout=15)
        if r.status_code == 200:
            feed = r.json().get("feed", {})
            total = feed.get("hits", 0)
            entries = feed.get("entry", [])
            print(f"ShortName: {short_name:30s} | 2021 Hits: {total}")
            if entries:
                print(f"  First granule: {entries[0].get('title')}")
                for link in entries[0].get("links", []):
                    if "data#" in link.get("rel", ""):
                        print(f"  Download URL: {link.get('href')}")
                        break
        else:
            print(f"ShortName: {short_name:30s} | HTTP Error {r.status_code}")
    except Exception as e:
        print(f"ShortName: {short_name:30s} | Error: {e}")
