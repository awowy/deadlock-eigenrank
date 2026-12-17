"""
fetch_data.py
=============
Download the data used in the paper from the public Deadlock API
(https://api.deadlock-api.com) and save it as JSON files in ./data/.

Only the Python standard library is used, so the script runs anywhere:

    python fetch_data.py

Datasets (all from the same 30-day window, 17 Nov 2026 - 17 Dec 2026 UTC):
  heroes.json         hero id -> name
  ranks.json          rank tier -> name
  counters_all.json   hero-vs-enemy-hero results, every ranked badge
  counters_low.json   same, average match badge <= 56 (Initiate .. Mystic)
  counters_high.json  same, average match badge >= 81 (Oracle .. Eternus)
  hero_stats.json     overall wins / matches of every hero (all badges)
"""

import json
import os
import time
import urllib.request

API = "https://api.deadlock-api.com"
WINDOW = {"min_unix_timestamp": 1794873600,   # 2026-11-17 00:00:00 UTC
          "max_unix_timestamp": 1797465600}   # 2026-12-17 00:00:00 UTC

COUNTER_QUERIES = {
    # same_lane_filter=false: count every match in which the two heroes were
    # on opposite teams, not only matches where they shared a lane.
    "all":  {},
    "low":  {"max_average_badge": 56},
    "high": {"min_average_badge": 81},
}

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def get_json(path: str, params: dict | None = None):
    query = "&".join(f"{k}={v}" for k, v in (params or {}).items())
    url = f"{API}{path}" + (f"?{query}" if query else "")
    req = urllib.request.Request(url, headers={"User-Agent": "IF2123-makalah"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:                       # noqa: BLE001
            print(f"  retry {attempt + 1}/5 after error: {exc}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}")


def save(name: str, obj) -> None:
    with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print(f"  saved data/{name}")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Downloading hero and rank assets ...")
    save("heroes.json", get_json("/v1/assets/heroes", {"only_active": "true"}))
    save("ranks.json", get_json("/v1/assets/ranks"))

    for key, extra in COUNTER_QUERIES.items():
        print(f"Downloading hero counter stats ({key}) ...")
        params = {"same_lane_filter": "false", "min_matches": 1, **WINDOW, **extra}
        save(f"counters_{key}.json",
             get_json("/v1/analytics/hero-counter-stats", params))

    print("Downloading overall hero stats ...")
    save("hero_stats.json",
         get_json("/v1/analytics/hero-stats", {**WINDOW, "min_average_badge": 1}))

    meta = {"api": API, "window_utc": ["2026-11-17", "2026-12-17"],
            "counter_queries": COUNTER_QUERIES,
            "downloaded_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    save("meta.json", meta)
    print("Done.")


if __name__ == "__main__":
    main()
