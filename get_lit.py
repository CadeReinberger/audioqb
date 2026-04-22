"""Download the 1000 most recent college 2-dot literature tossups via the qbreader API."""

import json
import time
import urllib.request
import urllib.parse
from collections import defaultdict

BASE_URL = "https://www.qbreader.org/api"

PARAMS = {
    "questionType": "tossup",
    "searchType": "all",
    "queryString": "",
    "categories": "Literature",
    "difficulties": "7",  # two-dot
    "maxReturnLength": "500",
}


def fetch_page(page: int) -> list[dict]:
    params = {**PARAMS, "tossupPagination": str(page)}
    url = f"{BASE_URL}/query?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url) as r:
        data = json.loads(r.read())
    return data["tossups"]["questionArray"]


def main():
    tossups = []
    for page in (1, 2):
        print(f"Fetching page {page}...")
        batch = fetch_page(page)
        tossups.extend(batch)
        print(f"  Got {len(batch)} tossups (total so far: {len(tossups)})")
        if page < 2:
            time.sleep(0.1)

    results: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for t in tossups:
        set_name = t["set"]["name"]
        packet_num = t["packet"]["number"]
        results[set_name][packet_num].append({
            "question_number": t.get("number"),
            "question": t.get("question_sanitized", ""),
            "answer": t.get("answer_sanitized", ""),
        })

    for set_data in results.values():
        for packet_qs in set_data.values():
            packet_qs.sort(key=lambda q: q["question_number"] or 0)

    serializable = {
        set_name: {str(pnum): qs for pnum, qs in sorted(packet_data.items())}
        for set_name, packet_data in sorted(
            results.items(), key=lambda kv: kv[1] and min(kv[1].keys()), reverse=True
        )
    }

    output_path = "lit_qs.json"
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"\nDone. {len(tossups)} tossups across {len(serializable)} sets saved to {output_path}")


if __name__ == "__main__":
    main()
