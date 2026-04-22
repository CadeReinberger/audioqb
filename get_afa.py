"""Download the 1000 most recent HS-difficulty auditory fine arts tossups via qbreader.

Pulls all Fine Arts tossups at difficulties 3 (HS Regs) and 4 (HS Hard), then
filters client-side for subcategory "Auditory Fine Arts" OR alternate_subcategory
in {Dance, Jazz, Musicals, Opera}, since the API's alternate_subcategories param
is currently broken (returns unfiltered results).
"""

import json
import time
import urllib.request
import urllib.parse
from collections import defaultdict

BASE_URL = "https://www.qbreader.org/api"
TARGET = 1000
PAGE_SIZE = 500
ALT_SUBCAT_TARGETS = {"Dance", "Jazz", "Musicals", "Opera"}


def fetch_page(page: int) -> tuple[int, list[dict]]:
    params = {
        "questionType": "tossup",
        "searchType": "all",
        "queryString": "",
        "categories": "Fine Arts",
        "difficulties": ["3", "4"],
        "maxReturnLength": str(PAGE_SIZE),
        "tossupPagination": str(page),
    }
    # urllib.parse.urlencode handles list values as repeated keys
    url = f"{BASE_URL}/query?{urllib.parse.urlencode(params, doseq=True)}"
    with urllib.request.urlopen(url) as r:
        data = json.loads(r.read())
    tossup_data = data["tossups"]
    return tossup_data["count"], tossup_data["questionArray"]


def is_target(t: dict) -> bool:
    return (
        t.get("subcategory") == "Auditory Fine Arts"
        or t.get("alternate_subcategory") in ALT_SUBCAT_TARGETS
    )


def main():
    collected = []
    page = 1

    total, first_batch = fetch_page(1)
    print(f"Total Fine Arts tossups at diff 3+4: {total} ({(total + PAGE_SIZE - 1) // PAGE_SIZE} pages)")

    for t in first_batch:
        if is_target(t):
            collected.append(t)
    print(f"Page 1: {len(first_batch)} fetched, {len(collected)} kept")

    while len(collected) < TARGET:
        page += 1
        _, batch = fetch_page(page)
        if not batch:
            print("No more results.")
            break
        before = len(collected)
        for t in batch:
            if is_target(t):
                collected.append(t)
        print(f"Page {page}: {len(batch)} fetched, {len(collected) - before} kept (total: {len(collected)})")
        time.sleep(0.1)

    tossups = collected[:TARGET]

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
            results.items(), key=lambda kv: min(kv[1].keys()), reverse=True
        )
    }

    output_path = "afa_qs.json"
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"\nDone. {len(tossups)} tossups across {len(serializable)} sets saved to {output_path}")


if __name__ == "__main__":
    main()
