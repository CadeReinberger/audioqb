"""Download the 500 most recent HS Easy/Regs science tossups via the qbreader API."""

import json
import urllib.request
import urllib.parse
from collections import defaultdict

BASE_URL = "https://www.qbreader.org/api"


def main():
    params = {
        "questionType": "tossup",
        "searchType": "all",
        "queryString": "",
        "categories": "Science",
        "difficulties": ["2", "3"],
        "maxReturnLength": "500",
        "tossupPagination": "1",
    }
    url = f"{BASE_URL}/query?{urllib.parse.urlencode(params, doseq=True)}"
    print("Fetching...")
    with urllib.request.urlopen(url) as r:
        data = json.loads(r.read())

    tossup_data = data["tossups"]
    tossups = tossup_data["questionArray"]
    print(f"Got {len(tossups)} of {tossup_data['count']} total")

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

    with open("sci_qs.json", "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"Done. {len(tossups)} tossups across {len(serializable)} sets saved to sci_qs.json")


if __name__ == "__main__":
    main()
