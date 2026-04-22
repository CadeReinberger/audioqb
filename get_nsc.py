"""Download all PACE NSC tossups from 2010-present via the qbreader API."""

import json
import time
import urllib.request
import urllib.parse

BASE_URL = "https://www.qbreader.org/api"


def fetch(path: str, params: dict) -> dict:
    url = f"{BASE_URL}/{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


def num_packets(set_name: str) -> int:
    data = fetch("num-packets", {"setName": set_name})
    return data["numPackets"]


def packet_tossups(set_name: str, packet_number: int) -> list[dict]:
    data = fetch("packet-tossups", {"setName": set_name, "packetNumber": packet_number})
    return data.get("tossups", [])


def main():
    years = range(2010, 2026)
    results = {}

    for year in years:
        set_name = f"{year} PACE NSC"
        print(f"Fetching {set_name}...")

        try:
            n = num_packets(set_name)
        except Exception as e:
            print(f"  Could not get packet count: {e}")
            continue

        if n == 0:
            print(f"  No packets found, skipping.")
            continue

        print(f"  {n} packets")
        year_data = {}

        for pnum in range(1, n + 1):
            try:
                tossups = packet_tossups(set_name, pnum)
            except Exception as e:
                print(f"  Packet {pnum}: error {e}")
                continue

            packet_qs = []
            for t in tossups:
                packet_qs.append({
                    "question_number": t.get("number"),
                    "question": t.get("question_sanitized", ""),
                    "answer": t.get("answer_sanitized", ""),
                })

            year_data[pnum] = packet_qs
            print(f"  Packet {pnum}: {len(packet_qs)} tossups")
            time.sleep(0.1)

        results[year] = year_data

    output_path = "nsc_qs.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    total = sum(
        len(qs)
        for year_data in results.values()
        for qs in year_data.values()
    )
    print(f"\nDone. {total} tossups saved to {output_path}")


if __name__ == "__main__":
    main()
