"""FlyItalyADSB's ADS-B Exchange v2-compatible API provider."""

from __future__ import annotations

from typing import ClassVar

import httpx

from .readsb import ReadsbProvider


class FlyItalyAdsb(ReadsbProvider):
    name = "flyitalyadsb"
    url = "https://flyitalyadsb.com/data/api/"
    license = "CC BY-SA 4.0; attribution required"
    base = "https://api.flyitalyadsb.com/api/aircraft/v2"
    min_interval = 2.1
    paths: ClassVar[dict[str, str]] = {
        "point": "/point/{lat}/{lon}/{radius}",
        "hex": "/hex/{hex}",
        "callsign": "/callsign/{callsign}",
        "registration": "/registration/{registration}",
        "type": "/type/{type}",
        "military": "/mil",
        "squawk": "/sqk/{squawk}",
    }

    def __init__(self, api_key: str) -> None:
        # Regional aggregation uses several requests sequentially; keep within the free
        # key's 30 requests/minute limit even when world snapshots are requested concurrently.
        super().__init__(max_wait=30.0)
        self.request_headers = {
            "X-Api-Key": api_key,
            "User-Agent": "ElsewhereFreeFlightAPI/1.0 (+https://github.com/JejeStudioproton/free-flight-api)",
            "Accept": "application/json",
        }
