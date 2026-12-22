"""Airport lookup, live flight radar (adsb.lol/adsbdb), optional AirLabs schedules, and Open-Meteo weather tools."""

from __future__ import annotations

import logging
import math
import os
import re
from functools import lru_cache
from typing import Any

import airportsdata
import pycountry
import requests

logger = logging.getLogger(__name__)

HTTP_TIMEOUT = 10
USER_AGENT = "YourTripPlanner/1.0"

# Major hub airport overrides by country (ISO-2)
MAJOR_HUBS: dict[str, str] = {
    # Countries (ISO-2)
    "MA": "CMN",
    "FR": "CDG",
    "ES": "MAD",
    "IT": "FCO",
    "DE": "FRA",
    "GB": "LHR",
    "US": "JFK",
    "CA": "YYZ",
    "JP": "HND",
    "KR": "ICN",
    "CN": "PEK",
    "TH": "BKK",
    "VN": "HAN",
    "ID": "CGK",
    "MY": "KUL",
    "SG": "SIN",
    "PH": "MNL",
    "IN": "DEL",
    "AE": "DXB",
    "QA": "DOH",
    "TR": "IST",
    "EG": "CAI",
    "ZA": "JNB",
    "BR": "GRU",
    "AR": "EZE",
    "MX": "MEX",
    "PT": "LIS",
    "NL": "AMS",
    "BE": "BRU",
    "CH": "ZRH",
    "AT": "VIE",
    "GR": "ATH",
    "SE": "ARN",
    "NO": "OSL",
    "DK": "CPH",
    "FI": "HEL",
    "PL": "WAW",
    "CZ": "PRG",
    "HU": "BUD",
    "IE": "DUB",
    "AU": "SYD",
    "NZ": "AKL",
    "IS": "KEF",
    "SA": "RUH",
    "JO": "AMM",
    "TN": "TUN",
    "DZ": "ALG",
    "SN": "DSS",
    "KE": "NBO",
    "CO": "BOG",
    "PE": "LIM",
    "CL": "SCL",
    "CR": "SJO",
    "HR": "ZAG",
    "RS": "BEG",
    "RO": "OTP",
    "BG": "SOF",
    "LK": "CMB",
    "MV": "MLE",
    "NP": "KTM",
    "GE": "TBS",
    "AM": "EVN",
    "OM": "MCT",
    "CY": "LCA",
    "MT": "MLA",
}

CITY_HUB_OVERRIDES: dict[str, str] = {
    "paris": "CDG",
    "london": "LHR",
    "new york": "JFK",
    "nyc": "JFK",
    "tokyo": "HND",
    "kyoto": "KIX",
    "osaka": "KIX",
    "seoul": "ICN",
    "rome": "FCO",
    "milan": "MXP",
    "venice": "VCE",
    "florence": "FLR",
    "madrid": "MAD",
    "barcelona": "BCN",
    "lisbon": "LIS",
    "porto": "OPO",
    "amsterdam": "AMS",
    "berlin": "BER",
    "munich": "MUC",
    "dubai": "DXB",
    "abu dhabi": "AUH",
    "doha": "DOH",
    "istanbul": "IST",
    "casablanca": "CMN",
    "marrakech": "RAK",
    "marrakesh": "RAK",
    "rabat": "RBA",
    "tangier": "TNG",
    "fez": "FEZ",
    "fes": "FEZ",
    "agadir": "AGA",
    "cairo": "CAI",
    "bangkok": "BKK",
    "phuket": "HKT",
    "chiang mai": "CNX",
    "bali": "DPS",
    "denpasar": "DPS",
    "singapore": "SIN",
    "kuala lumpur": "KUL",
    "hong kong": "HKG",
    "taipei": "TPE",
    "sydney": "SYD",
    "melbourne": "MEL",
    "los angeles": "LAX",
    "san francisco": "SFO",
    "miami": "MIA",
    "chicago": "ORD",
    "boston": "BOS",
    "toronto": "YYZ",
    "montreal": "YUL",
    "vancouver": "YVR",
    "mexico city": "MEX",
    "cancun": "CUN",
    "rio de janeiro": "GIG",
    "sao paulo": "GRU",
    "buenos aires": "EZE",
    "cape town": "CPT",
    "johannesburg": "JNB",
    "athens": "ATH",
    "santorini": "JTR",
    "prague": "PRG",
    "vienna": "VIE",
    "zurich": "ZRH",
    "geneva": "GVA",
    "brussels": "BRU",
    "dublin": "DUB",
    "edinburgh": "EDI",
    "reykjavik": "KEF",
    "stockholm": "ARN",
    "oslo": "OSL",
    "copenhagen": "CPH",
    "helsinki": "HEL",
    "warsaw": "WAW",
    "budapest": "BUD",
    "dubrovnik": "DBV",
    "split": "SPU",
    "nice": "NCE",
    "lyon": "LYS",
    "marseille": "MRS",
    "seville": "SVQ",
    "malaga": "AGP",
    "palma": "PMI",
    "tenerife": "TFS",
    "hanoi": "HAN",
    "ho chi minh": "SGN",
    "saigon": "SGN",
    "delhi": "DEL",
    "mumbai": "BOM",
    "maldives": "MLE",
    "petra": "AMM",
    "amman": "AMM",
}

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate showers",
    82: "Heavy showers",
    95: "Thunderstorm",
}


@lru_cache(maxsize=1)
def _load_iata_airports() -> dict[str, dict[str, Any]]:
    return airportsdata.load("IATA")


def _safe_get_json(url: str, params: dict[str, Any] | None = None, timeout: int = HTTP_TIMEOUT) -> Any:
    try:
        resp = requests.get(
            url,
            params=params,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        if resp.status_code == 200:
            return resp.json()
        logger.debug("HTTP %s from %s", resp.status_code, url)
    except Exception as exc:
        logger.debug("Request failed for %s: %s", url, exc)
    return None


def _format_airport_record(record: dict[str, Any], matched_by: str) -> dict[str, Any]:
    return {
        "iata": record.get("iata") or "",
        "icao": record.get("icao") or "",
        "name": record.get("name") or "Unknown Airport",
        "city": record.get("city") or "",
        "country": record.get("country") or "",
        "lat": float(record.get("lat", 0.0)),
        "lon": float(record.get("lon", 0.0)),
        "tz": record.get("tz") or "",
        "matched_by": matched_by,
    }


def _find_country_code(text: str) -> str | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    if len(cleaned) == 2 and cleaned.isalpha():
        country = pycountry.countries.get(alpha_2=cleaned.upper())
        if country:
            return country.alpha_2
    try:
        matches = pycountry.countries.search_fuzzy(cleaned)
        if matches:
            return matches[0].alpha_2
    except LookupError:
        pass
    return None


def resolve_location_airport(location_text: str) -> dict[str, Any] | None:
    """Resolve a city, country, or IATA code to its primary international airport offline."""
    if not location_text or not location_text.strip():
        return None

    airports = _load_iata_airports()
    raw = location_text.strip()
    lower = raw.lower()

    # 1. Exact IATA code (e.g., "CMN" or "Casablanca (CMN)")
    iata_token = re.search(r"\b([A-Za-z]{3})\b", raw)
    if len(raw) == 3 and raw.upper() in airports:
        return _format_airport_record(airports[raw.upper()], "exact_iata")
    if "(" in raw and ")" in raw and iata_token:
        code = iata_token.group(1).upper()
        if code in airports:
            return _format_airport_record(airports[code], "bracketed_iata")

    # 2. Major city override (avoids small regional airfields)
    for city_key, hub_iata in CITY_HUB_OVERRIDES.items():
        if city_key in lower and hub_iata in airports:
            return _format_airport_record(airports[hub_iata], "city_hub")

    # 3. Split comma-separated input ("Kyoto, Japan")
    parts = [p.strip() for p in re.split(r"[,;/]+", raw) if p.strip()]
    for part in parts:
        p_low = part.lower()
        if p_low in CITY_HUB_OVERRIDES and CITY_HUB_OVERRIDES[p_low] in airports:
            return _format_airport_record(airports[CITY_HUB_OVERRIDES[p_low]], "city_hub")

    # 4. City lookup inside airportsdata (prefer international hubs)
    for part in parts:
        p_low = part.lower()
        candidates = [
            rec
            for rec in airports.values()
            if (rec.get("city") or "").lower() == p_low and rec.get("iata")
        ]
        if candidates:
            candidates.sort(
                key=lambda r: (
                    "international" in (r.get("name") or "").lower(),
                    "intl" in (r.get("name") or "").lower(),
                    bool(r.get("icao")),
                    len(r.get("icao") or "") == 4,
                ),
                reverse=True,
            )
            return _format_airport_record(candidates[0], "city_match")

    # 5. Country resolution via pycountry + curated major hub
    country_candidates = parts[::-1] + [raw]
    for part in country_candidates:
        cc = _find_country_code(part)
        if cc:
            hub = MAJOR_HUBS.get(cc)
            if hub and hub in airports:
                return _format_airport_record(airports[hub], "country_hub")
            by_country = [
                rec
                for rec in airports.values()
                if (rec.get("country") or "").upper() == cc and rec.get("iata")
            ]
            if by_country:
                by_country.sort(
                    key=lambda r: (
                        "international" in (r.get("name") or "").lower(),
                        bool(r.get("icao")),
                    ),
                    reverse=True,
                )
                return _format_airport_record(by_country[0], "country_fallback")

    # 6. Partial airport name or city match
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", raw)]
    if tokens:
        partial = [
            rec
            for rec in airports.values()
            if any(
                t in (rec.get("city") or "").lower() or t in (rec.get("name") or "").lower()
                for t in tokens
            )
            and rec.get("iata")
        ]
        if partial:
            partial.sort(
                key=lambda r: ("international" in (r.get("name") or "").lower(), bool(r.get("icao"))),
                reverse=True,
            )
            return _format_airport_record(partial[0], "partial_match")

    return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * radius * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _estimate_direct_flight_time(distance_km: float) -> str:
    # Average commercial block time (~780 km/h + 40 min ground/climb/descent)
    if distance_km <= 50:
        return "Short hop / Overland recommended"
    hours_float = (distance_km / 780.0) + 0.65
    hours = int(hours_float)
    mins = int(round((hours_float - hours) * 60 / 5) * 5)
    if mins == 60:
        hours += 1
        mins = 0
    return f"~{hours}h {mins:02d}m direct"


def _fetch_adsb_live_traffic(lat: float, lon: float, radius_nm: int = 40, limit: int = 6) -> list[dict[str, Any]]:
    """Fetch live airborne aircraft near coordinates via adsb.lol."""
    url = f"https://api.adsb.lol/v2/point/{lat:.4f}/{lon:.4f}/{radius_nm}"
    data = _safe_get_json(url, timeout=8)
    if not data or not isinstance(data, dict):
        return []

    aircraft = data.get("ac") or []
    flights: list[dict[str, Any]] = []
    seen_callsigns: set[str] = set()

    for ac in aircraft:
        callsign = (ac.get("flight") or "").strip()
        if not callsign or len(callsign) < 3 or callsign in seen_callsigns:
            continue
        # Skip general aviation callsigns
        if not re.match(r"^[A-Z]{2,3}\d+[A-Z]?$", callsign):
            continue
        seen_callsigns.add(callsign)

        alt = ac.get("alt_baro")
        gs = ac.get("gs")
        flights.append(
            {
                "callsign": callsign,
                "aircraft_type": ac.get("t") or "Commercial",
                "altitude_ft": alt if isinstance(alt, (int, float)) else None,
                "speed_kts": round(gs) if isinstance(gs, (int, float)) else None,
            }
        )
        if len(flights) >= limit:
            break

    return flights


def _resolve_callsign_route(callsign: str) -> dict[str, Any] | None:
    """Resolve airline and route info for a callsign via adsbdb.com."""
    data = _safe_get_json(f"https://api.adsbdb.com/v0/callsign/{callsign}", timeout=5)
    if not data or not isinstance(data, dict):
        return None
    route = (data.get("response") or {}).get("flightroute")
    if not route:
        return None
    airline = route.get("airline") or {}
    origin = route.get("origin") or {}
    dest = route.get("destination") or {}
    return {
        "callsign": callsign,
        "airline": airline.get("name") or "",
        "origin_iata": origin.get("iata_code") or "",
        "origin_city": origin.get("municipality") or "",
        "dest_iata": dest.get("iata_code") or "",
        "dest_city": dest.get("municipality") or "",
    }


def _fetch_airlabs_schedules(origin_iata: str, dest_iata: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fetch scheduled route matches from AirLabs when AIRLABS_API_KEY is set."""
    api_key = os.getenv("AIRLABS_API_KEY", "").strip()
    if not api_key:
        return []
    data = _safe_get_json(
        "https://airlabs.co/api/v9/routes",
        params={"api_key": api_key, "dep_iata": origin_iata, "arr_iata": dest_iata},
        timeout=8,
    )
    if not data or not isinstance(data, dict):
        return []
    rows = data.get("response") or []
    results: list[dict[str, Any]] = []
    for row in rows[:limit]:
        results.append(
            {
                "flight_iata": row.get("flight_iata") or row.get("flight_icao") or "N/A",
                "airline_iata": row.get("airline_iata") or "",
                "dep_iata": row.get("dep_iata") or origin_iata,
                "arr_iata": row.get("arr_iata") or dest_iata,
                "dep_time": row.get("dep_time") or "",
                "arr_time": row.get("arr_time") or "",
                "duration_min": row.get("duration") or None,
                "days": row.get("days") or [],
            }
        )
    return results


def search_free_flights(origin: str, destination: str) -> dict[str, Any]:
    """Return airport metadata, distance, optional schedules, and nearby live traffic."""
    dep = resolve_location_airport(origin)
    arr = resolve_location_airport(destination)

    result: dict[str, Any] = {
        "origin_input": origin,
        "destination_input": destination,
        "origin_airport": dep,
        "destination_airport": arr,
        "distance_km": None,
        "estimated_direct_duration": None,
        "scheduled_routes": [],
        "live_origin_traffic": [],
        "sources_used": ["airportsdata + pycountry (offline, free)"],
        "pricing_note": (
            "Live free flight & ADS-B APIs do not provide real-time ticket pricing. "
            "Price ranges below are estimated using Tavily web search."
        ),
        "summary_text": "",
    }

    if not dep or not arr:
        result["summary_text"] = (
            f"Could not resolve exact airport codes for '{origin}' -> '{destination}'. "
            "Relying on Tavily web search for routes, airlines, and estimated fares."
        )
        return result

    distance_km = _haversine_km(dep["lat"], dep["lon"], arr["lat"], arr["lon"])
    est_duration = _estimate_direct_flight_time(distance_km)
    result["distance_km"] = round(distance_km)
    result["estimated_direct_duration"] = est_duration

    # Optional scheduled routes via AirLabs
    schedules = _fetch_airlabs_schedules(dep["iata"], arr["iata"])
    if schedules:
        result["scheduled_routes"] = schedules
        result["sources_used"].append("AirLabs Free Tier (/v9/routes)")

    # Live airborne traffic near departure airport
    live_ac = _fetch_adsb_live_traffic(dep["lat"], dep["lon"], radius_nm=45, limit=5)
    enriched_live: list[dict[str, Any]] = []
    if live_ac:
        result["sources_used"].append("adsb.lol Live ADS-B Radar (free, no key)")
        for ac in live_ac[:3]:
            resolved = _resolve_callsign_route(ac["callsign"])
            if resolved:
                if "adsbdb.com Callsign Resolver (free, no key)" not in result["sources_used"]:
                    result["sources_used"].append("adsbdb.com Callsign Resolver (free, no key)")
                ac.update(resolved)
            enriched_live.append(ac)
        result["live_origin_traffic"] = enriched_live

    lines = [
        f"Departure Airport: {dep['name']} ({dep['iata']} / {dep['icao']}) — {dep['city']}, {dep['country']}",
        f"Arrival Airport: {arr['name']} ({arr['iata']} / {arr['icao']}) — {arr['city']}, {arr['country']}",
        f"Great-Circle Distance: {round(distance_km):,} km",
        f"Estimated Flight Time (non-stop equivalent): {est_duration}",
        f"Free Data Sources: {', '.join(result['sources_used'])}",
    ]

    if schedules:
        lines.append("\nScheduled Route Matches (AirLabs Free Tier):")
        for s in schedules:
            dur = f"{s['duration_min']} min" if s.get("duration_min") else "Varies"
            timing = f"{s['dep_time']} -> {s['arr_time']}" if s.get("dep_time") else "See airline timetable"
            lines.append(
                f"  - {s['flight_iata']} ({s['airline_iata']}): {s['dep_iata']} -> {s['arr_iata']} | {timing} | {dur}"
            )

    if enriched_live:
        lines.append(f"\nLive Airborne Activity Near {dep['iata']} Right Now (adsb.lol):")
        for fl in enriched_live:
            airline = fl.get("airline") or ""
            route_str = (
                f"{fl['origin_iata']} -> {fl['dest_iata']}"
                if fl.get("origin_iata") and fl.get("dest_iata")
                else "route unresolved"
            )
            label = f"{fl['callsign']}" + (f" ({airline})" if airline else "")
            lines.append(f"  - {label}: {route_str} | {fl['aircraft_type']}")

    lines.append(f"\nPricing Note: {result['pricing_note']}")
    result["summary_text"] = "\n".join(lines)
    return result


def fetch_destination_weather(destination: str) -> dict[str, Any]:
    """Fetch current weather and 5-day forecast via Open-Meteo."""
    geo = _safe_get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": destination.split(",")[0].strip(), "count": 1, "language": "en", "format": "json"},
        timeout=8,
    )
    city_info = (geo or {}).get("results") or []
    lat = lon = None
    place_name = destination

    if city_info:
        top = city_info[0]
        lat, lon = top.get("latitude"), top.get("longitude")
        country = top.get("country") or ""
        place_name = f"{top.get('name', destination)}" + (f", {country}" if country else "")
    else:
        airport = resolve_location_airport(destination)
        if airport:
            lat, lon = airport["lat"], airport["lon"]
            place_name = f"{airport['city']}, {airport['country']}".strip(", ")

    if lat is None or lon is None:
        return {"available": False, "summary": "Live weather unavailable for this destination."}

    forecast = _safe_get_json(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "forecast_days": 5,
            "timezone": "auto",
        },
        timeout=8,
    )
    if not forecast or "current" not in forecast:
        return {"available": False, "summary": "Live weather temporarily unavailable."}

    curr = forecast["current"]
    daily = forecast.get("daily") or {}
    code = int(curr.get("weather_code", 0))
    condition = WMO_WEATHER_CODES.get(code, "Variable conditions")

    daily_items: list[dict[str, Any]] = []
    dates = daily.get("time") or []
    max_t = daily.get("temperature_2m_max") or []
    min_t = daily.get("temperature_2m_min") or []
    precip = daily.get("precipitation_probability_max") or []
    codes = daily.get("weather_code") or []

    for i in range(min(5, len(dates))):
        d_code = int(codes[i]) if i < len(codes) and codes[i] is not None else 0
        daily_items.append(
            {
                "date": dates[i],
                "temp_max": round(max_t[i]) if i < len(max_t) and max_t[i] is not None else None,
                "temp_min": round(min_t[i]) if i < len(min_t) and min_t[i] is not None else None,
                "precip_pct": int(precip[i]) if i < len(precip) and precip[i] is not None else 0,
                "condition": WMO_WEATHER_CODES.get(d_code, "Mixed"),
            }
        )

    temp = round(curr.get("temperature_2m", 0))
    humidity = curr.get("relative_humidity_2m", 0)
    wind = round(curr.get("wind_speed_10m", 0))

    summary = (
        f"Current weather in {place_name}: {temp}°C, {condition}, "
        f"humidity {humidity}%, wind {wind} km/h (via Open-Meteo)."
    )
    return {
        "available": True,
        "location": place_name,
        "temp_c": temp,
        "condition": condition,
        "humidity": humidity,
        "wind_kmh": wind,
        "weather_code": code,
        "daily": daily_items,
        "summary": summary,
    }
