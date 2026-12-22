"""Multi-agent LangGraph travel planner backend using Groq, Tavily, free flight/weather tools, and PostgreSQL checkpointing."""

from __future__ import annotations

import json
import logging
import operator
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, TypedDict
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from tools.flight_tool import fetch_destination_weather, search_free_flights
from tools.tavily_tool import tavily_web_search

load_dotenv()
logger = logging.getLogger(__name__)


def _repair_ssl_cert_env() -> None:
    """Clear invalid SSL CA env vars and fall back to certifi if installed."""
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        if var in os.environ:
            val = os.environ[var].strip()
            if not val or not os.path.isfile(val):
                logger.warning("Ignoring invalid %s path: %r", var, val)
                os.environ.pop(var, None)
    try:
        import certifi

        bundle = certifi.where()
        if bundle and os.path.isfile(bundle):
            os.environ.setdefault("SSL_CERT_FILE", bundle)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", bundle)
    except Exception:
        pass


_repair_ssl_cert_env()

# Optional Postgres dependencies
try:
    import psycopg
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    POSTGRES_LIBS_AVAILABLE = True
except Exception:
    POSTGRES_LIBS_AVAILABLE = False

SYSTEM_PROMPT = "You are a professional AI travel booking assistant."

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()


def get_database_url() -> str:
    """Normalize PostgreSQL URL and add sslmode=require for remote hosts."""
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return ""
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    is_local = host in {"localhost", "127.0.0.1", "::1"}
    if not is_local:
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if "sslmode" not in query:
            query["sslmode"] = "require"
            raw = urlunparse(parsed._replace(query=urlencode(query)))
    return raw


def get_llm(
    temperature: float = 0.35,
    max_tokens: int = 2048,
    model_override: str | None = None,
    json_mode: bool = False,
) -> ChatGroq:
    _repair_ssl_cert_env()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add your free Groq API key to your .env file "
            "(get one at https://console.groq.com)."
        )
    model = (model_override or os.getenv("GROQ_MODEL", GROQ_MODEL) or "openai/gpt-oss-120b").strip()
    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"
    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatGroq(**kwargs)


FALLBACK_MODELS: tuple[str, ...] = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


def _compact_text(text: str, max_chars: int) -> str:
    """Truncate intermediate text to stay within Groq token-per-minute limits."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _invoke_llm(
    prompt: str,
    *,
    temperature: float = 0.3,
    max_tokens: int = 1600,
    preferred_model: str | None = None,
    json_mode: bool = False,
) -> Any:
    """Call Groq with low-reasoning mode, optional JSON mode, and rate-limit fallback."""
    import time

    configured = (preferred_model or os.getenv("GROQ_MODEL", GROQ_MODEL) or "openai/gpt-oss-120b").strip()
    candidates = [configured] + [m for m in FALLBACK_MODELS if m != configured]
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]

    last_exc: Exception | None = None
    for model_name in candidates:
        for attempt in range(2):
            try:
                llm = get_llm(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    model_override=model_name,
                    json_mode=json_mode,
                )
                return llm.invoke(messages)
            except Exception as exc:
                msg = str(exc).lower()
                is_limit = any(
                    tok in msg
                    for tok in ("413", "429", "rate_limit", "tokens per minute", "too large")
                )
                is_missing = "model_not_found" in msg or "404" in msg
                if is_missing:
                    logger.warning("Model %s unavailable; trying next fallback.", model_name)
                    last_exc = exc
                    break
                if is_limit:
                    last_exc = exc
                    logger.warning(
                        "Groq TPM/rate limit on %s (attempt %d): switching/retrying.",
                        model_name,
                        attempt + 1,
                    )
                    if attempt == 0 and model_name == candidates[-1]:
                        time.sleep(8)
                        continue
                    break
                raise

    if last_exc:
        raise last_exc
    raise RuntimeError("No Groq model could complete the request.")


# Shared Graph State
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    origin: str
    destination: str
    start_date: str
    days: int
    travelers: int
    budget_style: str
    budget_amount: str
    currency: str
    interests: list[str]
    flight_data: dict[str, Any]
    weather_data: dict[str, Any]
    sources: list[dict[str, str]]
    flight_results: str
    hotel_results: str
    itinerary: str
    structured_plan: dict[str, Any]
    final_response: str
    llm_calls: int


# Helpers
def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first valid JSON object from model output."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        # Try removing trailing commas before } or ]
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        try:
            parsed = json.loads(repaired)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _dedupe_sources(sources: list[dict[str, str]], limit: int = 12) -> list[dict[str, str]]:
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for src in sources:
        url = (src.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        unique.append({"title": (src.get("title") or "Source").strip(), "url": url})
        if len(unique) >= limit:
            break
    return unique


def _format_markdown_report(plan: dict[str, Any], state: TravelState) -> str:
    """Render the structured trip plan as a 6-section Markdown report."""
    currency = state.get("currency") or "USD"
    flight_info = plan.get("flight_info") or {}
    hotels = plan.get("hotel_suggestions") or []
    days_list = plan.get("daily_itinerary") or []
    budget = plan.get("budget_breakdown") or {}
    recs = plan.get("recommendations") or {}

    default_title = f"{state['days']} Days in {state['destination']}"
    lines = [
        f"# {plan.get('trip_title') or default_title}",
        "",
        "## 1. Trip Summary",
        plan.get("trip_summary") or state.get("user_query") or "",
        "",
        "## 2. Flight Information",
        flight_info.get("route_overview") or state.get("flight_results") or "",
        f"- **Estimated Round-Trip Fare:** {flight_info.get('estimated_price_range', 'Check live booking sites')}",
        f"- **Best Booking Window:** {flight_info.get('booking_tip', 'Book 6–10 weeks ahead for best value')}",
        f"- **Note:** {flight_info.get('pricing_disclaimer', 'Free live flight APIs may not provide real-time ticket prices; estimated ranges are gathered from web research.')}",
        "",
        "## 3. Hotel Suggestions",
    ]
    for h in hotels:
        lines.append(
            f"- **{h.get('name', 'Hotel')}** ({h.get('tier', 'Mid-Range')}) — "
            f"{h.get('neighborhood', '')} | ~{h.get('nightly_rate', 'N/A')}/night — {h.get('why_stay', '')}"
        )

    lines.extend(["", "## 4. Day-by-Day Itinerary"])
    for day in days_list:
        lines.extend(
            [
                f"### Day {day.get('day')}: {day.get('title', '')}",
                f"- **Morning:** {day.get('morning', '')}",
                f"- **Afternoon:** {day.get('afternoon', '')}",
                f"- **Evening:** {day.get('evening', '')}",
                f"- **Food Highlight:** {day.get('dining', '')}",
                f"- **Local Tip:** {day.get('tip', '')}",
                f"- **Estimated Daily Spend:** {day.get('estimated_daily_cost', '')}",
                "",
            ]
        )

    lines.extend(["## 5. Estimated Budget"])
    for item in budget.get("items") or []:
        lines.append(
            f"- **{item.get('category', 'Item')}:** {item.get('total_display', '')} "
            f"({item.get('per_person_display', '')}/person) — {item.get('notes', '')}"
        )
    if budget.get("total_display"):
        lines.append(
            f"\n**Estimated Total ({currency}):** {budget.get('total_display')} "
            f"({budget.get('per_person_display', '')} per traveler)"
        )

    lines.extend(["", "## 6. Final Recommendations"])
    for tip in recs.get("essential_tips") or []:
        lines.append(f"- {tip}")
    packing = recs.get("packing_list") or []
    if packing:
        lines.append("\n**Packing Essentials:** " + ", ".join(packing))

    return "\n".join(lines).strip()


# Multi-Agent Nodes
def flight_agent(state: TravelState) -> dict[str, Any]:
    """Resolve airports, gather route/radar data, and search fares via Tavily."""
    origin = state["origin"]
    destination = state["destination"]
    start_date = state.get("start_date") or "flexible upcoming dates"
    budget_style = state.get("budget_style") or "Mid-Range"
    currency = state.get("currency") or "USD"

    free_flight_data = search_free_flights(origin, destination)
    dep = free_flight_data.get("origin_airport") or {}
    arr = free_flight_data.get("destination_airport") or {}
    route_code = (
        f"{dep.get('iata')} to {arr.get('iata')}"
        if dep.get("iata") and arr.get("iata")
        else f"{origin} to {destination}"
    )

    tavily_query = (
        f"best airlines flights from {origin} to {destination} {route_code} "
        f"average round trip ticket price {currency} flight duration layover {budget_style}"
    )
    web_text, web_sources = tavily_web_search(tavily_query, max_results=5)

    prompt = f"""Analyze flight options for a traveler going from **{origin}** to **{destination}**.
Departure timeframe: {start_date}
Travelers: {state.get('travelers', 1)}
Travel style: {budget_style} ({currency})
User request: {state['user_query']}

--- Free Aviation API & Route Data ---
{_compact_text(free_flight_data['summary_text'], 1600)}

--- Tavily Web Search Results ---
{_compact_text(web_text, 2200)}

Write a concise, practical Flight Research Brief (max 280 words) covering:
1. Best departure & arrival airports (include IATA codes).
2. Recommended airlines (direct vs 1-stop hub options) and typical flight duration.
3. Realistic round-trip ticket price range per person in {currency} (explicitly note that live free flight APIs may not provide real-time ticket prices).
4. Smart booking tips (best days/hubs/airlines to save money).
5. Brief note on live flight activity near departure airport if found."""

    response = _invoke_llm(prompt, temperature=0.25, max_tokens=900, preferred_model="openai/gpt-oss-20b")
    merged_sources = _dedupe_sources((state.get("sources") or []) + web_sources)

    return {
        "flight_data": free_flight_data,
        "flight_results": str(response.content),
        "sources": merged_sources,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "messages": [AIMessage(content=f"[Flight Agent]\n{response.content}")],
    }


def hotel_agent(state: TravelState) -> dict[str, Any]:
    """Research neighborhoods and hotel tiers using Tavily."""
    destination = state["destination"]
    days = state["days"]
    travelers = state["travelers"]
    budget_style = state.get("budget_style") or "Mid-Range"
    currency = state.get("currency") or "USD"
    interests = ", ".join(state.get("interests") or ["sightseeing", "food"])

    q1 = f"best hotels to stay in {destination} {budget_style} neighborhoods price per night {currency}"
    q2 = f"best budget boutique luxury hotels {destination} traveler reviews"

    web_1, src_1 = tavily_web_search(q1, max_results=5)
    web_2, src_2 = tavily_web_search(q2, max_results=4)

    prompt = f"""Research the best places to stay for a **{days}-day** trip to **{destination}** for **{travelers} traveler(s)**.
Budget style: {budget_style} (Currency: {currency})
Interests: {interests}
Extra user notes: {state['user_query']}

--- Tavily Hotel Research ---
{_compact_text(web_1, 1800)}

--- Additional Hotel Options ---
{_compact_text(web_2, 1400)}

Create a concise Hotel Research Brief (max 340 words) with:
1. Top 3 recommended neighborhoods and who each suits best.
2. 5–6 real hotel/riad/boutique stay suggestions across **Budget**, **Mid-Range**, and **Splurge** tiers (Name, Tier, Neighborhood, Nightly rate in {currency}, 1-sentence highlight, verified URL if shown above).
3. Approximate accommodation total for {max(days - 1, 1)} nights."""

    response = _invoke_llm(prompt, temperature=0.3, max_tokens=1100, preferred_model="openai/gpt-oss-20b")
    merged_sources = _dedupe_sources((state.get("sources") or []) + src_1 + src_2)

    return {
        "hotel_results": str(response.content),
        "sources": merged_sources,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "messages": [AIMessage(content=f"[Hotel Agent]\n{response.content}")],
    }


def itinerary_agent(state: TravelState) -> dict[str, Any]:
    """Build a weather-aware day-by-day itinerary using Open-Meteo and Tavily."""
    destination = state["destination"]
    days = state["days"]
    travelers = state["travelers"]
    budget_style = state.get("budget_style") or "Mid-Range"
    currency = state.get("currency") or "USD"
    interests = ", ".join(state.get("interests") or ["culture", "food", "local gems"])

    weather = fetch_destination_weather(destination)
    q1 = f"{days} day itinerary {destination} top attractions hidden gems local food day trips"
    web_text, web_sources = tavily_web_search(q1, max_results=5)

    prompt = f"""Build a practical, well-paced **{days}-day itinerary** for **{destination}** ({travelers} traveler(s), {budget_style}, {currency}).
Origin: {state['origin']}
Start date: {state.get('start_date') or 'Flexible'}
Interests: {interests}
User request: {state['user_query']}

--- Live Weather Context (Open-Meteo, Free) ---
{weather.get('summary', 'No live weather available')}

--- Flight Context ---
{_compact_text(state.get('flight_results', ''), 650)}

--- Hotel / Neighborhood Context ---
{_compact_text(state.get('hotel_results', ''), 650)}

--- Tavily Destination Guide Results ---
{_compact_text(web_text, 2000)}

Create a concise day-by-day plan with EXACTLY {days} days (Day 1 through Day {days}), clustering nearby sights!
For each day give: Title + Theme + Area, Morning, Afternoon, Evening, Dining spot/dish, Local tip, and Daily spend/person in {currency}. Keep each line crisp and practical."""

    response = _invoke_llm(prompt, temperature=0.45, max_tokens=1800, preferred_model="openai/gpt-oss-20b")
    merged_sources = _dedupe_sources((state.get("sources") or []) + web_sources)

    return {
        "weather_data": weather,
        "itinerary": str(response.content),
        "sources": merged_sources,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "messages": [AIMessage(content=f"[Itinerary Agent]\n{response.content}")],
    }


def final_agent(state: TravelState) -> dict[str, Any]:
    """Combine agent briefs into structured JSON and a Markdown report."""
    days = state["days"]
    travelers = state["travelers"]
    currency = state.get("currency") or "USD"
    budget_style = state.get("budget_style") or "Mid-Range"
    budget_target = state.get("budget_amount") or "Flexible / Not specified"
    flight_data = state.get("flight_data") or {}
    weather_data = state.get("weather_data") or {}
    sources = state.get("sources") or []

    # Fetch local transport, currency, and etiquette tips
    tips_text, tip_sources = tavily_web_search(
        f"{state['destination']} travel tips local transport currency SIM card etiquette",
        max_results=3,
    )
    all_sources = _dedupe_sources(sources + tip_sources, limit=14)
    allowed_urls = "\n".join(f"- {s['title']}: {s['url']}" for s in all_sources[:12])

    prompt = f"""You are assembling the final luxury editorial travel guide for the user.
Combine the research from the Flight Agent, Hotel Agent, and Itinerary Agent into ONE valid JSON object.

Trip Request Details:
- From: {state['origin']}
- To: {state['destination']}
- Duration: {days} days (EXACTLY {days} items in daily_itinerary!)
- Travelers: {travelers}
- Start Date: {state.get('start_date') or 'Flexible'}
- Style: {budget_style}
- User Budget Target: {budget_target}
- Currency: {currency}
- Interests: {', '.join(state.get('interests') or [])}
- Extra Request: {state['user_query']}

--- Flight Agent Brief ---
{_compact_text(state.get('flight_results', ''), 1600)}

--- Hotel Agent Brief ---
{_compact_text(state.get('hotel_results', ''), 1800)}

--- Itinerary Agent Brief ---
{_compact_text(state.get('itinerary', ''), 3200)}

--- Live Weather ---
{weather_data.get('summary', 'Unavailable')}

--- Destination Logistics (Tavily) ---
{_compact_text(tips_text, 900)}

--- Verified Source URLs (only use URLs from this list) ---
{_compact_text(allowed_urls or 'None', 800)}

Respond with ONLY valid JSON (no prose outside JSON, no markdown commentary) matching this EXACT schema:
{{
  "trip_title": "Editorial title e.g. 7 Days Through Kyoto & Tokyo",
  "tagline": "Warm one-line evocative subtitle",
  "trip_summary": "2-3 practical paragraphs summarizing the trip vibe, pacing, best route, and what makes it special.",
  "highlights": ["Highlight 1", "Highlight 2", "Highlight 3", "Highlight 4"],
  "flight_info": {{
    "route_overview": "Clear summary of origin -> destination airports, best hubs, and flight duration.",
    "airlines": [
      {{"name": "Airline Name", "stops": "Direct / 1 stop via HUB", "duration": "e.g. 14h 30m", "price_est": "e.g. $780 - $1,050", "note": "Best value option"}}
    ],
    "estimated_price_range": "e.g. $750 - $1,150 per person round-trip",
    "booking_tip": "Practical advice on when and how to book.",
    "pricing_disclaimer": "Note: Live free flight & ADS-B APIs do not provide real-time ticket pricing. Fare estimates come from web research and vary by dates."
  }},
  "neighborhoods": [
    {{"name": "Area Name", "vibe": "Short vibe phrase", "best_for": "First-timers / Foodies / Families"}}
  ],
  "hotel_suggestions": [
    {{
      "name": "Real Hotel Name",
      "tier": "Budget",
      "neighborhood": "Area Name",
      "nightly_rate": "e.g. $85 - $115",
      "why_stay": "Concise 1-2 sentence selling point.",
      "best_for": "Solo / Couples / Families",
      "url": "Verified URL from list above or empty string"
    }}
  ],
  "daily_itinerary": [
    {{
      "day": 1,
      "title": "Short evocative title",
      "theme": "Arrival / Culture / Food / Nature / Day Trip",
      "neighborhood": "Main area covered",
      "morning": "Detailed morning plan with real names & timing.",
      "afternoon": "Detailed afternoon plan with real names & timing.",
      "evening": "Detailed evening plan & atmosphere.",
      "dining": "Specific local restaurant/market and dish to try.",
      "tip": "Insider practical tip.",
      "estimated_daily_cost": "e.g. $65 / person"
    }}
  ],
  "budget_breakdown": {{
    "currency": "{currency}",
    "items": [
      {{"category": "Flights", "amount": 0, "per_person": 0, "total_display": "", "per_person_display": "", "color": "#D45D3A", "notes": "Round-trip economy estimate"}},
      {{"category": "Hotels", "amount": 0, "per_person": 0, "total_display": "", "per_person_display": "", "color": "#1F6E78", "notes": "{max(days - 1, 1)} nights accommodation"}},
      {{"category": "Food & Dining", "amount": 0, "per_person": 0, "total_display": "", "per_person_display": "", "color": "#D99B26", "notes": "Meals, cafes & street food"}},
      {{"category": "Activities", "amount": 0, "per_person": 0, "total_display": "", "per_person_display": "", "color": "#3B7A57", "notes": "Tickets, museums & tours"}},
      {{"category": "Local Transport", "amount": 0, "per_person": 0, "total_display": "", "per_person_display": "", "color": "#5B6B8C", "notes": "Trains, metro & airport transfers"}},
      {{"category": "Buffer & Extras", "amount": 0, "per_person": 0, "total_display": "", "per_person_display": "", "color": "#9B7B6B", "notes": "SIM card, souvenirs & contingency"}}
    ],
    "total_amount": 0,
    "per_person_amount": 0,
    "total_display": "",
    "per_person_display": "",
    "saving_tips": ["Tip 1", "Tip 2", "Tip 3"]
  }},
  "recommendations": {{
    "essential_tips": ["Practical tip 1", "Practical tip 2", "Practical tip 3", "Practical tip 4", "Practical tip 5"],
    "packing_list": ["Item 1", "Item 2", "Item 3", "Item 4", "Item 5", "Item 6", "Item 7", "Item 8"],
    "getting_around": "Best way to navigate locally.",
    "currency_payments": "Cash vs card guidance.",
    "etiquette_safety": "Key cultural/safety note.",
    "useful_apps": ["App 1", "App 2", "App 3", "App 4"]
  }}
}}

IMPORTANT:
- Ensure budget numbers are realistic integers (not 0!) consistent with {travelers} traveler(s), {days} days, and {budget_style} style in {currency}.
- Ensure total_amount = sum of all items' amount.
- Ensure daily_itinerary has EXACTLY {days} objects numbered 1 to {days}.
- Include 5 or 6 hotels spanning Budget, Mid-Range, and Splurge tiers.
- Keep descriptions vivid, practical, accurate, and genuinely helpful."""

    response = _invoke_llm(
        prompt,
        temperature=0.2,
        max_tokens=3600,
        preferred_model="openai/gpt-oss-120b",
        json_mode=True,
    )
    raw_content = str(response.content)
    parsed = _extract_json_object(raw_content)

    if not parsed:
        # Fallback structure if JSON parsing fails
        parsed = {
            "trip_title": f"{days} Days in {state['destination']}",
            "tagline": f"From {state['origin']} to {state['destination']} · {budget_style}",
            "trip_summary": raw_content[:900],
            "highlights": [f"Round-trip from {state['origin']}", f"{days}-day curated pace", f"{budget_style} stays"],
            "flight_info": {
                "route_overview": state.get("flight_results", ""),
                "airlines": [],
                "estimated_price_range": "See flight notes below",
                "booking_tip": "Compare flexible dates on Google Flights or Skyscanner.",
                "pricing_disclaimer": flight_data.get("pricing_note", "Live free flight APIs do not return ticket prices."),
            },
            "neighborhoods": [],
            "hotel_suggestions": [],
            "daily_itinerary": [],
            "budget_breakdown": {
                "currency": currency,
                "items": [],
                "total_amount": 0,
                "per_person_amount": 0,
                "total_display": "See summary",
                "per_person_display": "",
                "saving_tips": [],
            },
            "recommendations": {
                "essential_tips": ["Verify entry/visa requirements before booking.", "Purchase travel insurance."],
                "packing_list": ["Passport", "Adapter", "Comfortable walking shoes", "Daypack"],
                "getting_around": "Use local transit cards and offline maps.",
                "currency_payments": f"Carry small cash alongside a no-FX card ({currency}).",
                "etiquette_safety": "Keep digital copies of bookings and ID.",
                "useful_apps": ["Google Maps", "Google Translate"],
            },
        }

    # Recompute budget totals for consistency
    budget = parsed.get("budget_breakdown") or {}
    items = budget.get("items") or []
    computed_total = sum(float(i.get("amount") or 0) for i in items if isinstance(i, dict))
    if computed_total > 0:
        budget["total_amount"] = round(computed_total)
        budget["per_person_amount"] = round(computed_total / max(travelers, 1))
        if not budget.get("total_display"):
            budget["total_display"] = f"{budget['total_amount']:,} {currency}"
        if not budget.get("per_person_display"):
            budget["per_person_display"] = f"{budget['per_person_amount']:,} {currency}"
        parsed["budget_breakdown"] = budget

    # Attach verified metadata (airports, weather, sources)
    parsed["meta"] = {
        "origin": state["origin"],
        "destination": state["destination"],
        "days": days,
        "travelers": travelers,
        "start_date": state.get("start_date") or "",
        "budget_style": budget_style,
        "currency": currency,
        "interests": state.get("interests") or [],
        "flight_data": flight_data,
        "weather_data": weather_data,
        "sources": all_sources,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    markdown_report = _format_markdown_report(parsed, state)

    return {
        "sources": all_sources,
        "structured_plan": parsed,
        "final_response": markdown_report,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "messages": [AIMessage(content=markdown_report)],
    }


# Graph Compilation & PostgreSQL Checkpointing
_pool: Any = None
_checkpointer: Any = None
_travel_graph: Any = None
DB_STATUS: dict[str, Any] = {
    "connected": False,
    "backend": "memory",
    "message": "Not initialized yet",
}


def _init_session_table(pool: Any) -> None:
    """Create the trip_sessions table and ensure client_id isolation column exists."""
    with pool.connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trip_sessions (
                thread_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL DEFAULT 'legacy',
                trip_title TEXT NOT NULL,
                origin TEXT NOT NULL,
                destination TEXT NOT NULL,
                days INTEGER NOT NULL DEFAULT 7,
                travelers INTEGER NOT NULL DEFAULT 2,
                budget_style TEXT,
                currency TEXT,
                total_display TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        # Migrate existing tables created before client_id existed
        conn.execute(
            "ALTER TABLE trip_sessions ADD COLUMN IF NOT EXISTS client_id TEXT NOT NULL DEFAULT 'legacy';"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_trip_sessions_client_updated ON trip_sessions (client_id, updated_at DESC);"
        )


def _build_workflow() -> StateGraph:
    graph = StateGraph(TravelState)
    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("final_agent", final_agent)

    graph.add_edge(START, "flight_agent")
    graph.add_edge("flight_agent", "hotel_agent")
    graph.add_edge("hotel_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "final_agent")
    graph.add_edge("final_agent", END)
    return graph


def get_travel_graph() -> Any:
    """Compile and cache the LangGraph workflow with PostgresSaver or MemorySaver."""
    global _pool, _checkpointer, _travel_graph

    if _travel_graph is not None:
        return _travel_graph

    workflow = _build_workflow()
    db_url = get_database_url()

    if db_url and POSTGRES_LIBS_AVAILABLE:
        try:
            _pool = ConnectionPool(
                conninfo=db_url,
                min_size=1,
                max_size=6,
                timeout=15,
                kwargs={"autocommit": True, "row_factory": dict_row},
            )
            _checkpointer = PostgresSaver(_pool)
            _checkpointer.setup()
            _init_session_table(_pool)
            DB_STATUS.update(
                {
                    "connected": True,
                    "backend": "postgresql",
                    "message": "Connected to Render PostgreSQL (long-term memory active)",
                }
            )
            logger.info("Connected to PostgreSQL checkpointer successfully.")
        except Exception as exc:
            logger.error("PostgreSQL connection failed (%s); falling back to MemorySaver.", exc)
            _checkpointer = MemorySaver()
            DB_STATUS.update(
                {
                    "connected": False,
                    "backend": "memory",
                    "message": f"PostgreSQL unavailable ({exc}). Using temporary in-memory storage.",
                }
            )
    else:
        _checkpointer = MemorySaver()
        reason = (
            "DATABASE_URL is not set in .env"
            if not db_url
            else "psycopg / langgraph-checkpoint-postgres not installed"
        )
        DB_STATUS.update(
            {
                "connected": False,
                "backend": "memory",
                "message": f"{reason}. Running in local preview mode (memory resets on restart).",
            }
        )
        logger.warning(DB_STATUS["message"])

    _travel_graph = workflow.compile(checkpointer=_checkpointer)
    return _travel_graph


# Fallback registry used when DATABASE_URL is not configured
_MEMORY_SESSIONS: dict[str, dict[str, Any]] = {}


def save_session_metadata(
    thread_id: str,
    plan: dict[str, Any],
    payload: dict[str, Any],
    client_id: str = "legacy",
) -> None:
    title = plan.get("trip_title") or f"{payload.get('days', 7)} Days in {payload.get('destination', 'Trip')}"
    budget = plan.get("budget_breakdown") or {}
    total_display = budget.get("total_display") or ""
    now_iso = datetime.now(timezone.utc).isoformat()

    if DB_STATUS.get("connected") and _pool is not None:
        try:
            with _pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO trip_sessions
                        (thread_id, client_id, trip_title, origin, destination, days, travelers, budget_style, currency, total_display, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (thread_id) DO UPDATE SET
                        trip_title = EXCLUDED.trip_title,
                        total_display = EXCLUDED.total_display,
                        updated_at = NOW()
                    WHERE trip_sessions.client_id = EXCLUDED.client_id;
                    """,
                    (
                        thread_id,
                        client_id,
                        title,
                        payload.get("origin", ""),
                        payload.get("destination", ""),
                        int(payload.get("days", 7)),
                        int(payload.get("travelers", 1)),
                        payload.get("budget_style", "Mid-Range"),
                        payload.get("currency", "USD"),
                        total_display,
                    ),
                )
            return
        except Exception as exc:
            logger.warning("Failed to save session metadata to Postgres: %s", exc)

    _MEMORY_SESSIONS[thread_id] = {
        "thread_id": thread_id,
        "client_id": client_id,
        "trip_title": title,
        "origin": payload.get("origin", ""),
        "destination": payload.get("destination", ""),
        "days": int(payload.get("days", 7)),
        "travelers": int(payload.get("travelers", 1)),
        "budget_style": payload.get("budget_style", "Mid-Range"),
        "currency": payload.get("currency", "USD"),
        "total_display": total_display,
        "updated_at": now_iso,
    }


def _session_belongs_to(thread_id: str, client_id: str) -> bool:
    """Verify that thread_id is owned by the given browser client_id."""
    if DB_STATUS.get("connected") and _pool is not None:
        try:
            with _pool.connection() as conn:
                row = conn.execute(
                    "SELECT 1 FROM trip_sessions WHERE thread_id = %s AND client_id = %s;",
                    (thread_id, client_id),
                ).fetchone()
                return row is not None
        except Exception as exc:
            logger.warning("Failed to verify session ownership for %s: %s", thread_id, exc)
            return False

    rec = _MEMORY_SESSIONS.get(thread_id)
    return bool(rec and rec.get("client_id") == client_id)


def list_saved_sessions(client_id: str, limit: int = 20) -> list[dict[str, Any]]:
    if DB_STATUS.get("connected") and _pool is not None:
        try:
            with _pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT thread_id, trip_title, origin, destination, days, travelers,
                           budget_style, currency, total_display, created_at, updated_at
                    FROM trip_sessions
                    WHERE client_id = %s
                    ORDER BY updated_at DESC
                    LIMIT %s;
                    """,
                    (client_id, limit),
                ).fetchall()
                result = []
                for row in rows:
                    r = dict(row)
                    if r.get("created_at"):
                        r["created_at"] = r["created_at"].isoformat()
                    if r.get("updated_at"):
                        r["updated_at"] = r["updated_at"].isoformat()
                    result.append(r)
                return result
        except Exception as exc:
            logger.warning("Failed to list Postgres sessions: %s", exc)

    items = [s for s in _MEMORY_SESSIONS.values() if s.get("client_id") == client_id]
    items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return items[:limit]


def load_session_state(thread_id: str, client_id: str) -> dict[str, Any] | None:
    graph = get_travel_graph()
    if not _session_belongs_to(thread_id, client_id):
        return None
    try:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot or not snapshot.values:
            return None
        vals = snapshot.values
        plan = vals.get("structured_plan")
        if not plan:
            return None
        return {
            "thread_id": thread_id,
            "plan": plan,
            "markdown": vals.get("final_response", ""),
            "llm_calls": vals.get("llm_calls", 0),
        }
    except Exception as exc:
        logger.warning("Failed to load state for thread %s: %s", thread_id, exc)
        return None


def delete_saved_session(thread_id: str, client_id: str) -> bool:
    if not _session_belongs_to(thread_id, client_id):
        return False
    deleted = False
    if DB_STATUS.get("connected") and _pool is not None:
        try:
            with _pool.connection() as conn:
                cur = conn.execute(
                    "DELETE FROM trip_sessions WHERE thread_id = %s AND client_id = %s;",
                    (thread_id, client_id),
                )
                if cur.rowcount:
                    # Remove checkpoint rows for this thread
                    for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                        try:
                            conn.execute(f"DELETE FROM {tbl} WHERE thread_id = %s;", (thread_id,))
                        except Exception:
                            pass
                    deleted = True
        except Exception as exc:
            logger.warning("Failed to delete Postgres session %s: %s", thread_id, exc)

    rec = _MEMORY_SESSIONS.get(thread_id)
    if rec and rec.get("client_id") == client_id:
        del _MEMORY_SESSIONS[thread_id]
        deleted = True
    return deleted


def refine_existing_plan(thread_id: str, followup_message: str, client_id: str) -> dict[str, Any]:
    """Refine an existing checkpointed trip plan from a follow-up message."""
    graph = get_travel_graph()
    if not _session_belongs_to(thread_id, client_id):
        raise ValueError("No saved trip found for this browser.")
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values or not snapshot.values.get("structured_plan"):
        raise ValueError("No saved trip found for this conversation ID.")

    vals = snapshot.values
    current_plan = vals["structured_plan"]
    meta = current_plan.get("meta") or {}

    compact_plan = json.dumps(
        {k: v for k, v in current_plan.items() if k != "meta"},
        ensure_ascii=False,
    )
    prompt = f"""You previously created this travel plan JSON for a trip from {vals.get('origin')} to {vals.get('destination')}.
The user now asks to refine it:

USER FOLLOW-UP REQUEST: "{followup_message}"

CURRENT PLAN JSON (without meta):
{_compact_text(compact_plan, 7000)}

Update the plan to faithfully address the user's request while preserving the exact same JSON schema and realistic budget math (currency: {vals.get('currency', 'USD')}, travelers: {vals.get('travelers', 1)}).
Return ONLY the updated valid JSON object."""

    response = _invoke_llm(
        prompt,
        temperature=0.25,
        max_tokens=3600,
        preferred_model="openai/gpt-oss-120b",
        json_mode=True,
    )
    updated = _extract_json_object(str(response.content))
    if not updated:
        raise ValueError("Could not parse the refined itinerary. Please try rephrasing your request.")

    # Preserve verified metadata (weather, flight data, sources)
    updated["meta"] = meta
    budget = updated.get("budget_breakdown") or {}
    items = budget.get("items") or []
    total = sum(float(i.get("amount") or 0) for i in items if isinstance(i, dict))
    if total > 0:
        travelers = max(int(vals.get("travelers", 1)), 1)
        currency = vals.get("currency", "USD")
        budget["total_amount"] = round(total)
        budget["per_person_amount"] = round(total / travelers)
        budget["total_display"] = f"{budget['total_amount']:,} {currency}"
        budget["per_person_display"] = f"{budget['per_person_amount']:,} {currency}"
        updated["budget_breakdown"] = budget

    markdown_report = _format_markdown_report(updated, vals)

    # Persist refined state to the checkpointer
    graph.update_state(
        config,
        {
            "structured_plan": updated,
            "final_response": markdown_report,
            "llm_calls": int(vals.get("llm_calls", 0)) + 1,
            "messages": [
                HumanMessage(content=followup_message),
                AIMessage(content=f"Updated travel plan based on: {followup_message}"),
            ],
        },
        as_node="final_agent",
    )

    save_session_metadata(
        thread_id,
        updated,
        {
            "origin": vals.get("origin", ""),
            "destination": vals.get("destination", ""),
            "days": vals.get("days", 7),
            "travelers": vals.get("travelers", 1),
            "budget_style": vals.get("budget_style", "Mid-Range"),
            "currency": vals.get("currency", "USD"),
        },
        client_id=client_id,
    )

    return {
        "thread_id": thread_id,
        "plan": updated,
        "markdown": markdown_report,
        "llm_calls": int(vals.get("llm_calls", 0)) + 1,
    }


def make_initial_state(payload: dict[str, Any]) -> tuple[str, TravelState]:
    thread_id = payload.get("thread_id") or str(uuid.uuid4())
    origin = str(payload.get("origin", "")).strip()
    destination = str(payload.get("destination", "")).strip()
    days = max(1, min(14, int(payload.get("days") or 7)))
    travelers = max(1, min(10, int(payload.get("travelers") or 2)))
    start_date = str(payload.get("start_date") or "").strip()
    budget_style = str(payload.get("budget_style") or "Mid-Range").strip()
    budget_amount = str(payload.get("budget_amount") or "").strip()
    currency = str(payload.get("currency") or "USD").strip().upper()
    interests = [str(x).strip() for x in (payload.get("interests") or []) if str(x).strip()]
    notes = str(payload.get("notes") or "").strip()

    query_parts = [
        f"Plan a {days}-day trip from {origin} to {destination} for {travelers} traveler(s).",
        f"Budget style: {budget_style} ({currency}).",
    ]
    if budget_amount:
        query_parts.append(f"Target total budget: {budget_amount} {currency}.")
    if start_date:
        query_parts.append(f"Preferred start date: {start_date}.")
    if interests:
        query_parts.append(f"Interests: {', '.join(interests)}.")
    if notes:
        query_parts.append(f"Additional preferences: {notes}")

    user_query = " ".join(query_parts)

    state: TravelState = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "origin": origin,
        "destination": destination,
        "start_date": start_date,
        "days": days,
        "travelers": travelers,
        "budget_style": budget_style,
        "budget_amount": budget_amount,
        "currency": currency,
        "interests": interests,
        "flight_data": {},
        "weather_data": {},
        "sources": [],
        "flight_results": "",
        "hotel_results": "",
        "itinerary": "",
        "structured_plan": {},
        "final_response": "",
        "llm_calls": 0,
    }
    return thread_id, state
