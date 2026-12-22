"""FastAPI server serving the trip planner UI, SSE agent stream, saved trips API, and ReportLab PDF export."""

from __future__ import annotations

import asyncio
import html
import io
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    DB_STATUS,
    delete_saved_session,
    get_travel_graph,
    list_saved_sessions,
    load_session_state,
    make_initial_state,
    refine_existing_plan,
    save_session_metadata,
)

load_dotenv()


def _repair_ssl_cert_env() -> None:
    """Remove empty or stale CA bundle env vars before any HTTPS client initializes."""
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        if var in os.environ:
            val = os.environ[var].strip()
            if not val or not os.path.isfile(val):
                os.environ.pop(var, None)


_repair_ssl_cert_env()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Initialize LangGraph and PostgreSQL checkpointer on startup
    try:
        get_travel_graph()
    except Exception as exc:
        logger.warning("Startup graph init warning: %s", exc)
    yield


app = FastAPI(
    title="Your Trip Planner — Multi-Agent LangGraph App",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# Request Models
class TripRequest(BaseModel):
    origin: str = Field(..., min_length=2, max_length=120)
    destination: str = Field(..., min_length=2, max_length=120)
    days: int = Field(default=7, ge=1, le=14)
    travelers: int = Field(default=2, ge=1, le=10)
    start_date: str = Field(default="", max_length=40)
    budget_style: str = Field(default="Mid-Range", max_length=40)
    budget_amount: str = Field(default="", max_length=40)
    currency: str = Field(default="USD", max_length=10)
    interests: list[str] = Field(default_factory=list)
    notes: str = Field(default="", max_length=800)
    thread_id: str | None = None


class FollowUpRequest(BaseModel):
    thread_id: str = Field(..., min_length=4)
    message: str = Field(..., min_length=3, max_length=600)


class ExportPdfRequest(BaseModel):
    plan: dict[str, Any]
    markdown: str = ""


CLIENT_COOKIE_NAME = "wayfarer_client_id"
CLIENT_COOKIE_MAX_AGE = 60 * 60 * 24 * 365  # 1 year


def _get_or_create_client_id(request: Request) -> tuple[str, bool]:
    existing = (request.cookies.get(CLIENT_COOKIE_NAME) or "").strip()
    if re.fullmatch(r"[0-9a-f]{32}", existing):
        return existing, False
    return uuid.uuid4().hex, True


def _attach_client_cookie(response: Any, request: Request, client_id: str, is_new: bool) -> Any:
    if is_new:
        proto = request.headers.get("x-forwarded-proto", request.url.scheme).lower()
        response.set_cookie(
            key=CLIENT_COOKIE_NAME,
            value=client_id,
            max_age=CLIENT_COOKIE_MAX_AGE,
            httponly=True,
            samesite="lax",
            secure=(proto == "https"),
            path="/",
        )
    return response


# Page & Health Routes
@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    client_id, is_new = _get_or_create_client_id(request)
    resp = templates.TemplateResponse(request=request, name="index.html")
    return _attach_client_cookie(resp, request, client_id, is_new)


@app.get("/api/health")
async def health(request: Request) -> JSONResponse:
    client_id, is_new = _get_or_create_client_id(request)
    get_travel_graph()
    resp = JSONResponse(
        {
            "ok": True,
            "database": DB_STATUS,
            "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "tavily_configured": bool(os.getenv("TAVILY_API_KEY", "").strip()),
            "airlabs_configured": bool(os.getenv("AIRLABS_API_KEY", "").strip()),
            "flight_mode": (
                "airportsdata + AirLabs Free Tier + adsb.lol + Tavily"
                if os.getenv("AIRLABS_API_KEY", "").strip()
                else "airportsdata + adsb.lol + adsbdb + Tavily (100% keyless free)"
            ),
        }
    )
    return _attach_client_cookie(resp, request, client_id, is_new)


# Multi-Agent Workflow Endpoints
AGENT_META: dict[str, dict[str, Any]] = {
    "flight_agent": {
        "step": 1,
        "label": "Flight Agent",
        "start_msg": "Searching free live flight radar (adsb.lol), airportsdata & Tavily fares...",
        "done_msg": "Flight routes, hubs & estimated fares ready!",
        "next_agent": "hotel_agent",
    },
    "hotel_agent": {
        "step": 2,
        "label": "Hotel Agent",
        "start_msg": "Researching top neighborhoods & curated stays via Tavily web search...",
        "done_msg": "Hotel comparison across Budget, Mid-Range & Splurge ready!",
        "next_agent": "itinerary_agent",
    },
    "itinerary_agent": {
        "step": 3,
        "label": "Itinerary Agent",
        "start_msg": "Fetching Open-Meteo weather & crafting your day-by-day route...",
        "done_msg": "Day-by-day itinerary & local dining plan ready!",
        "next_agent": "final_agent",
    },
    "final_agent": {
        "step": 4,
        "label": "Final Response Agent",
        "start_msg": "Calculating budget breakdown, tips & assembling your travel guide...",
        "done_msg": "Your travel plan is stamped & ready!",
        "next_agent": None,
    },
}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/plan/stream")
async def stream_trip_plan(payload: TripRequest, request: Request) -> StreamingResponse:
    """Stream LangGraph node progress over Server-Sent Events."""
    client_id, is_new = _get_or_create_client_id(request)

    async def event_generator() -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def emit(event: str, data: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event, data))

        def run_graph() -> None:
            try:
                graph = get_travel_graph()
                thread_id, initial_state = make_initial_state(payload.model_dump())

                emit(
                    "init",
                    {
                        "thread_id": thread_id,
                        "db_connected": DB_STATUS.get("connected", False),
                        "origin": initial_state["origin"],
                        "destination": initial_state["destination"],
                        "days": initial_state["days"],
                    },
                )

                # Emit initial active state before graph finishes node 1
                first = AGENT_META["flight_agent"]
                emit(
                    "agent_start",
                    {
                        "agent": "flight_agent",
                        "step": first["step"],
                        "label": first["label"],
                        "message": first["start_msg"],
                    },
                )

                config = {"configurable": {"thread_id": thread_id}}
                final_state_data: dict[str, Any] = {}

                for update in graph.stream(initial_state, config=config, stream_mode="updates"):
                    for node_name, node_output in update.items():
                        meta = AGENT_META.get(node_name)
                        if not meta:
                            continue

                        if isinstance(node_output, dict):
                            final_state_data.update(node_output)

                        extra: dict[str, Any] = {}
                        if node_name == "flight_agent" and isinstance(node_output, dict):
                            fd = node_output.get("flight_data") or {}
                            dep = fd.get("origin_airport") or {}
                            arr = fd.get("destination_airport") or {}
                            if dep.get("iata") and arr.get("iata"):
                                extra["route_badge"] = f"{dep['iata']} → {arr['iata']}"
                            if fd.get("estimated_direct_duration"):
                                extra["duration"] = fd["estimated_direct_duration"]
                        elif node_name == "itinerary_agent" and isinstance(node_output, dict):
                            wd = node_output.get("weather_data") or {}
                            if wd.get("available"):
                                extra["weather_badge"] = f"{wd['temp_c']}°C · {wd['condition']}"

                        emit(
                            "agent_done",
                            {
                                "agent": node_name,
                                "step": meta["step"],
                                "label": meta["label"],
                                "message": meta["done_msg"],
                                **extra,
                            },
                        )

                        next_agent = meta.get("next_agent")
                        if next_agent:
                            nxt = AGENT_META[next_agent]
                            emit(
                                "agent_start",
                                {
                                    "agent": next_agent,
                                    "step": nxt["step"],
                                    "label": nxt["label"],
                                    "message": nxt["start_msg"],
                                },
                            )

                plan = final_state_data.get("structured_plan") or {}
                markdown = final_state_data.get("final_response") or ""
                save_session_metadata(thread_id, plan, payload.model_dump(), client_id=client_id)

                emit(
                    "complete",
                    {
                        "thread_id": thread_id,
                        "plan": plan,
                        "markdown": markdown,
                        "llm_calls": final_state_data.get("llm_calls", 4),
                        "db_backend": DB_STATUS.get("backend", "memory"),
                    },
                )
            except Exception as exc:
                logger.exception("Error while running LangGraph workflow")
                emit("error", {"message": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = loop.run_in_executor(None, run_graph)

        while True:
            item = await queue.get()
            if item is None:
                break
            event_name, event_data = item
            yield _sse(event_name, event_data)

        await task

    resp = StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    return _attach_client_cookie(resp, request, client_id, is_new)


@app.post("/api/plan")
async def generate_trip_plan(payload: TripRequest, request: Request) -> JSONResponse:
    """Non-streaming JSON endpoint."""
    client_id, is_new = _get_or_create_client_id(request)
    try:
        graph = get_travel_graph()
        thread_id, initial_state = make_initial_state(payload.model_dump())
        config = {"configurable": {"thread_id": thread_id}}
        result = await asyncio.to_thread(graph.invoke, initial_state, config)
        plan = result.get("structured_plan") or {}
        save_session_metadata(thread_id, plan, payload.model_dump(), client_id=client_id)
        resp = JSONResponse(
            {
                "thread_id": thread_id,
                "plan": plan,
                "markdown": result.get("final_response", ""),
                "llm_calls": result.get("llm_calls", 4),
            }
        )
        return _attach_client_cookie(resp, request, client_id, is_new)
    except Exception as exc:
        logger.exception("Trip generation failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/followup")
async def followup_refinement(payload: FollowUpRequest, request: Request) -> JSONResponse:
    """Refine a saved trip owned by the current browser."""
    client_id, is_new = _get_or_create_client_id(request)
    try:
        updated = await asyncio.to_thread(
            refine_existing_plan, payload.thread_id, payload.message, client_id
        )
        return _attach_client_cookie(JSONResponse(updated), request, client_id, is_new)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Follow-up refinement failed")
        raise HTTPException(status_code=500, detail=str(exc))


# Saved Trips API (scoped per browser cookie)
@app.get("/api/sessions")
async def get_sessions(request: Request) -> JSONResponse:
    client_id, is_new = _get_or_create_client_id(request)
    get_travel_graph()
    sessions = await asyncio.to_thread(list_saved_sessions, client_id, 25)
    resp = JSONResponse({"database": DB_STATUS, "sessions": sessions})
    return _attach_client_cookie(resp, request, client_id, is_new)


@app.get("/api/sessions/{thread_id}")
async def get_session(thread_id: str, request: Request) -> JSONResponse:
    client_id, _ = _get_or_create_client_id(request)
    data = await asyncio.to_thread(load_session_state, thread_id, client_id)
    if not data:
        raise HTTPException(status_code=404, detail="Saved trip not found.")
    return JSONResponse(data)


@app.delete("/api/sessions/{thread_id}")
async def remove_session(thread_id: str, request: Request) -> JSONResponse:
    client_id, _ = _get_or_create_client_id(request)
    ok = await asyncio.to_thread(delete_saved_session, thread_id, client_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Saved trip not found.")
    return JSONResponse({"deleted": ok, "thread_id": thread_id})


# PDF Export (ReportLab)
def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=False)


def _safe_filename(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    return f"{slug[:50] or 'travel-plan'}.pdf"


def _build_pdf_bytes(plan: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=str(plan.get("trip_title") or "Travel Itinerary"),
        author="Your Trip Planner",
    )

    terracotta = colors.HexColor("#D45D3A")
    teal = colors.HexColor("#1F6E78")
    ink = colors.HexColor("#1E242B")
    muted = colors.HexColor("#5C6570")
    sand = colors.HexColor("#F7F2E8")
    border = colors.HexColor("#E4DACB")

    base = getSampleStyleSheet()
    s_kicker = ParagraphStyle(
        "Kicker",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        textColor=colors.HexColor("#FDE8E0"),
        leading=11,
        spaceAfter=3,
    )
    s_title = ParagraphStyle(
        "HeroTitle",
        parent=base["Title"],
        fontName="Times-Bold",
        fontSize=24,
        textColor=colors.white,
        leading=28,
        alignment=0,
        spaceAfter=4,
    )
    s_tagline = ParagraphStyle(
        "HeroTagline",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        textColor=colors.HexColor("#F5EDE2"),
        leading=14,
    )
    s_h2 = ParagraphStyle(
        "SectionH2",
        parent=base["Heading2"],
        fontName="Times-Bold",
        fontSize=15,
        textColor=ink,
        spaceBefore=12,
        spaceAfter=5,
        leading=18,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.3,
        textColor=ink,
        leading=13.5,
        spaceAfter=4,
    )
    s_muted = ParagraphStyle(
        "Muted",
        parent=base["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.4,
        textColor=muted,
        leading=11.5,
        spaceAfter=4,
    )
    s_day_head = ParagraphStyle(
        "DayHead",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.2,
        textColor=teal,
        leading=13,
    )
    s_cell = ParagraphStyle(
        "Cell",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        textColor=ink,
        leading=11.5,
    )
    s_cell_bold = ParagraphStyle(
        "CellBold",
        parent=s_cell,
        fontName="Helvetica-Bold",
    )

    story: list[Any] = []
    meta = plan.get("meta") or {}
    origin = meta.get("origin") or ""
    dest = meta.get("destination") or ""
    days = meta.get("days") or len(plan.get("daily_itinerary") or [])
    travelers = meta.get("travelers") or 1
    style_lbl = meta.get("budget_style") or ""
    currency = meta.get("currency") or "USD"

    fd = meta.get("flight_data") or {}
    dep = fd.get("origin_airport") or {}
    arr = fd.get("destination_airport") or {}
    route_str = f"{dep.get('iata') or origin}  →  {arr.get('iata') or dest}"

    # Hero Banner Table
    hero_content = [
        [Paragraph(_esc(f"YOUR TRIP PLANNER  ·  {route_str.upper()}  ·  {days} DAYS  ·  {travelers} TRAVELER(S)"), s_kicker)],
        [Paragraph(_esc(plan.get("trip_title") or f"{days} Days in {dest}"), s_title)],
        [Paragraph(_esc(plan.get("tagline") or f"Curated {style_lbl} guide from {origin} to {dest}"), s_tagline)],
    ]
    hero_tbl = Table(hero_content, colWidths=[178 * mm])
    hero_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), terracotta),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 14),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 15),
                ("TOPPADDING", (0, 1), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -2), 1),
            ]
        )
    )
    story.append(hero_tbl)
    story.append(Spacer(1, 5 * mm))

    # Quick stats strip
    budget = plan.get("budget_breakdown") or {}
    weather = meta.get("weather_data") or {}
    stat_cells = [
        [
            Paragraph("<b>ROUTE</b><br/>" + _esc(route_str), s_cell),
            Paragraph("<b>EST. TOTAL</b><br/>" + _esc(budget.get("total_display") or f"See section 5 ({currency})"), s_cell),
            Paragraph("<b>FLIGHT TIME</b><br/>" + _esc(fd.get("estimated_direct_duration") or "Varies by hub"), s_cell),
            Paragraph(
                "<b>WEATHER</b><br/>"
                + _esc(f"{weather['temp_c']}°C, {weather['condition']}" if weather.get("available") else "Seasonal check"),
                s_cell,
            ),
        ]
    ]
    stat_tbl = Table(stat_cells, colWidths=[44.5 * mm] * 4)
    stat_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), sand),
                ("BOX", (0, 0), (-1, -1), 0.6, border),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(stat_tbl)

    # 1. Trip Summary
    story.append(Paragraph("1. Trip Summary", s_h2))
    story.append(HRFlowable(width="100%", thickness=0.8, color=terracotta, spaceAfter=4))
    for para in str(plan.get("trip_summary") or "").split("\n"):
        if para.strip():
            story.append(Paragraph(_esc(para.strip()), s_body))
    highlights = plan.get("highlights") or []
    if highlights:
        story.append(Paragraph("<b>Highlights:</b> " + "  •  ".join(_esc(h) for h in highlights), s_body))

    # 2. Flight Information
    fi = plan.get("flight_info") or {}
    story.append(Paragraph("2. Flight Information", s_h2))
    story.append(HRFlowable(width="100%", thickness=0.8, color=teal, spaceAfter=4))
    if fi.get("route_overview"):
        story.append(Paragraph(_esc(fi["route_overview"]), s_body))
    airlines = fi.get("airlines") or []
    if airlines:
        f_rows = [[Paragraph("Airline", s_cell_bold), Paragraph("Route / Stops", s_cell_bold), Paragraph("Duration", s_cell_bold), Paragraph("Est. Fare", s_cell_bold)]]
        for al in airlines[:6]:
            f_rows.append(
                [
                    Paragraph(_esc(al.get("name")), s_cell),
                    Paragraph(_esc(al.get("stops")), s_cell),
                    Paragraph(_esc(al.get("duration")), s_cell),
                    Paragraph(_esc(al.get("price_est")), s_cell),
                ]
            )
        ft = Table(f_rows, colWidths=[45 * mm, 56 * mm, 32 * mm, 45 * mm], repeatRows=1)
        ft.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), teal),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, sand]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(ft)
        story.append(Spacer(1, 2 * mm))
    if fi.get("estimated_price_range"):
        story.append(Paragraph(f"<b>Estimated Round-Trip Range:</b> {_esc(fi['estimated_price_range'])}", s_body))
    if fi.get("booking_tip"):
        story.append(Paragraph(f"<b>Booking Tip:</b> {_esc(fi['booking_tip'])}", s_body))
    story.append(
        Paragraph(
            _esc(
                fi.get("pricing_disclaimer")
                or "Note: Free live flight APIs do not provide real-time ticket pricing; estimated fares are researched from the web."
            ),
            s_muted,
        )
    )

    # 3. Hotel Suggestions
    hotels = plan.get("hotel_suggestions") or []
    story.append(Paragraph("3. Hotel Suggestions", s_h2))
    story.append(HRFlowable(width="100%", thickness=0.8, color=terracotta, spaceAfter=4))
    if hotels:
        h_rows = [[Paragraph("Property", s_cell_bold), Paragraph("Tier", s_cell_bold), Paragraph("Area", s_cell_bold), Paragraph("Nightly Est.", s_cell_bold), Paragraph("Why Stay", s_cell_bold)]]
        for h in hotels[:8]:
            h_rows.append(
                [
                    Paragraph(_esc(h.get("name")), s_cell_bold),
                    Paragraph(_esc(h.get("tier")), s_cell),
                    Paragraph(_esc(h.get("neighborhood")), s_cell),
                    Paragraph(_esc(h.get("nightly_rate")), s_cell),
                    Paragraph(_esc(h.get("why_stay")), s_cell),
                ]
            )
        ht = Table(h_rows, colWidths=[38 * mm, 20 * mm, 28 * mm, 25 * mm, 67 * mm], repeatRows=1)
        ht.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), ink),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, sand]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(ht)

    # 4. Day-by-Day Itinerary
    daily = plan.get("daily_itinerary") or []
    story.append(Paragraph("4. Day-by-Day Itinerary", s_h2))
    story.append(HRFlowable(width="100%", thickness=0.8, color=teal, spaceAfter=4))
    for d in daily:
        block = [
            Paragraph(
                f"DAY {int(d.get('day', 0)):02d} — {_esc(d.get('title'))}  "
                f"<font size='8' color='#5C6570'>({_esc(d.get('theme') or d.get('neighborhood'))} · {_esc(d.get('estimated_daily_cost'))})</font>",
                s_day_head,
            ),
            Paragraph(f"<b>Morning:</b> {_esc(d.get('morning'))}", s_body),
            Paragraph(f"<b>Afternoon:</b> {_esc(d.get('afternoon'))}", s_body),
            Paragraph(f"<b>Evening:</b> {_esc(d.get('evening'))}", s_body),
        ]
        if d.get("dining"):
            block.append(Paragraph(f"<b>Dining:</b> {_esc(d.get('dining'))}", s_body))
        if d.get("tip"):
            block.append(Paragraph(f"<b>Tip:</b> {_esc(d.get('tip'))}", s_muted))
        card = Table([[block]], colWidths=[178 * mm])
        card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), sand),
                    ("LINEBEFORE", (0, 0), (0, -1), 2.5, terracotta),
                    ("BOX", (0, 0), (-1, -1), 0.4, border),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(KeepTogether([card, Spacer(1, 3 * mm)]))

    # 5. Estimated Budget
    story.append(Paragraph("5. Estimated Budget", s_h2))
    story.append(HRFlowable(width="100%", thickness=0.8, color=terracotta, spaceAfter=4))
    b_items = budget.get("items") or []
    if b_items:
        b_rows = [[Paragraph("Category", s_cell_bold), Paragraph("Total", s_cell_bold), Paragraph("Per Person", s_cell_bold), Paragraph("Notes", s_cell_bold)]]
        for bi in b_items:
            b_rows.append(
                [
                    Paragraph(_esc(bi.get("category")), s_cell_bold),
                    Paragraph(_esc(bi.get("total_display") or f"{bi.get('amount', 0):,} {currency}"), s_cell),
                    Paragraph(_esc(bi.get("per_person_display") or f"{bi.get('per_person', 0):,} {currency}"), s_cell),
                    Paragraph(_esc(bi.get("notes")), s_cell),
                ]
            )
        b_rows.append(
            [
                Paragraph("ESTIMATED TOTAL", s_cell_bold),
                Paragraph(_esc(budget.get("total_display") or f"{budget.get('total_amount', 0):,} {currency}"), s_cell_bold),
                Paragraph(_esc(budget.get("per_person_display") or f"{budget.get('per_person_amount', 0):,} {currency}"), s_cell_bold),
                Paragraph(_esc(f"{travelers} traveler(s) · {days} days"), s_cell_bold),
            ]
        )
        bt = Table(b_rows, colWidths=[38 * mm, 32 * mm, 32 * mm, 76 * mm], repeatRows=1)
        bt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), terracotta),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BACKGROUND", (0, -1), (-1, -1), sand),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#FBF8F3")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(bt)

    saving_tips = budget.get("saving_tips") or []
    if saving_tips:
        story.append(Spacer(1, 2 * mm))
        story.append(Paragraph("<b>Money-Saving Tips:</b> " + "  •  ".join(_esc(t) for t in saving_tips), s_body))

    # 6. Final Recommendations
    recs = plan.get("recommendations") or {}
    story.append(Paragraph("6. Final Recommendations", s_h2))
    story.append(HRFlowable(width="100%", thickness=0.8, color=teal, spaceAfter=4))
    for tip in recs.get("essential_tips") or []:
        story.append(Paragraph(f"•  {_esc(tip)}", s_body))
    if recs.get("getting_around"):
        story.append(Paragraph(f"<b>Getting Around:</b> {_esc(recs['getting_around'])}", s_body))
    if recs.get("currency_payments"):
        story.append(Paragraph(f"<b>Currency & Payments:</b> {_esc(recs['currency_payments'])}", s_body))
    if recs.get("etiquette_safety"):
        story.append(Paragraph(f"<b>Etiquette & Safety:</b> {_esc(recs['etiquette_safety'])}", s_body))
    packing = recs.get("packing_list") or []
    if packing:
        story.append(Paragraph(f"<b>Packing Checklist:</b> {', '.join(_esc(p) for p in packing)}", s_body))
    apps = recs.get("useful_apps") or []
    if apps:
        story.append(Paragraph(f"<b>Useful Apps:</b> {', '.join(_esc(a) for a in apps)}", s_body))

    story.append(Spacer(1, 6 * mm))
    story.append(
        Paragraph(
            "Generated by Your Trip Planner — LangGraph Multi-Agent Workflow (Groq, Tavily Search, "
            "Open-Meteo, airportsdata & adsb.lol). Verify live flight fares and visa requirements before booking.",
            s_muted,
        )
    )

    doc.build(story)
    return buffer.getvalue()


@app.post("/api/export-pdf")
async def export_pdf(payload: ExportPdfRequest) -> StreamingResponse:
    """Generate and download a styled PDF report for the trip plan."""
    try:
        pdf_bytes = await asyncio.to_thread(_build_pdf_bytes, payload.plan)
        filename = _safe_filename(str(payload.plan.get("trip_title") or "travel-plan"))
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        logger.exception("PDF generation failed")
        raise HTTPException(status_code=500, detail=f"PDF export failed: {exc}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
