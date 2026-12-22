# Wayfarer — Multi-Agent Travel Planner

A multi-agent travel planning web app built with **LangGraph**, **Groq**, **Tavily Search**, **free flight & weather APIs**, **PostgreSQL** long-term memory (`langgraph-checkpoint-postgres`), and **FastAPI**.

Enter your departure city, destination, trip length, budget style, and interests to get flight options, hotel suggestions, a day-by-day itinerary, a budget breakdown, and a downloadable PDF report.

---

## Project Structure

```text
Your-Trip-Planner-/
├── static/
│   ├── script.js          # SSE streaming client, report rendering, charts, and PDF export
│   └── style.css          # Editorial layout, animations, and print styles
├── templates/
│   └── index.html         # Trip planner form, agent tracker, report view, and history drawer
├── tools/
│   ├── __init__.py
│   ├── flight_tool.py     # Airport lookup, live ADS-B traffic, optional AirLabs, and weather
│   └── tavily_tool.py     # Tavily web search wrapper
├── .env                   # Local environment variables (gitignored)
├── .gitignore
├── app.py                 # FastAPI server, SSE endpoints, saved trips API, and PDF export
├── backend.py             # LangGraph workflow and PostgreSQL checkpointer
├── requirements.txt
└── README.md
```

---

## Workflow

```text
START → flight_agent → hotel_agent → itinerary_agent → final_agent → END
```

Each node updates the shared `TravelState` and saves checkpoints to PostgreSQL via `PostgresSaver`. Saved trips are isolated per browser using an anonymous `HttpOnly` cookie (`wayfarer_client_id`), so each visitor only sees and edits their own trips.

---

## Data Sources & Stack

| Component | Service / Library | Notes |
|---|---|---|
| Orchestration | `langgraph` | 4-node stateful workflow |
| LLM | Groq (`openai/gpt-oss-120b` & `openai/gpt-oss-20b`) | Free tier with automatic fallback |
| Web Search | Tavily Search (`langchain-tavily`) | Airlines, hotels, attractions, and tips |
| Airport & Country Lookup | `airportsdata` + `pycountry` | Offline IATA/ICAO lookup |
| Live Flight Radar | `api.adsb.lol` + `api.adsbdb.com` | Keyless live traffic and callsign lookup |
| Optional Schedules | AirLabs `/v9/routes` | Optional via `AIRLABS_API_KEY` |
| Weather | Open-Meteo API | Keyless current weather and 5-day forecast |
| Memory | Render PostgreSQL (`psycopg` + `PostgresSaver`) | Persistent checkpoints and trip history |
| PDF Export | ReportLab | Pure-Python PDF generation |

> Free live flight/ADS-B APIs do not return real-time ticket pricing. Estimated round-trip fares are researched via Tavily web search and flagged accordingly in the UI and PDF.

---

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env`

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require
AIRLABS_API_KEY=
```

- When using **Render PostgreSQL** locally, paste the **External Database URL** (`sslmode=require` is appended automatically for remote hosts).
- On first startup, LangGraph creates its checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) alongside `trip_sessions`. You can browse them in **pgAdmin**.
- If `DATABASE_URL` is omitted, the app falls back to in-memory storage (`MemorySaver`).

### 3. Run the server

```bash
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** in your browser.
