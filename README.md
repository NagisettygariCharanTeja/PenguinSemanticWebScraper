# Penguin Scraper — AI Semantic Web Scraper

> Extract structured data from any website using plain English. No code. No selectors. No maintenance.

Most scrapers are like blindfolded librarians. If you move a book one inch to the left, they have a mental breakdown. Penguin is a librarian who can actually see.

**Live Demo:** [https://penguin-scraper-frontend.vercel.app](https://penguin-scraper-frontend.vercel.app)

---

## What Is This?

Penguin Scraper is a production-grade AI-powered web scraping backend that translates natural language requests into structured, downloadable data. Instead of writing CSS selectors or XPath expressions that break the moment a website updates its layout, you describe what you want in plain English and the system handles everything — query generation, browser automation, dynamic content, multi-page scraping, and post-extraction data refinement.

You type: `get all drink names and prices`

Penguin figures out the rest.

---

## The Problem It Solves

Traditional web scraping has three problems that have remained unsolved for years:

**Brittleness.** Scrapers depend on hardcoded selectors like `find_element(By.XPATH, '/div[2]/span[4]')`. The moment a developer renames a CSS class or restructures the DOM — which happens constantly — your scraper breaks silently.

**The dynamic content wall.** Most modern websites are Single Page Applications built with React or Vue. The data does not exist in the initial HTML — it loads via JavaScript after the page renders. Standard HTTP libraries fetch an empty shell.

**The expertise barrier.** Writing a reliable scraper for a non-trivial website requires deep knowledge of browser automation, DOM inspection, and anti-bot countermeasures. This puts meaningful data extraction out of reach for non-engineers.

Penguin addresses all three simultaneously by reasoning about what data *means* rather than where it *sits* in the HTML.

---

## How It Works

Penguin uses a multi-agent pipeline orchestrated by LangGraph. Each agent has a single, well-defined responsibility.

```
User Request
     │
     ▼
┌─────────────┐     cache hit     ┌──────────────────┐
│    Brain    │ ─────────────────▶│ QueryCacheManager│
│  (Gemini)   │◀─────────────────  └──────────────────┘
└─────────────┘     cache miss
     │  AgentQL query
     ▼
┌───────────────┐
│ DataExtractor │  Playwright + AgentQL
│               │  Handles SPAs, View All buttons,
│               │  lazy loading, anti-detection
└───────────────┘
     │  Structured JSON
     ▼
┌──────────────┐     pagination     ┌───────────────────┐
│              │ ──────────────────▶│ PaginationHandler │
│ DataExtractor│◀──────────────────  multi-page + dedup  │
│              │                   └───────────────────┘
└──────────────┘
     │
     ▼
┌──────────────┐
│ CSVGenerator │  Flattens JSON → dual CSV output
│              │  full (for refiner) + display (for user)
└──────────────┘
     │
     ▼
┌──────────────┐   optional, user-triggered
│ DataRefiner  │  Groq Llama 3.3 70B
│              │  Natural language → pandas code → execution
└──────────────┘
     │
     ▼
  session_id + 10-row preview + CSV download
```

---

## Features

- **Semantic extraction** — AgentQL locates data by meaning, not DOM position. Layout changes do not break it.
- **Dynamic content support** — Full Playwright browser handles JavaScript-rendered pages, SPAs, shadow DOMs, and lazy-loaded content natively.
- **Multi-page scraping** — Pagination across up to N pages with SHA-256 based deduplication to prevent duplicate items across pages.
- **Query caching** — Repeated scrapes of the same site skip the LLM call entirely. 68.4% cache hit rate observed across test runs.
- **Auto-filter detection** — If your request implies a filter ("only drinks", "items under RM50"), the system automatically applies it after extraction without a separate step.
- **Data refiner** — After extraction, manipulate your data in plain English: sort, filter, rename columns, add computed fields. Powered by Llama 3.3 70B via Groq.
- **Async job pattern** — Scraping runs as a background task. The API returns immediately with a job ID. No timeouts on long-running extractions.
- **Google OAuth** — User authentication with usage tracking.
- **Session management** — PostgreSQL-backed sessions with automatic 24-hour cleanup.

---

## Development History

Penguin was not built in a single step. It went through three distinct versions.

### V1 — LLM Selector Generation
The first approach fed raw HTML to an LLM and asked it to generate CSS selectors for the requested data. This worked on simple static pages but failed in production for three reasons: modern e-commerce sites have DOM trees exceeding 50,000 tokens which overwhelmed the context window, the approach returned empty results on SPAs since JavaScript-rendered content was absent from the raw HTML, and LLM-generated selectors were too specific to survive any layout change.

### V2 — Semantic Querying with AgentQL
V2 abandoned selectors entirely. Instead of asking *where* data is, the system now asks *what* it is. AgentQL uses accessibility tree analysis and computer vision to locate elements by their semantic role rather than their markup. Playwright replaced the requests library to handle dynamic content. LangGraph was introduced to manage the multi-step pipeline with typed state. This architecture validated the semantic approach and worked reliably across e-commerce, content, and news sites.

### V3 (Final) — Production System
V3 hardened V2 into a production system. Key additions: a completely rewritten Brain prompt enforcing zero-filtering-during-extraction and flat schema rules, QueryCacheManager for cost reduction, PaginationHandler for multi-page scraping, DataRefiner for post-extraction intelligence, dual CSV output (full metadata + clean display), auto-filter detection, and a full FastAPI backend with async job queuing, Google OAuth, and PostgreSQL session management.

---

## Performance

| Metric | Value |
|---|---|
| Average scrape latency | ~2.25 min (range: 1.5 — 3 min depending on pagination depth) |
| Cache hit rate | 68.4% across test runs |
| LLM cost reduction via cache | ~68% of Gemini calls eliminated |
| Pagination success rate | 100% (across recorded test cases) |

### Estimated API Cost Per Request

> These are approximations based on observed token counts and publicly listed pricing at time of development. Actual costs will vary.

| Component | Single-page scrape | 5-page scrape |
|---|---|---|
| Gemini 2.0 Flash | ~$0.0001 (cache miss) / ~$0.000015 (hit) | same |
| Groq Llama 3.3 70B | ~$0.001 (only if refinement used) | same |
| AgentQL | ~$0.006 | ~$0.016 |
| **Total worst case** | **~$0.007** | **~$0.017** |
| **Total (cache hit, no refine)** | **~$0.006** | **~$0.016** |

AgentQL dominates the cost. Gemini is negligible. Groq only applies when the user triggers a refinement. The free AgentQL tier (1,000 queries/month) covers approximately 330 single-page scrapes before paid usage begins.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| API Framework | FastAPI |
| Orchestration | LangGraph |
| Primary LLM | Google Gemini 2.0 Flash |
| Refinement LLM | Groq — Llama 3.3 70B Versatile |
| LLM Abstraction | LangChain |
| Browser Automation | Playwright (Async API) |
| Semantic Extraction | AgentQL |
| Data Processing | pandas |
| Database | PostgreSQL via psycopg2 |
| Authentication | Google OAuth 2.0 |
| Deployment | Railway (backend) / Vercel (frontend) |

---

## Project Structure

```
├── main.py          # FastAPI app — routes, auth, job queue, file serving
├── orchestrator.py  # LangGraph workflow, ScrapingState, session/user DB layer
├── agents.py        # Brain, DataExtractor, CSVGenerator, DataRefiner
├── utils.py         # QueryCacheManager, PaginationHandler
├── config.py        # Environment variable loading
└── downloads/       # Temporary CSV storage (auto-cleaned every 24h)
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/google` | Verify Google ID token, create/update user |
| POST | `/api/scrape` | Queue a scraping job, returns job_id immediately |
| GET | `/api/scrape/status/{job_id}` | Poll job status, returns preview + session_id on completion |
| POST | `/api/refine` | Apply natural language data operation to session CSV |
| GET | `/api/download/{session_id}` | Download CSV as penguin_extract.csv |
| DELETE | `/api/session/clear/{session_id}` | Delete session and CSV file |
| GET | `/api/health` | Server status, active session count, timestamp |

---

## Setup

### Prerequisites
- Python 3.10+
- PostgreSQL database
- API keys: Google Gemini, AgentQL, Groq, Google OAuth Client ID

### Installation

```bash
git clone <repository-url>
cd penguin-scraper-backend
pip install -r requirements.txt
playwright install chromium
playwright install-deps
```

### Environment Variables

```env
GEMINI_API_KEY=
AGENTQL_API_KEY=
GROQ_API_KEY=
GOOGLE_CLIENT_ID=
DATABASE_URL=
ALLOWED_ORIGINS=
```

### Run

```bash
uvicorn main:app --reload --port 8000
```

---

## Known Limitations

- **Login-gated sites** — The browser launches without saved session cookies. Pages behind authentication will not be accessible.
- **Advanced bot detection** — Cloudflare Turnstile and CAPTCHA challenges can prevent page load. Basic anti-detection measures (user agent, viewport, headers) are in place but will not bypass sophisticated protections.
- **Non-standard pagination** — The pagination handler uses the `?page=N` URL convention. Infinite scroll, cursor-based, and path-segment pagination are not currently supported.
- **In-memory job store** — The jobs dictionary resets on server restart. A Redis-backed store would be needed for high-availability deployments.
- **Ephemeral file storage** — CSVs are written to the local filesystem. On platforms with ephemeral storage, files are lost on restart. S3 or R2 integration is on the roadmap.

---

## Roadmap

- Output format agnosticism (JSON, Markdown, SQL, XML)
- Authenticated session scraping via cookie injection
- Persistent query cache in PostgreSQL or Redis
- Advanced pagination strategies (click-based, infinite scroll, cursor)
- Object storage for CSV files (S3 / Cloudflare R2)
- Multi-modal extraction via vision models for canvas and chart data
- Per-user rate limiting and usage quotas

---

## License

MIT
