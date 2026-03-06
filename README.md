# Asap MOM.MY — AI Meeting Intelligence

> Paste a meeting transcript. Get structured minutes, action items, email delivery, and cross-meeting resolution tracking — all in seconds.

---

## What It Does

Asap MOM.MY runs a local HuggingFace transformer model to turn raw meeting transcripts into structured Minutes of Meeting (MOM). It extracts decisions, assigns action items to owners, detects risks, scores how much previous work has been resolved, and emails the full MOM to your team automatically.

---

## Features

### Core Generation
- Paste any transcript — speaker-labelled (`John: We will delay release`) or plain paragraphs
- Runs `knkarthick/meeting-summary-samsum` locally via HuggingFace Transformers
- Auto-detects device: MPS (Apple Silicon) → CUDA (GPU) → CPU fallback
- Configurable summary length (Brief / Standard / Detailed) and beam width

### Structured Output
| Section | What it extracts |
|---|---|
| Meeting Summary | 5–8 bullet points from the model |
| Decisions Made | Formally rephrased as "The team agreed to…" |
| Action Items | Owner, due date (parsed from natural language), status |
| Risks & Open Questions | Flagged concerns with type badge |

### Action Item Intelligence
- Due dates parsed from natural language: "by Friday", "end of week", "next week", "tomorrow"
- Converted to ISO dates with Google Calendar add links
- Mark as Done button persists resolved status to history
- Warnings generated when owner or due date is missing

### Work Resolved Score
- Cross-references current meeting action items against all past sessions
- Calculates percentage resolved with stop-word filtering (no false matches on "the team will")
- Shows resolved count, pending count, overdue items
- Unresolved past items surfaced at top of every new generation

### Confidence Score
- High / Medium / Low rating per generation
- Based on transcript length, sections populated, and missing owners

### Email System
- Full MOM broadcast email with styled HTML template
- Personal task checklist email to each action item owner
- Four send modes:
  - **None** — no email
  - **All Members** — entire members directory
  - **Select** — pick specific members by name
  - **By Dept** — email one department/group only
- Extra email addresses always supported alongside any mode
- Gmail SMTP with App Password auth, certifi SSL fix for macOS

### Members Directory
- Persistent address book (`members.json`)
- Fields: Name, Email, Role, Company, Department
- Auto-populates attendee checklist and email recipient lists
- Add / update / delete with full table view

### Departments & Groups
- Organise members into named departments (`groups.json`)
- Tag each MOM with a department for context
- "By Dept" send mode emails only that group
- Members can be in multiple groups; fallback matches `department` field on member

### Meeting History
- Every generation saved to `mom_history.json` (capped at 100 sessions)
- Click any history card to reload that session
- Clears entirely with one button

### Export
- **JSON** — full structured MOM data download
- **Markdown** — copy-to-clipboard formatted report with tables

### Settings
- API base URL and API key stored in `localStorage`
- SMTP Test button hits `/health` and reports live connection status

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| AI Model | `knkarthick/meeting-summary-samsum` (BART fine-tuned on SAMSum) |
| ML Framework | PyTorch, HuggingFace Transformers |
| Email | Python smtplib + certifi (SSL) |
| Concurrency | filelock (safe concurrent JSON access) |
| Frontend | Single HTML file — vanilla JS, CSS variables, no framework |
| Fonts | Syne + Syne Mono (Google Fonts) |

---

## Project Structure

```
mom-asap/
├── api.py              # FastAPI backend — all routes and logic
├── email_service.py    # SMTP email functions (MOM + checklist)
├── asap_mom.html       # Frontend — single-file app
├── .env                # Secrets (never commit this)
├── .env.example        # Template for environment variables
├── requirements.txt    # Python dependencies
├── mom_history.json    # Auto-created — meeting history (max 100)
├── members.json        # Auto-created — member address book
└── groups.json         # Auto-created — departments/groups
```

---

## Setup

### 1. Clone and create virtual environment

```bash
cd ~/Desktop/mom-asap
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install fastapi uvicorn transformers torch python-dotenv filelock certifi
```

### 3. Configure environment

Copy `.env.example` to `.env` and fill in your values:

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=you@gmail.com
SMTP_PASSWORD=xxxx xxxx xxxx xxxx   # Gmail App Password
FROM_NAME=Asap MOM.MY
ALLOWED_ORIGIN=*
API_KEY=                             # Optional — leave blank for dev
```

**Gmail setup:** Google Account → Security → 2-Step Verification → App Passwords → create one → use as `SMTP_PASSWORD`.

### 4. Run the backend

```bash
uvicorn api:app --reload
```

API runs at `http://localhost:8000`. Docs at `http://localhost:8000/docs`.

### 5. Open the frontend

Open `asap_mom.html` directly in your browser. No build step needed.

---

## API Endpoints

| Method | Route | Description |
|---|---|---|
| POST | `/generate` | Generate MOM from transcript |
| POST | `/send_email` | Manually send MOM for a saved session |
| POST | `/mark_resolved` | Mark an action item as done |
| GET | `/history` | Get all saved sessions |
| DELETE | `/history` | Clear all history |
| GET | `/members` | List all members |
| POST | `/members` | Add or update a member |
| DELETE | `/members/{name}` | Remove a member |
| GET | `/groups` | List all departments |
| POST | `/groups` | Create a department |
| DELETE | `/groups/{name}` | Delete a department |
| POST | `/groups/{group}/add_member/{name}` | Add member to group |
| DELETE | `/groups/{group}/remove_member/{name}` | Remove member from group |
| GET | `/health` | API + SMTP status check |

---

## Email Send Modes

When generating or manually sending a MOM, you choose who receives it:

| Mode | Who gets the email |
|---|---|
| None | Nobody (email skipped) |
| All Members | Every member in your directory |
| Select | Members you tick individually |
| By Dept | All members belonging to a specific department/group |

Action item owners always receive a personal checklist email regardless of mode, as long as their email is in the members directory.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `SMTP_HOST` | Yes | SMTP server hostname |
| `SMTP_PORT` | Yes | SMTP port (587 for TLS) |
| `SMTP_USER` | Yes | Sender email address |
| `SMTP_PASSWORD` | Yes | App Password (not your account password) |
| `FROM_NAME` | No | Display name in sent emails |
| `ALLOWED_ORIGIN` | No | CORS origin (`*` for dev) |
| `API_KEY` | No | Secret key for `/send_email` auth |

---

## Security Notes

- API key uses `hmac.compare_digest` for constant-time comparison (timing attack safe)
- All JSON data files use `filelock` for concurrent access safety
- Input validation: transcripts must be 20–20,000 characters
- SMTP credentials are read at request time, never cached at module level
- Set `ALLOWED_ORIGIN` to your actual frontend domain in production
- Never commit `.env` to version control

---

## Deployment

For local use, `uvicorn api:app --reload` is sufficient.

For internet deployment, the backend requires a persistent server with ~500MB RAM for the model. Recommended options:

- **HuggingFace Spaces (Docker)** — free tier, designed for ML models, ~2 min cold start
- **Railway** — $5/month, persistent, deploys from GitHub
- **Render** — free tier sleeps on inactivity, paid stays live

The frontend (`asap_mom.html`) is a static file — deploy to Vercel, Netlify, or any static host. Update the API URL in Settings after deploying the backend.

---

## License

MIT — free to use, modify, and distribute.
