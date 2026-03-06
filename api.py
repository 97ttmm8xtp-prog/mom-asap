from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re, logging, json, os, hmac
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv
from filelock import FileLock
from email_service import send_mom_email, send_checklist_email, test_smtp_connection

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.info(f"SMTP_USER loaded: {'yes' if os.getenv('SMTP_USER') else 'NO - check .env path'}")

app = FastAPI(title="Asap MOM.MY API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if os.getenv("ALLOWED_ORIGIN") == "*" else [os.getenv("ALLOWED_ORIGIN", "http://localhost:3000")],
    allow_methods=["*"],
    allow_headers=["*"],
)

SAVE_PATH    = "knkarthick/meeting-summary-samsum"
HISTORY_FILE = "mom_history.json"
LOCK_FILE    = HISTORY_FILE + ".lock"
MEMBERS_FILE = "members.json"
MEMBERS_LOCK = MEMBERS_FILE + ".lock"

GROUPS_FILE  = "groups.json"
GROUPS_LOCK  = GROUPS_FILE + ".lock"

# Max sessions to keep in history to prevent file bloat
MAX_HISTORY  = 100

device = (
    torch.device("mps")  if torch.backends.mps.is_available()  else
    torch.device("cuda") if torch.cuda.is_available()           else
    torch.device("cpu")
)
logger.info(f"Using device: {device}")
logger.info("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(SAVE_PATH)
model     = AutoModelForSeq2SeqLM.from_pretrained(SAVE_PATH).to(device)
model.eval()
logger.info("Model ready.")


# ── Stop words for resolution scoring ─────────────────────────────
STOP_WORDS = {
    'the','a','an','and','or','but','in','on','at','to','for','of','with',
    'by','from','is','was','will','shall','be','been','being','have','has',
    'had','do','does','did','not','this','that','these','those','it','its',
    'we','our','us','team','please','should','would','could','may','might',
    'all','any','each','both','few','more','most','other','some','such',
    'than','then','so','if','as','up','out','about','into','through','after'
}


# ── History ────────────────────────────────────────────────────────
def load_history() -> List[Dict]:
    with FileLock(LOCK_FILE):
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
    return []

def save_history(history: List[Dict]):
    # Trim to max to prevent unbounded growth
    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]
    with FileLock(LOCK_FILE):
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)


# ── Members ────────────────────────────────────────────────────────
def load_members() -> List[Dict]:
    with FileLock(MEMBERS_LOCK):
        if os.path.exists(MEMBERS_FILE):
            with open(MEMBERS_FILE, "r") as f:
                return json.load(f)
    return []

def save_members(members: List[Dict]):
    with FileLock(MEMBERS_LOCK):
        with open(MEMBERS_FILE, "w") as f:
            json.dump(members, f, indent=2)



# ── Groups/Departments ─────────────────────────────────────────────
def load_groups() -> List[Dict]:
    with FileLock(GROUPS_LOCK):
        if os.path.exists(GROUPS_FILE):
            with open(GROUPS_FILE, "r") as f:
                return json.load(f)
    return []

def save_groups(groups: List[Dict]):
    with FileLock(GROUPS_LOCK):
        with open(GROUPS_FILE, "w") as f:
            json.dump(groups, f, indent=2)


# ── Member / group email helpers ───────────────────────────────────
def get_all_member_emails() -> List[str]:
    return [m["email"].strip() for m in load_members() if m.get("email", "").strip()]

def get_member_email(name: str) -> Optional[str]:
    if not name: return None
    for m in load_members():
        if m.get("name", "").lower().strip() == name.lower().strip():
            e = m.get("email", "").strip()
            return e if e else None
    return None

def get_emails_for_names(names: List[str]) -> List[str]:
    """Resolve member names → emails (case-insensitive)."""
    members = load_members()
    m_map   = {m["name"].lower().strip(): m["email"].strip()
               for m in members if m.get("email", "").strip()}
    result  = []
    for n in names:
        email = m_map.get(n.lower().strip())
        if email:
            result.append(email)
        else:
            logger.warning(f"No email found for member: '{n}'")
    return result

def get_group_member_emails(group_name: str) -> List[str]:
    """
    Return emails for all members of a group/department.
    Falls back to matching members whose department field equals group_name.
    """
    for g in load_groups():
        if g["name"].lower().strip() == group_name.lower().strip():
            emails = get_emails_for_names(g.get("members", []))
            logger.info(f"Group '{group_name}' → {emails}")
            return emails
    # Fallback: members whose department field matches
    emails = [m["email"].strip() for m in load_members()
              if m.get("department","").lower().strip() == group_name.lower().strip()
              and m.get("email","").strip()]
    logger.info(f"Dept fallback '{group_name}' → {emails}")
    return emails


# ── Unified email dispatch ─────────────────────────────────────────
def dispatch_emails(
    session:     Dict,
    send_all:    bool      = False,
    send_dept:   str       = "",
    send_to:     List[str] = [],
    extra:       List[str] = [],
) -> Dict:
    """
    Single dispatch function.  Priority:
      1. send_all=True  → all members
      2. send_dept set  → that dept/group's members
      3. send_to names  → resolve those names
      4. extra only     → just extra addresses
    Always deduplicates, always sends checklists to action item owners.
    """
    recipients: List[str] = list(extra)

    if send_all:
        recipients += get_all_member_emails()
    elif send_dept:
        dept_emails = get_group_member_emails(send_dept)
        if not dept_emails:
            logger.warning(f"No emails found for dept '{send_dept}'. "
                           "Check that members are in the group and have emails.")
        recipients += dept_emails
    elif send_to:
        recipients += get_emails_for_names(send_to)

    # Deduplicate, drop blanks
    all_to = list(dict.fromkeys(e.strip() for e in recipients if e.strip()))

    if not all_to:
        logger.warning("dispatch_emails: no recipients — skipping")
        return {"status": "skipped", "reason": "No recipients found"}

    logger.info(f"Dispatching MOM → {len(all_to)} recipients: {all_to}")

    result = send_mom_email(
        to_emails    = all_to,
        meeting_id   = session.get("meeting_id", ""),
        meeting_date = session.get("date", ""),
        attendees    = session.get("attendees", []),
        summary      = session.get("meeting_summary", []),
        decisions    = session.get("decisions", []),
        action_items = session.get("action_items", []),
        risks        = session.get("risks_open_questions", []),
        department   = session.get("department", "")
    )

    # Personal checklists to action item owners
    owner_tasks: Dict[str, List] = {}
    for item in session.get("action_items", []):
        owner = item.get("owner")
        if owner: owner_tasks.setdefault(owner, []).append(item)

    for owner, tasks in owner_tasks.items():
        owner_email = get_member_email(owner)
        if owner_email:
            try:
                send_checklist_email(
                    to_email     = owner_email,
                    owner_name   = owner,
                    meeting_id   = session.get("meeting_id", ""),
                    meeting_date = session.get("date", ""),
                    tasks        = tasks,
                    department   = session.get("department", "")
                )
                logger.info(f"Checklist → {owner} <{owner_email}>")
            except Exception as e:
                logger.warning(f"Checklist failed for {owner}: {e}")

    return result


# ── API key check (constant-time) ──────────────────────────────────
def verify_api_key(key: Optional[str]) -> bool:
    expected = os.getenv("API_KEY", "")
    if not expected:
        return True  # No key configured → open (dev mode)
    if not key:
        return False
    return hmac.compare_digest(key, expected)


# ── Model helper ───────────────────────────────────────────────────
def rephrase(prompt: str, max_len: int = 60) -> str:
    try:
        enc       = tokenizer(prompt, return_tensors="pt", max_length=256, truncation=True)
        input_ids = enc["input_ids"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                max_length=max_len,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
        result = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        if META_INSTRUCTION_RE.match(result) or len(result) < 5:
            return prompt
        return result
    except Exception as e:
        logger.warning(f"rephrase failed: {e}")
        return prompt


# ── Date helpers ───────────────────────────────────────────────────
def normalize_due_date(raw: str, meeting_date: str) -> Optional[str]:
    if not raw:
        return None
    raw = raw.lower().strip()
    try:
        base = datetime.strptime(meeting_date, "%Y-%m-%d") if meeting_date else datetime.today()
    except Exception:
        base = datetime.today()
    day_map = {"monday":0,"tuesday":1,"wednesday":2,"thursday":3,
               "friday":4,"saturday":5,"sunday":6}
    for day, wd in day_map.items():
        if day in raw:
            delta = (wd - base.weekday()) % 7
            delta = delta if delta > 0 else 7
            return (base + timedelta(days=delta)).strftime("%Y-%m-%d")
    if "end of week" in raw:
        return (base + timedelta(days=max((4 - base.weekday()) % 7, 1))).strftime("%Y-%m-%d")
    if "end of month" in raw:
        import calendar
        return base.replace(day=calendar.monthrange(base.year, base.month)[1]).strftime("%Y-%m-%d")
    if "next week" in raw:
        return (base + timedelta(weeks=1)).strftime("%Y-%m-%d")
    if "tomorrow" in raw:
        return (base + timedelta(days=1)).strftime("%Y-%m-%d")
    if "today" in raw:
        return base.strftime("%Y-%m-%d")
    for fmt in ["%d/%m", "%m/%d", "%d-%m"]:
        try:
            d = datetime.strptime(raw.split()[-1], fmt).replace(year=base.year)
            return d.strftime("%Y-%m-%d")
        except:
            pass
    return None


# ── Transcript normalizer ──────────────────────────────────────────
def normalize_transcript(transcript: str) -> str:
    lines      = transcript.strip().split('\n')
    normalized = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r'^[A-Z][a-z]+\s*:', line):
            normalized.append(line)
        else:
            sentences = re.split(r'(?<=[.!?])\s+', line)
            for s in sentences:
                if s.strip():
                    normalized.append(f"Speaker: {s.strip()}")
    return '\n'.join(normalized)


# ── Summary into bullet points ─────────────────────────────────────
def make_summary_bullets(raw_summary: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?])\s+', raw_summary.strip())
    bullets = []
    for s in sentences:
        s = s.strip().rstrip('.')
        if not s or len(s) < 15:
            continue
        if META_INSTRUCTION_RE.match(s):
            continue
        s = s[0].upper() + s[1:] if s else s
        bullets.append(s)
    if len(bullets) == 1 and ',' in bullets[0]:
        parts = [p.strip() for p in bullets[0].split(',') if len(p.strip()) > 15]
        if len(parts) >= 2:
            bullets = [p[0].upper() + p[1:] for p in parts]
    return bullets[:8]


# ── Regex constants ────────────────────────────────────────────────
DUE_RE = re.compile(
    r'by\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|'
    r'end of week|end of month|next week|\d{1,2}[\/\-]\d{1,2})', re.I)

META_INSTRUCTION_RE = re.compile(
    r'^(rewrite|generate|convert|extract|instruction|summarize|classify|'
    r'identify|list|provide|give|return|output|format|create a|write a|'
    r'please|note:|rule|step)', re.I)

IGNORE_RE = re.compile(
    r'^(hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|'
    r'i agree|sounds good|that\'s fine|ok|okay|sure|alright|noted|got it|agreed|'
    r'great|perfect|absolutely|definitely|of course|no problem|makes sense|'
    r'right|yes|no|yep|nope|cool|awesome)[\s!.,]*$', re.I)

QUESTION_RE = re.compile(
    r'^(should|can|could|would|do we|are we|shall we|is it|will it|'
    r'what if|how about|what do|why|when|where|who|which)\b', re.I)

LETS_RE = re.compile(r"^let['\u2019]?s\b", re.I)

STATUS_UPDATE_RE = re.compile(
    r'\b(has been|have been|was completed|is completed|is done|has started|'
    r'have started|is finished|are finished|is partially|has been completed|'
    r'already|still in progress|currently|at the moment|as of now|'
    r'is working on|has worked|was tested|has tested|has been integrated|'
    r'has been reviewed|has been fixed|has been deployed|is running|'
    r'is live|has gone live)\b', re.I)

MEETING_SCHEDULE_RE = re.compile(
    r'\b(meet again|next meeting|follow.?up meeting|review meeting|'
    r'schedule a meeting|set up a meeting|hold the next|reconvene|'
    r'catch up on|sync up|touch base)\b', re.I)

DECISION_WE_WILL = re.compile(
    r'\bwe will\s+(delay|postpone|proceed|cancel|launch|release|adopt|use|'
    r'move|continue|push|skip|hold|approve|reject|implement|deploy|finalize|'
    r'monitor|review|meet|discuss|evaluate|pause|stop|start|begin)\b', re.I)

DECISION_EXPLICIT = re.compile(
    r'\b(it was decided|the team agreed|team has decided|we have decided|'
    r'we agreed|was approved|was confirmed|was finalized|was rejected|'
    r'decided to|agreed to|confirmed to|approved to|going to proceed|'
    r'proceed with|moving forward with|signed off|locked in|chosen to|'
    r'selected to|postponed|cancelled|delay the release|delay release|'
    r'will delay|will postpone|will proceed|will cancel|will launch|'
    r'that makes sense|makes sense to|alright we will|alright, we)\b', re.I)

RISK_RE = re.compile(
    r'\b(might|could affect|could cause|could fail|could delay|risk|'
    r'concern|issue|unclear|unsure|blocker|challenge|worried|'
    r'depends on|problem|bug|error|might fail|might delay|might respond|'
    r'not sure|uncertain|stuck|blocked|affect integration|'
    r'instability|jeopardize|hinder|performance issue|'
    r'may respond|may fail|may cause|may affect|may delay|'
    r'potential issue|potential risk|could impact)\b', re.I)

PERSON_SUBJ  = re.compile(r'^(i|he|she|they|you)\s*$', re.I)
WE_SUBJ      = re.compile(r'^we\s*$', re.I)

PROJECT_SUBJ = re.compile(
    r'\b(release|deployment|project|product|feature|system|app|application|'
    r'service|platform|design|architecture|plan|schedule|timeline|sprint|'
    r'launch|rollout|version|build|pipeline|api|database|ui|backend|frontend|'
    r'the team|team|it|this|meeting|review|testing|integration)\b', re.I)

ACTION_VERBS = re.compile(
    r'\b(complete|finish|fix|send|create|update|prepare|schedule|review|submit|'
    r'implement|deploy|test|write|build|set up|reach out|follow up|share|upload|'
    r'push|merge|integrate|handle|take care of|assigned to|responsible for|'
    r'document|present|verify|validate|coordinate|notify|check|close|open|'
    r'deliver|provide|resolve|investigate|analyse|analyze|draft|approve|'
    r'confirm|coordinate|escalate|raise|report)\b', re.I)

SHORTHAND_WILL = re.compile(r"\b(i'll|he'll|she'll|they'll)\b", re.I)

CALENDAR_WORDS = {
    'monday','tuesday','wednesday','thursday','friday','saturday','sunday',
    'january','february','march','april','may','june','july','august',
    'september','october','november','december','next','last','this','today','tomorrow'
}


# ── Smart classifier ───────────────────────────────────────────────
def classify_sentence(content: str, speaker_owner: Optional[str],
                      all_names: Optional[set] = None) -> str:
    c = content.strip()
    if all_names is None:
        all_names = set()

    if META_INSTRUCTION_RE.match(c):             return 'none'
    if IGNORE_RE.match(c):                       return 'none'
    if c.endswith('?') or QUESTION_RE.match(c):  return 'none'
    if LETS_RE.match(c):                         return 'none'
    if STATUS_UPDATE_RE.search(c):               return 'none'
    if MEETING_SCHEDULE_RE.search(c):            return 'decision'
    if DECISION_WE_WILL.search(c):               return 'decision'
    if DECISION_EXPLICIT.search(c):              return 'decision'
    if RISK_RE.search(c):                        return 'risk'

    if re.search(r'\bwill\b|\bshall\b', c, re.I):
        subj_match = re.match(r'^([\w\s]{1,25}?)\s+(?:will|shall)\b', c, re.I)
        subject    = subj_match.group(1).strip().lower() if subj_match else ""

        is_person_pronoun = bool(PERSON_SUBJ.match(subject))
        is_we             = bool(WE_SUBJ.match(subject))
        is_project        = bool(PROJECT_SUBJ.search(subject))
        is_named_person   = (
            (speaker_owner is not None and speaker_owner.lower() == subject) or
            any(n.lower() == subject for n in all_names
                if n.lower() not in CALENDAR_WORDS)
        )

        if is_project:        return 'decision'
        if is_we:             return 'decision'
        if is_person_pronoun: return 'action'
        if is_named_person:   return 'action'
        if speaker_owner:     return 'action'
        return 'decision'

    if SHORTHAND_WILL.search(c) and speaker_owner: return 'action'
    if ACTION_VERBS.search(c) and speaker_owner:   return 'action'

    return 'none'


# ── Structure extractor ────────────────────────────────────────────
def extract_structure(transcript: str, meeting_date: str = ""):
    lines     = transcript.split('\n')
    decisions = []
    actions   = []
    risks     = []
    owner_re  = re.compile(r'^([A-Z][a-z]+)\s*:')
    all_names = set(re.findall(r'^([A-Z][a-z]+)\s*:', transcript, re.MULTILINE))
    all_names.discard("Speaker")

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if META_INSTRUCTION_RE.match(line):
            continue

        m     = owner_re.match(line)
        owner = m.group(1) if m else None
        if owner:
            content = line[len(owner)+1:].strip()
        else:
            content = line
        if owner == "Speaker":
            owner = None

        sentences = re.split(r'(?<=[.!?])\s+|(?<=\w),\s+(?=[A-Z])', content)

        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 8:
                continue
            if META_INSTRUCTION_RE.match(sent):
                continue

            effective_owner = owner
            name_in_sent    = re.match(r'^([A-Z][a-z]+)\s+(will|shall|is going)', sent)
            if name_in_sent and name_in_sent.group(1) in all_names:
                effective_owner = name_in_sent.group(1)

            label = classify_sentence(sent, effective_owner, all_names)

            if label == 'decision':
                rephrased = rephrase(
                    f"Rewrite as one formal meeting decision sentence. "
                    f"Start with 'The team decided to' or 'The team agreed to'. "
                    f"Only output the sentence. Sentence: {sent}", 65)
                decisions.append({
                    "text":     rephrased,
                    "speaker":  owner,
                    "evidence": line
                })

            elif label == 'action':
                due_match = DUE_RE.search(sent)
                raw_due   = due_match.group(0) if due_match else None
                iso_due   = normalize_due_date(raw_due, meeting_date) if raw_due else None
                rephrased = rephrase(
                    f"Rewrite as one formal action item sentence. "
                    f"Include owner name and task. Only output the sentence. "
                    f"Sentence: {sent}", 65)
                actions.append({
                    "task":     rephrased,
                    "owner":    effective_owner,
                    "due_date": iso_due,
                    "due_raw":  raw_due,
                    "evidence": line,
                    "status":   "Pending"
                })

            elif label == 'risk':
                risk_type = RISK_RE.search(sent)
                risks.append({
                    "text":    sent,
                    "speaker": owner,
                    "type":    risk_type.group(1).capitalize() if risk_type else "Risk"
                })

    def dedupe(items, key="text"):
        seen, out = set(), []
        for item in items:
            sig = item[key][:40].lower()
            if sig not in seen:
                seen.add(sig)
                out.append(item)
        return out

    return dedupe(decisions, "text")[:10], dedupe(actions, "task")[:10], dedupe(risks, "text")[:8]


# ── Resolution scoring (with stop word filtering) ──────────────────
def meaningful_words(text: str) -> set:
    """Extract words from text, filtering out stop words."""
    words = set(re.findall(r'\w+', text.lower()))
    return words - STOP_WORDS

def compute_resolution_score(current_actions: List[Dict], history: List[Dict]) -> Dict:
    if not history:
        return {"score": None, "resolved": 0, "total": 0, "overdue": 0, "pending": []}
    today            = datetime.today().strftime("%Y-%m-%d")
    all_past_actions = [a for s in history for a in s.get("action_items", [])]
    if not all_past_actions:
        return {"score": None, "resolved": 0, "total": 0, "overdue": 0, "pending": []}

    current_text = " ".join([a.get("task", "") for a in current_actions])
    current_words = meaningful_words(current_text)

    resolved, overdue, pending = 0, 0, []
    for past in all_past_actions:
        if past.get("resolved") or past.get("status") == "Resolved":
            resolved += 1
            continue
        # Use meaningful words only (stop words filtered)
        task_words = meaningful_words(past.get("task", ""))
        overlap    = task_words & current_words
        due        = past.get("due_date")
        is_overdue = bool(due and due < today)
        # Require at least 3 meaningful (non-stop) word matches
        if len(task_words) > 0 and len(overlap) >= min(3, len(task_words)):
            resolved += 1
        else:
            if is_overdue:
                overdue += 1
            pending.append({
                "task":    past.get("task", ""),
                "owner":   past.get("owner"),
                "due":     due,
                "overdue": is_overdue
            })
    total = len(all_past_actions)
    return {
        "score":    round((resolved / total) * 100) if total else None,
        "resolved": resolved,
        "total":    total,
        "overdue":  overdue,
        "pending":  pending[:5]
    }


# ── Confidence scoring ─────────────────────────────────────────────
def compute_confidence(summary: List, decisions: List, actions: List,
                       risks: List, transcript_len: int):
    """
    Returns (label, score) where label is 'high'|'medium'|'low'
    and score is a float 0.0–1.0.
    """
    # Base score from transcript length (longer = more signal)
    base = min(transcript_len / 2000, 1.0) * 0.10

    # Output completeness score
    out_sc = (0.30 if len(summary)   >= 3 else len(summary) * 0.10) + \
             (0.25 if decisions              else 0.0)                 + \
             (0.25 if actions                else 0.0)                 + \
             (0.10 if risks                  else 0.0)

    # Penalty: action items with no owner reduce confidence
    no_owner = sum(1 for a in actions if not a.get("owner"))
    penalty  = min(no_owner * 0.07, 0.25)

    score = round(min(max(base + out_sc - penalty, 0.0), 1.0), 2)

    if score >= 0.70:
        label = "high"
    elif score >= 0.40:
        label = "medium"
    else:
        label = "low"

    return label, score


class TranscriptRequest(BaseModel):
    transcript:  str
    meeting_id:  str           = "unknown"
    date:        Optional[str] = ""
    attendees:   List[str]     = []
    emails:      List[str]     = []       # extra explicit addresses
    send_email:  bool          = False    # send to ALL members
    send_to:     List[str]     = []       # specific member names
    send_dept:   str           = ""       # dept/group to send to
    department:  str           = ""       # tag for the MOM itself
    max_length:  int           = 150
    num_beams:   int           = 4

class MarkResolvedRequest(BaseModel):
    session_index: int
    action_index:  int

class SendEmailRequest(BaseModel):
    session_index: int
    to_emails:     List[str]   = []
    send_to_names: List[str]   = []
    send_all:      bool        = False
    send_dept:     str         = ""

class Member(BaseModel):
    name:       str
    email:      str
    role:       Optional[str] = ""
    company:    Optional[str] = ""
    department: Optional[str] = ""

class Group(BaseModel):
    name:        str
    description: Optional[str] = ""
    members:     List[str]     = []


# ── Routes ─────────────────────────────────────────────────────────
@app.post("/generate")
async def generate_minutes(req: TranscriptRequest):
    if not req.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript is empty.")
    if len(req.transcript) < 20:
        raise HTTPException(status_code=400, detail="Transcript too short.")
    if len(req.transcript) > 20000:
        raise HTTPException(status_code=400, detail="Transcript too long (max 20,000 chars).")
    try:
        normalized = normalize_transcript(req.transcript)

        enc       = tokenizer(normalized[:4000], return_tensors="pt",
                              max_length=512, truncation=True)
        input_ids = enc["input_ids"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                max_length=req.max_length,
                num_beams=req.num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        raw_summary     = tokenizer.decode(out[0], skip_special_tokens=True)
        summary_bullets = make_summary_bullets(raw_summary)

        decisions, actions, risks = extract_structure(normalized, req.date or "")

        history              = load_history()
        resolution           = compute_resolution_score(actions, history)
        pending_from_history = resolution.get("pending", [])
        pending_from_history = [
            p for p in pending_from_history
            if not META_INSTRUCTION_RE.match(p.get("task", ""))
        ]

        conf_label, conf_score = compute_confidence(summary_bullets, decisions, actions, risks, len(req.transcript))

        session = {
            "meeting_id":           req.meeting_id,
            "date":                 req.date or datetime.today().strftime("%Y-%m-%d"),
            "attendees":            req.attendees,
            "department":           req.department or "",
            "meeting_summary":      summary_bullets,
            "decisions":            decisions,
            "action_items":         actions,
            "risks_open_questions": risks,
            "confidence":           conf_label,
            "confidence_score":     conf_score,
            "saved_at":             datetime.now().isoformat()
        }
        history.append(session)
        save_history(history)
        # session_index is always the last item after save
        actual_index = min(len(history) - 1, MAX_HISTORY - 1)

        # ── Email dispatch ────────────────────────────────────────
        email_result = None
        needs_email  = req.send_email or req.send_dept or req.send_to or req.emails
        if needs_email:
            try:
                email_result = dispatch_emails(
                    session   = session,
                    send_all  = req.send_email,
                    send_dept = req.send_dept or "",
                    send_to   = req.send_to,
                    extra     = req.emails,
                )
            except Exception as e:
                logger.warning(f"Email dispatch failed: {e}")
                email_result = {"status": "error", "reason": str(e)}

        logger.info(
            f"Generated — {req.meeting_id} | dept={req.department} | "
            f"summary={len(summary_bullets)} | decisions={len(decisions)} | "
            f"actions={len(actions)} | risks={len(risks)} | conf={conf_label}({conf_score}) | "
            f"email={'sent' if email_result else 'skipped'}")

        return {
            "meeting_id":           req.meeting_id,
            "date":                 req.date,
            "attendees":            req.attendees,
            "department":           req.department,
            "meeting_summary":      summary_bullets,
            "decisions":            decisions,
            "action_items":         actions,
            "risks_open_questions": risks,
            "confidence":           conf_label,
            "confidence_score":     conf_score,
            "warnings":             [],
            "resolution":           resolution,
            "pending_from_history": pending_from_history,
            "session_index":        actual_index,
            "email_result":         email_result
        }
    except Exception as e:
        import traceback
        logger.error(f"Generation failed: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
def get_history():
    return load_history()

@app.delete("/history")
def clear_history():
    save_history([])
    return {"status": "cleared"}

@app.post("/mark_resolved")
def mark_resolved(req: MarkResolvedRequest):
    history = load_history()
    try:
        history[req.session_index]["action_items"][req.action_index]["resolved"] = True
        history[req.session_index]["action_items"][req.action_index]["status"]   = "Resolved"
        save_history(history)
        return {"status": "ok"}
    except IndexError:
        raise HTTPException(status_code=404, detail="Item not found.")


@app.post("/send_email")
def send_email_route(req: SendEmailRequest, x_api_key: Optional[str] = Header(None)):
    if not verify_api_key(x_api_key):
        raise HTTPException(status_code=401, detail="Unauthorized")

    history = load_history()
    try:
        session = history[req.session_index]
    except IndexError:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        result = dispatch_emails(
            session   = session,
            send_all  = req.send_all,
            send_dept = req.send_dept or "",
            send_to   = req.send_to_names,
            extra     = req.to_emails,
        )
        if result.get("status") == "error":
            raise HTTPException(status_code=500, detail=result.get("reason"))
        logger.info(f"Manual send complete: {result}")
        return {"status": "Email sent successfully", "detail": result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Members routes ─────────────────────────────────────────────────
@app.get("/members")
def get_members():
    return load_members()

@app.post("/members")
def add_member(member: Member):
    members = load_members()
    # Update if name already exists, otherwise append
    for i, m in enumerate(members):
        if m["name"].lower() == member.name.lower():
            members[i] = member.dict()
            save_members(members)
            return {"status": "updated", "member": member.dict()}
    members.append(member.dict())
    save_members(members)
    return {"status": "added", "member": member.dict()}

@app.delete("/members/{name}")
def delete_member(name: str):
    members = load_members()
    members = [m for m in members if m["name"].lower() != name.lower()]
    save_members(members)
    return {"status": "deleted"}


@app.get("/groups")
def get_groups():
    return load_groups()

@app.post("/groups")
def create_group(group: Group):
    groups = load_groups()
    for i, g in enumerate(groups):
        if g["name"].lower() == group.name.lower():
            groups[i] = group.dict(); save_groups(groups)
            return {"status": "updated", "group": group.dict()}
    groups.append(group.dict()); save_groups(groups)
    return {"status": "created", "group": group.dict()}

@app.delete("/groups/{name}")
def delete_group(name: str):
    groups = [g for g in load_groups() if g["name"].lower() != name.lower()]
    save_groups(groups)
    return {"status": "deleted"}

@app.post("/groups/{group_name}/add_member/{member_name}")
def add_member_to_group(group_name: str, member_name: str):
    groups = load_groups()
    for g in groups:
        if g["name"].lower() == group_name.lower():
            if member_name not in g.get("members", []):
                g.setdefault("members", []).append(member_name)
            save_groups(groups)
            return {"status": "ok", "group": g}
    raise HTTPException(status_code=404, detail="Group not found.")

@app.delete("/groups/{group_name}/remove_member/{member_name}")
def remove_member_from_group(group_name: str, member_name: str):
    groups = load_groups()
    for g in groups:
        if g["name"].lower() == group_name.lower():
            g["members"] = [m for m in g.get("members", []) if m != member_name]
            save_groups(groups)
            return {"status": "ok", "group": g}
    raise HTTPException(status_code=404, detail="Group not found.")


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "model": SAVE_PATH, "smtp": test_smtp_connection()}