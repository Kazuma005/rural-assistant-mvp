# Agentic Rural Assistant: Government Services Assistant

A university research demo of an **agentic AI assistant** that helps rural
citizens interact with government schemes: understanding scheme details
(via Retrieval-Augmented Generation), checking eligibility, filling out and
submitting applications, and tracking application status.

Milestones so far:

- **Milestone 1** — Agentic tool-calling Government Assistant with mock
  application tools and a live "agent reasoning" UI.
- **Milestone 2** — Replaced hardcoded scheme knowledge with a real **RAG
  pipeline** (document loading → chunking → embeddings → ChromaDB →
  retrieval), exposed to the agent as a `search_government_documents` tool.
- **Milestone 3** (this update) — Replaced in-memory-only state with a
  **persistent local SQLite database** (user profile, applications, tasks,
  notifications) and made the assistant **proactive**: it greets returning
  users with a summary of outstanding work instead of waiting to be asked,
  and a status **dashboard** sits above the chat showing profile, active
  applications, pending tasks, and notifications live.



---

## 1. Architecture

```
project/
├── app.py                         # Streamlit UI (chat, agent actions, retrieved context)
├── requirements.txt
├── .env.example
│
├── agents/
│   └── government_agent.py        # GovernmentAgent: the tool-calling agent loop
│
├── tools/
│   └── government_tools.py        # search_government_documents + application tools
│
├── prompts/
│   └── system_prompt.py           # System prompt: RAG vs. action routing rules
│
├── utils/
│   └── llm.py                     # OpenAI-compatible ChatOpenAI factory
│
├── rag/                            # --- Milestone 2: RAG pipeline ---
│   ├── loader.py                   # Loads PDFs/TXTs from docs/, seeds samples if empty
│   ├── vector_store.py             # Chunking + embeddings + persisted ChromaDB
│   ├── embeddings.py                # OpenAI embeddings, auto-fallback to HuggingFace
│   └── retriever.py                 # Top-k retrieval with similarity scores
│
├── docs/                           # --- Milestone 2: source knowledge base ---
│   ├── pm_kisan.txt
│   ├── ayushman_bharat.txt
│   └── pm_awas.txt
│
├── chroma_db/                      # Persisted vector store (created on first run)
│
└── assets/
```

<!-- ### Why no `AgentExecutor` / `initialize_agent`?

`GovernmentAgent` uses the **modern LangChain tool-calling pattern**
directly, rather than the legacy `initialize_agent` / `AgentExecutor` APIs:

1. Tools are bound to the chat model with `llm.bind_tools(tools)`.
2. The model is invoked on the running message list.
3. If the model's response includes `tool_calls`, each tool (including the
   RAG retrieval tool) is executed locally and its result is appended as a
   `ToolMessage`.
4. The loop repeats until the model responds with plain text, or a safety
   iteration limit is reached.

This keeps the agent loop fully transparent and easy to extend later
(e.g. a LangGraph migration), without depending on a higher-level executor
abstraction.

--- -->

## 2. How RAG works

Milestone 2 replaces the old hardcoded `_SCHEME_INFO` dictionary of scheme
descriptions with a real retrieval pipeline over plain-text/PDF source
documents:

```
docs/*.txt, docs/*.pdf
        │  (rag/loader.py)
        ▼
  Load documents (one Document per .txt file, one per PDF page)
        │  (rag/vector_store.py)
        ▼
  Chunk with RecursiveCharacterTextSplitter
  (chunk_size=800, chunk_overlap=120)
        │  (rag/embeddings.py)
        ▼
  Embed each chunk
  (OpenAI text-embedding-3-small, or HuggingFace all-MiniLM-L6-v2 fallback)
        │  (rag/vector_store.py)
        ▼
  Persist to a local ChromaDB collection (chroma_db/)
        │  (rag/retriever.py)
        ▼
  search_documents(query, k=4) → top-k chunks with source + similarity score
        │  (tools/government_tools.py)
        ▼
  search_government_documents tool → JSON results → LLM synthesizes an answer
```

The agent (via its system prompt) is instructed to call
`search_government_documents` for **any informational question** ("What is
PM Kisan?", "Who is eligible for Ayushman Bharat?", "What documents does
PMAY require?") and to answer strictly from the retrieved passages — never
from its own general knowledge. Application actions (`check_eligibility`,
`fill_application`, `submit_application`, `track_application`) are
unchanged from Milestone 1 and do not involve retrieval.

### Embeddings: OpenAI or local HuggingFace, automatically

`rag/embeddings.py` picks the embedding backend automatically:

- If `OPENAI_API_KEY` is set → uses `OpenAIEmbeddings` (`text-embedding-3-small`
  by default).
- Otherwise → automatically falls back to a local HuggingFace
  sentence-transformers model (`all-MiniLM-L6-v2`), which needs no API key
  and runs entirely on-device.

Both paths implement the same `.embed_documents()` / `.embed_query()`
interface, so the rest of the pipeline (chunking, storage, retrieval)
doesn't need to know or care which one is active.

### Persistence: embeddings are not recomputed on every launch

`rag/vector_store.py` persists the ChromaDB collection to `chroma_db/`.
On each app launch it:

1. Checks whether `chroma_db/` already contains a built collection.
2. Checks a small marker file (`chroma_db/.embedding_kind`) recording
   whether that collection was built with OpenAI or HuggingFace embeddings.
3. If a valid, matching collection exists → loads it directly, **no
   re-embedding**.
4. If it's missing, or the embedding backend has changed since it was
   built (e.g. you added/removed `OPENAI_API_KEY`) → automatically
   rebuilds the collection, since vectors from different embedding models
   aren't comparable.

To force a full rebuild manually (e.g. after editing existing documents in
place rather than adding new ones), delete `chroma_db/` or call
`rag.vector_store.rebuild_vector_store()`.

---

## 3. How documents are indexed

- Drop `.txt` or `.pdf` files into `docs/`. `.txt` files are loaded as one
  Document each; `.pdf` files are loaded one Document per page (via
  `PyPDFLoader`).
- If `docs/` is completely empty on first run, `rag/loader.py`
  automatically creates three sample scheme documents (PM-KISAN, Ayushman
  Bharat, PM Awas Yojana) so the demo works out of the box.
- Documents are chunked with `RecursiveCharacterTextSplitter`
  (`chunk_size=800`, `chunk_overlap=120`) — small enough for precise
  retrieval, large enough to keep a full paragraph or two of context.
- Each chunk retains `metadata["source"]` (the originating filename), which
  is what powers the "Document name" column in the Streamlit **Retrieved
  Context** panel.

## 4. How to add a new government scheme

1. Add a new `.txt` or `.pdf` file to `docs/`, ideally structured with the
   same section headers as the existing samples (`OVERVIEW`, `ELIGIBILITY`,
   `BENEFITS`, `REQUIRED DOCUMENTS`, `APPLICATION PROCESS`, `IMPORTANT
   NOTES`) — this isn't required, but keeps chunking and retrieval quality
   consistent.
2. Delete the `chroma_db/` folder (or call
   `rag.vector_store.rebuild_vector_store()`) so the new document gets
   indexed. The app auto-detects and reuses an existing store, so it will
   **not** pick up new files without a rebuild.
3. Restart the app. `search_government_documents` will now be able to
   retrieve from the new scheme's content immediately.
4. (Optional) If you also want the mock **application workflow**
   (eligibility rules, document checklist, application form) to recognize
   the new scheme by name, add a short entry to the small `_SCHEME_INFO`
   registry in `tools/government_tools.py`. This registry is intentionally
   separate from and much smaller than the RAG knowledge base — it only
   resolves a canonical scheme name and document checklist for the
   application-simulation tools, not informational content.

## 5. How retrieval integrates with the agent

`search_government_documents` is a normal LangChain tool (via `@tool`),
bound to the LLM alongside the application tools in exactly the same way —
there is no special-casing in the agent loop. The **system prompt** is what
teaches the model to route correctly:

- Informational questions → call `search_government_documents(query)` →
  synthesize the final answer strictly from the JSON `results` it returns
  (each with `source`, `score`, `content`).
- Action requests (apply, check eligibility, track status) → use the
  application tools, unchanged from Milestone 1.
- Mixed requests (e.g. "I want to apply, what documents do I need again?")
  → the agent can call both: retrieval for the informational part, then
  the application tools for the action part.

The agent also exposes `self.last_retrieved_context` after each turn (the
raw retrieved chunks), which the Streamlit UI reads to populate the
**Retrieved Context** panel — showing document name, similarity score, and
retrieved text for demonstration purposes.

---

## 6. Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 2. Install dependencies (includes the RAG stack: chromadb, langchain-community,
#    langchain-text-splitters, langchain-chroma, pypdf, and HuggingFace fallback
#    embeddings)
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# then edit .env and set OPENAI_API_KEY (and optionally OPENAI_BASE_URL,
# MODEL_NAME, MODEL_TEMPERATURE, EMBEDDING_MODEL_NAME, HF_EMBEDDING_MODEL_NAME)
```

**Note:** if `OPENAI_API_KEY` is left unset, the first run will download a
local HuggingFace sentence-transformers model the first time embeddings are
needed — this requires internet access to huggingface.co and may take a
minute, but needs no API key.

---

## 7. Running

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

On first launch, the app will build the vector store from `docs/` (a few
seconds to a couple of minutes depending on the embedding backend). On
subsequent launches, the persisted `chroma_db/` collection is reused
instantly.

---

## 8. Environment variables

| Variable                | Required | Description                                                                 |
|--------------------------|----------|-------------------------------------------------------------------------------|
| `OPENAI_API_KEY`          | No*      | API key for OpenAI. If set, used for both chat and embeddings.               |
| `OPENAI_BASE_URL`         | No       | Base URL for an OpenAI-compatible chat endpoint. Leave unset for OpenAI's default. |
| `MODEL_NAME`              | No       | Chat model name/id. Defaults to `gpt-4o-mini`.                                |
| `MODEL_TEMPERATURE`       | No       | Sampling temperature (0.0–1.0). Defaults to `0.2`.                            |
| `EMBEDDING_MODEL_NAME`    | No       | OpenAI embedding model, only used if `OPENAI_API_KEY` is set. Defaults to `text-embedding-3-small`. |
| `HF_EMBEDDING_MODEL_NAME` | No       | HuggingFace embedding model, only used if `OPENAI_API_KEY` is NOT set. Defaults to `sentence-transformers/all-MiniLM-L6-v2`. |

\* An LLM API key is required for the *chat* model regardless; without one
the agent itself cannot run. Embeddings specifically will fall back to the
free local HuggingFace model if `OPENAI_API_KEY` is absent.

---

## 9. Example conversations

**Informational question (RAG)**
> **User:** What is PM Awas Yojana?
> **Agent:** _calls `search_government_documents`_ → retrieves relevant
> chunks from `pm_awas.txt` → summarizes the scheme's purpose and housing
> categories, grounded in the retrieved text.

**Eligibility question (RAG)**
> **User:** Who is eligible for Ayushman Bharat?
> **Agent:** _calls `search_government_documents`_ → retrieves the
> eligibility section from `ayushman_bharat.txt` → explains the SECC-based
> criteria.

**Checking a specific individual's eligibility (application tool, unchanged)**
> **User:** Am I eligible for PM Kisan? My land size is 3 acres.
> **Agent:** _calls `check_eligibility`_ → returns a mock eligibility
> verdict with reasoning.

**Applying for a scheme (multi-step, unchanged)**
> **User:** I want to apply for PM Kisan.
> **Agent:**
> 1. _calls `search_government_documents`_ (confirm requirements, if needed)
> 2. _calls `check_eligibility`_
> 3. Asks the user for any missing details (e.g. full name)
> 4. _calls `fill_application`_
> 5. _calls `submit_application`_
> 6. Returns the Application ID, status, and submission time

**Tracking an application (unchanged)**
> **User:** Track my application APP-12345678.
> **Agent:** _calls `track_application`_ → returns the current status and
> last-updated timestamp.

---

## 10. Notes

- Application-workflow tool outputs (`check_eligibility`, `fill_application`,
  `submit_application`, `track_application`) remain **mock/dummy data**
  generated at call time — no database is involved.
- Informational answers are grounded in real retrieval over `docs/`, not a
  hardcoded dictionary — the Streamlit **Retrieved Context** panel makes
  this visible (document name, similarity score, retrieved text) for
  demonstration purposes.
- The **Agent Actions** panel shows the agent's step-by-step reasoning
  live (e.g. `🔍 Searching government documents for "..."`, `✓ Relevant
  passages found`), making it clear this is an agent taking actions, not
  just a chatbot.
- As of Milestone 3, the user's **profile, applications, tasks, and
  notifications persist** in a local SQLite database (`rural_assistant.db`)
  across app restarts - only the in-chat conversation transcript itself
  resets when you click "Reset conversation" or reload the page. Use the
  sidebar's "Erase ALL local data" (with confirmation) to wipe the
  database entirely, e.g. to demo onboarding again from scratch.

## 11. Milestone 3: persistent state and proactive behavior

### Database

A local SQLite database (`rural_assistant.db`, created automatically via
SQLAlchemy) backs four tables (see `database/models.py`):

| Table           | Purpose                                                        |
|-----------------|-----------------------------------------------------------------|
| `users`          | The single local citizen profile (name, phone, village, district, Aadhaar last 4 digits). |
| `applications`   | Submitted applications and their lifecycle status.              |
| `tasks`          | Auto-generated follow-up action items (e.g. "Upload Aadhaar").  |
| `notifications`  | A persistent activity/notification feed.                        |

`database/crud.py` is the only module that issues queries; everything
else (tools, state managers, the UI) goes through it. `database/db.py`
exposes `init_db()` (called automatically by `GovernmentAgent.__init__`)
and a `get_session()` context manager.

### Application lifecycle

Applications move between these statuses (see `database/models.py`):

```
Draft → Submitted → Verification Pending → Approved
                  ↘ Additional Documents Required ↗
                                              ↘ Rejected
```

`submit_application` compares the documents the user says they have
against the scheme's checklist; if anything's missing, the application is
created as **"Additional Documents Required"** and a task is generated for
each missing document. Completing every task tied to that application (via
`complete_task`) automatically advances it to **"Verification Pending"**.

### Agent State Manager & proactive greeting

`state/agent_state.py`'s `AgentStateManager` is what turns this into an
agentic rather than reactive system. On every `GovernmentAgent`
construction (i.e. on every new chat session), it:

1. Loads the user profile (or detects none exists).
2. Loads active applications, pending tasks, and unread notifications.
3. Builds `agent.opening_message` - a ready-to-display greeting the UI
   shows immediately, before the user types anything:
   - No profile yet → asks for name, village, district, phone.
   - Profile, no pending work → a simple "Welcome back, {name}!".
   - Profile with pending work → proactively summarizes the most urgent
     blocked application and outstanding tasks, e.g. *"Welcome back, Ravi.
     Your PM-Kisan application is on hold because you haven't uploaded:
     Land ownership records. You have 2 pending tasks... Would you like to
     continue?"*

The same snapshot is also injected as a system message into the LLM's own
context, so the model itself knows not to re-ask for profile details it
already has, and can proactively reference pending work mid-conversation.

### Task generation & notifications

`state/task_manager.py` turns "an application is missing a document" into
a persisted task (`generate_tasks_for_missing_documents`), with priority
escalated to "High" for especially critical documents (Aadhaar, income
certificate). `state/notification_manager.py` composes consistent
notification text for submissions, status changes, missing-document
reminders, and task completions - all persisted via `database/crud.py`.

### Dashboard

The Streamlit home page now shows a live 4-panel dashboard above the chat:
**👤 User Profile**, **📄 Active Applications**, **📌 Pending Tasks**, and
**🔔 Notifications** - queried fresh from the database on every rerun, so
it reflects the latest state immediately after any tool call changes it
(e.g. right after `submit_application` or `complete_task`).

### Visual application form & status tracker

Applying is no longer just a text confirmation ("your application is
filled" / "here's your tracking ID"). When `fill_application`,
`submit_application`, `track_application`, or `complete_task` run, the
agent captures their structured result in `agent.last_form_events`, and
the chat UI renders it as an actual (read-only, mock) widget right under
that turn's message:

- **📝 Application Form (Draft)** - the applicant's name, Aadhaar number,
  land size, and notes, shown as real form fields, right after
  `fill_application` runs.
- **✅ Application Submitted** - the same form marked submitted, with the
  Application ID and status, plus a warning listing any missing documents.
- **🧾 Application Tracker** - a 3-stage stepper (Submitted → Verification
  Pending → Approved, or → Rejected) with ✅/⚠️/⚪/❌ markers per stage,
  shown after `track_application` or whenever `complete_task` advances an
  application's status - so you can watch it move from "on hold" to
  "Verification Pending" as documents get resolved.

These render both live (as the current turn streams in) and when
replaying past turns, since they're persisted per-turn in
`st.session_state.turn_form_events` alongside the action log and
retrieved context.
