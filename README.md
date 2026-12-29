# AI Chat Service

An async FastAPI microservice scaffold intended to sit alongside an existing
React/Node.js/PostgreSQL application. It validates the Node backend's JWTs and
owns only its tables in the PostgreSQL `ai_chat` schema. Chat responses and
streamed tokens use the configured LLM provider, and chat history is persisted.

## Architecture

```text
React frontend ───────┐
                      ├──> /api/v1 (FastAPI routes)
Existing Node API ────┘             │
        issues JWTs                 ├── Depends: JWT validation
                                    v
                               Chat service ───> LLMProvider (stub)
                                    │
                                    v
                         Repositories (async SQLAlchemy)
                                    │
                                    v
                         PostgreSQL schema: ai_chat
```

Routes do not access the database. Services contain the use-case boundary,
repositories own database access, and the `LLMProvider` abstraction isolates
provider integrations from chat behavior.

## Local setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and PostgreSQL (or
Docker Compose).

```sh
cp .env.example .env
uv sync --group dev
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

The local database URL in `.env.example` targets PostgreSQL on `localhost`.
Alternatively, run the full local stack with Docker Compose as described below.
The development JWT secret is a placeholder; replace it with a secret/key that
matches the existing Node issuer before testing authenticated routes.

## Run with Docker Compose

```sh
docker compose up --build
```

Compose starts PostgreSQL, waits for its health check, applies this service's
migrations, and starts the API. The liveness endpoint is
<http://localhost:8000/api/v1/health>. Set `POSTGRES_PASSWORD` and `JWT_SECRET`
in a local `.env` file to override the local-only defaults. This compose file is
for development only; production deployments should provide secrets via their
secret manager and run the image with an appropriately restricted database role.

The production image uses Gunicorn with Uvicorn workers. The compose service
overrides that command with Uvicorn reload for local development.

## Migrations

```sh
uv run alembic upgrade head
uv run alembic revision --autogenerate -m "describe change"
```

Alembic creates and manages only the configured `DB_SCHEMA` (default `ai_chat`).
`STORAGE_BASE_URL` is the trusted origin used to resolve relative policy document paths from the
management database.
The application builds its SQLAlchemy connection from `DB_HOST`, `DB_PORT`, `DB_NAME`,
`DB_USERNAME`, and `DB_PASSWORD`; `DATABASE_URL` and `PUBLIC_DATABASE_URL` are not used. The
public-schema session uses those same connection settings and runs read-only transactions, so the
configured database role should have only the permissions it needs, including `SELECT` access to
`public.users`, `public.policies`, `public.policy_revisions`, `public.policy_documents`,
`public.agency_staffs`, `public.agency_policyholders`, `public.policy_types`,
`public.policy_type_ratings`, `public.policy_type_optionals`, `public.policy_type_questions`,
`public.policy_type_agencies`, `public.agencies`, `public.quotes`, `public.quote_properties`,
`public.quote_properties_ratings`, `public.quote_properties_optionals`, `public.quote_policy_wides`,
`public.claims`, `public.quotes_additional_insured`, `public.policy_type_forms`,
`public.policy_type_optional_cl_forms`, `public.policy_type_rating_forms`, `public.policy_forms`,
`public.policy_forms_versions`, `public.policy_templates`, and
`public.policy_template_question_answers`.
Policy retrieval uses the configured chat and embedding models, with the same retrieval flow as
manual documents. Access is enforced by role-scoped queries against the public management tables;
that connection uses a read-only database role and read-only transactions. User policy queries and
retrieved policy chunks are redacted for common direct identifiers before provider calls.
The assistant also reads the active product catalog and saved quotations from the INVX tables above.
Product and quote answers are role-scoped; quote premium estimates come from the saved quote, with
its persisted rating and optional components available for a read-only recalculation. A new quote
cannot be priced from product metadata alone, so the assistant asks the policy type's quote
questions instead of inventing inputs or creating a quote.
Policy questions can also resolve purchased types from the selected policy revision, list selected
optional coverages and liabilities, count visible policies and claims, and report the policy's
payment label and additional-insured count. Policy status filters use the policy status column
(separate from lifecycle labels), including active, expired, suspended, cancelled, archived, and
pending-payment records. Claim questions can count claims by status or list claim status and policy
code across an authorized policyholder's portfolio or selected policy. These facts are queried only
after policy authorization.
Product inquiries can return linked policy forms, structured quote/application questions, and
role-visible active templates. Template answers and form files are not returned by these lookups.

After configuring an active embedding row in `ai_chat.models`, provision its vector index with
`uv run python -m app.seeders.embedding_indexes` using a database role permitted to create indexes.
Dimensions through 2,000 use `vector` HNSW; dimensions 2,001–4,000 use `halfvec` HNSW; larger
dimensions remain supported with exact vector search. The PostgreSQL pgvector extension must be
version 0.7.0 or newer for `halfvec`; the app database search path includes both `DB_SCHEMA` and
`public` so extension types installed in `public` are visible.
PDF extraction uses sorted PyMuPDF text first and the local, open-source RapidOCR/ONNX Runtime CPU
engine for image-only or clearly damaged text layers. OCR failures fall back to any native PDF text.
Policy vector status includes the extraction pipeline version, so policy documents are re-extracted
and re-embedded on the next authorized query after an extractor upgrade. Re-upload a manual PDF to
refresh its saved chunks with a newer extraction pipeline.
`uv run python -m app.seeders.models` prompts for a Gemini API key and activates the configured
Gemini conversation model plus `gemini-embedding-2` at 3,072 dimensions. Gemini Embedding 2 queries
and document chunks use Google's recommended retrieval task prefixes. The Gemini Developer API
free tier may use submitted content to improve Google products; use synthetic data unless that
data-use policy is acceptable for your documents.

## RAG endpoints

`POST /api/v1/chat` and `/api/v1/chat/stream` classify each message as help, personal, both,
conversational, or other before retrieval. The request body does not accept caller-supplied `intent`
or `policy_id`; intent is derived from the message and recent user turns. Optional `revision_id` and
`revision_label` selectors remain available, and policy selectors can also be mentioned in the
message. Classification only routes retrieval; policy language and selectors always pass through
policy authorization. Mixed help and policy questions retrieve each source separately
and answer only the portions supported by that source. Policyholder access is limited to their own
policies; management and agency staff retain their assigned-policy scopes; super admins retain their
existing broader access. Policy lookup accepts policyholder names in possessive and `for <name>`
phrases, policy codes, year filters, active/current-state wording, and natural-language requests for
recent policy lists such as “last five purchased policies.” Recent list limits are honored up to 20
and records are ordered by creation time; the repository still applies the caller's role scope.
Polite wording, forceful wording, capitalization, punctuation, and minor `policy` spelling mistakes
do not change the retrieval route. When a name matches multiple
holders or policies, the assistant shows a short, role-authorized numbered list and carries the
original question forward when the user chooses an option. If a policy question does not identify a
specific record, the assistant searches the user's authorized scope and shows up to five recent
matching policies to choose from instead of asking for a policy ID first. It can then narrow visible quotation,
questionnaire, and declaration files and ask the user to choose when several files match. Numeric
revision requests match labels such as `Revision 1` or `R1`; short numbered replies resolve the
current clarification. Retrieval uses a more permissive relevance cutoff
(`RAG_MIN_SIMILARITY`, default `0.45`) plus full-text matches, then politely redirects when the
available documents do not support an answer. Greetings, brief social exchanges, and unrelated
questions receive a polite acknowledgment and redirect to supported help or policy topics.
Classifier usage is saved separately from answer/title usage and included in token analytics. The
selected policy and revision are stored in conversation context, and scoped prior turns let short
follow-ups reuse that selection without carrying policy answers into help responses.
Chat input is limited to `CHAT_MAX_INPUT_TOKENS` (default `12000`, including the assembled prompt),
and generated answers are limited to `CHAT_MAX_OUTPUT_TOKENS` (default `2048`). Oversized requests
receive a friendly prompt to try a shorter, more specific query; generation is capped and oversized
provider answers are replaced with a shorter message.

`GET /api/v1/chat/conversations` lists only the authenticated user's conversations. Each item has
`id`, `title`, `created_at`, and `last_conversed_at` (the newest message timestamp), ordered by
`last_conversed_at` descending. A title is generated from the first query only. For a new streamed
conversation, the first SSE data event contains `generated_title` and `conversation_id`, followed by
the assistant's streamed `token` events.

Manual ingestion is available at `POST /api/v1/manuals` (JSON) and `POST /api/v1/manuals/pdf`
(multipart form). Both routes require an active, unblocked super admin. PDF uploads are converted to
page text and optional image descriptions; the uploaded PDF is retained on its manual record so
authenticated chat citations can open the original at the cited page. The PDF route streams
Server-Sent Events (`text/event-stream`) for page and image progress, saved document state, chunk
counts, active embedding-model state, failures, and completion. Clients should use `fetch()` and
consume the response body stream because the upload is a multipart `POST`. Each embedding batch is
committed as it succeeds; re-uploading the same PDF resumes after committed chunks. If image analysis
is rate-limited, readable page text and successful image descriptions are still indexed and the final
status is `partial_images`. Extracted page text stays in `module_content` while indexing is incomplete
so a failed upload can resume. Once indexing is complete, the duplicate page text is removed from
`module_content`; `document_chunk` remains the searchable text source and can seed a rebuild for a new
embedding model. Normal chat retrieval selects only manual metadata and does not load large JSON
content. Each chunk still stores text and one vector per model, so a 1,000-page PDF uses storage
according to its chunk count and vector size. A background cleanup expires failed or interrupted
manual vectors after `MANUAL_PARTIAL_VECTOR_RETENTION_DAYS` (30 by default), while retaining extracted
text for `MANUAL_EXTRACTED_TEXT_RETENTION_DAYS` (90 by default) so a late retry can avoid vision calls.
Expired partial vectors are not automatically rebuilt during chat; re-upload the PDF to restart
indexing. After the extracted-text window expires, that re-upload must analyze the PDF again.
Once a document is ready with the active embedding model, rows for superseded manual embedding models
are removed; the active model's chunks remain as the source for a later rebuild. Cleanup runs every
`MANUAL_RETENTION_CLEANUP_INTERVAL_HOURS` (24 by default) and uses a database advisory lock to avoid
duplicate work across app instances.

Super admins can browse manuals with `GET /api/v1/manuals?page=1&page_size=20`. Optional `search`
matches flow key, product type, or title; `version` and `status` apply exact filters. Status is
reported for the active embedding model and is one of `not_indexed`, `processing`, `ready`, `failed`,
or `partial_images`. List items include the document ID, flow key, product type, title, version, token
count, status, and creation time. `GET /api/v1/manuals/{document_id}` returns the same metadata plus
chunk count, vectorized time, and last progress time for the active embedding model.
Policy RAG reads every non-deleted file attached to the selected revision from
`public.policy_documents` when it is visible to the policyholder. This includes declarations,
quotations, questionnaires, and other related policy files; document generation status is not
used as a filter. Retrieval remains scoped to the selected policy and revision.
The migration environment sets that schema for the metadata and Alembic version
table; it does not inspect or alter the Node application's tables. If this
service later needs read access to existing application tables, give it a
separate read-only PostgreSQL role and keep those tables out of its migrations.

Conversation ownership is stored as the canonical UUID string from
`public.users.id`. Chat requests decrypt the JWT subject, verify that UUID
against an active, unblocked public user, and use the verified UUID for new
conversations and history access. Migration `0009_stable_conversation_user_id`
converts existing encrypted JWT subjects to that stable owner ID and requires
the issuer's `AES_SECRET_KEY` during the online migration.

## Tests and quality checks

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The health and chat tests use FastAPI's test client. Chat tests inject a signed
test JWT; they do not require a live database or LLM.

## Calling from React or Node

Either call the service directly from React (configure `CORS_ORIGINS`) or have
the Node backend proxy requests. Forward the Node-issued JWT unchanged as a
Bearer token. Configure `JWT_SECRET` for a shared HMAC key, or `JWT_PUBLIC_KEY`
and `JWT_ALGORITHM` for public-key verification. The management backend encrypts
the UUID in the JWT `sub` claim with CryptoJS AES, so set `AES_SECRET_KEY` to the
same value used by that issuer for policy and super-admin authorization. The
chat endpoints resolve the decrypted UUID and verify the public user before
using it as the conversation owner. This service validates tokens only; it does
not issue them.

```http
POST /api/v1/chat
Authorization: Bearer <node-issued-jwt>
Content-Type: application/json

{"message":"Hello","conversation_id":null}
```

The response contains `conversation_id`, `message`, `content_format` (`markdown`),
and optional `intent` and `citations`. Source details stay in the `citations` array;
the `message` contains no inline citation markers or source footer. Assistant
messages use Markdown when it helps readability, including nested bullet points
and numbered steps. With an active embedding model, retrieval grounds the response
in the selected help or policy source. Streaming uses the same request shape at
`POST /api/v1/chat/stream` and returns `text/event-stream` SSE frames with a
`token` field, followed by `[DONE]`; the initial conversation metadata event
also includes `content_format: "markdown"`.

#### Frontend rendering

Render the assistant's `message` as Markdown rather than inserting it as plain
text. In React, `react-markdown` with `remark-gfm` supports common formatting,
including lists and tables:

```jsx
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

<ReactMarkdown remarkPlugins={[remarkGfm]}>{message}</ReactMarkdown>
```

For streamed responses, concatenate each SSE `token` value and render the
accumulated string as Markdown as it grows. The renderer should handle partial
Markdown while streaming. Keep user messages as plain text, and do not render
assistant content with `dangerouslySetInnerHTML`; if you enable raw HTML in a
Markdown renderer, sanitize it with a strict allowlist.

### Test conversations and generated titles

Start the API with the database migrated and a conversation model configured (for example,
`uv run python -m app.seeders.models` prompts for a Gemini key). Use a Node-issued JWT accepted by
this service's JWT configuration:

```sh
curl -sS http://localhost:8000/api/v1/chat \
  -H 'Authorization: Bearer <node-issued-jwt>' \
  -H 'Content-Type: application/json' \
  -d '{"message":"How do I update the mailing address on my account?"}'
```

Copy `conversation_id` from the response, then list the user's conversations:

```sh
curl -sS http://localhost:8000/api/v1/chat/conversations \
  -H 'Authorization: Bearer <node-issued-jwt>'
```

The new row should include a concise generated `title` and both timestamps. Send a follow-up using
the returned ID, call the list endpoint again, and confirm the conversation moves to the top and its
`last_conversed_at` advances:

```sh
curl -sS http://localhost:8000/api/v1/chat \
  -H 'Authorization: Bearer <node-issued-jwt>' \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id":"<conversation-id>","message":"Can you explain the next step?"}'
```

To test streaming, use `curl -N` so SSE events are displayed as they arrive:

```sh
curl -N http://localhost:8000/api/v1/chat/stream \
  -H 'Authorization: Bearer <node-issued-jwt>' \
  -H 'Content-Type: application/json' \
  -d '{"message":"What are the steps to file a claim?"}'
```

For a new conversation, the first JSON data event contains `generated_title`; subsequent events
contain response tokens, and the stream ends with `[DONE]`. A follow-up request with the returned
conversation ID should start with the conversation ID event and stream only response tokens.
To test ownership isolation, repeat the list request with another user's JWT; the first user's
conversations should not appear.

`GET /api/v1/health` is a liveness probe and does not contact PostgreSQL.
`GET /api/v1/ready` performs a database readiness check. Interactive docs are
available at `/docs` outside production and disabled when `APP_ENV=production`.

## Configuration

All runtime configuration is environment-based; see `.env.example` for the
complete variable list. `RATE_LIMIT_PER_MINUTE` is included as the future limit
configuration, but enforcement is intentionally a placeholder. Use a shared
Redis-backed limiter before scaling beyond one process.

Future work is marked in code with `TODO(phase-2)` (Redis rate limiting,
summarization, and usage/cost tracking). Intent routing currently uses a
policy-language heuristic; a model-based classifier remains future work.
