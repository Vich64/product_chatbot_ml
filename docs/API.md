# CatalogSearch ML Backend API Contract

This repository runs as a standalone **FastAPI ML Backend** so your frontend can live in a separate repository (Next.js, React/Vite, Vue, etc.).

## Base URL & Interactive Docs

- Local dev server: `http://127.0.0.1:8000`
- Versioned API prefix: `http://127.0.0.1:8000/api/v1`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON (for automatic TypeScript client/type generation): `http://127.0.0.1:8000/openapi.json`

Configure allowed frontend origins in `.env`:

```env
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
```

---

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/auth/signup` | Register a new user account and receive `access_token` + `refresh_token` |
| `POST` | `/api/v1/auth/login` | Sign in with email + password and receive `access_token` + `refresh_token` |
| `POST` | `/api/v1/auth/refresh` | Rotate a refresh token for a fresh `access_token` + `refresh_token` |
| `POST` | `/api/v1/auth/logout` | Revoke the provided `refresh_token` (or all sessions with `all_sessions: true`) |
| `GET` | `/api/v1/auth/me` | Return the currently authenticated user profile *(Bearer JWT required)* |
| `GET` | `/api/v1/conversations` | List the authenticated user's chat assistant conversations *(newest first)* |
| `POST` | `/api/v1/conversations` | Start a new empty chat assistant conversation |
| `GET` | `/api/v1/conversations/{conversation_id}` | Load a saved conversation and its ordered message history |
| `PATCH` | `/api/v1/conversations/{conversation_id}` | Rename a saved conversation |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | Delete a saved conversation and its messages |
| `GET` | `/api/v1/history/searches` | List the authenticated user's previous searches *(newest first)* |
| `GET` | `/api/v1/history/searches/latest` | Fetch the user's **last previous search** for quick resume |
| `DELETE` | `/api/v1/history/searches/{search_id}` | Delete a single search history item |
| `DELETE` | `/api/v1/history/searches` | Clear all search history for the current user |
| `GET` | `/api/v1/health` | Service readiness, version, model status, catalog size |
| `POST` | `/api/v1/query` | **Primary endpoint**: classifies intent (`search` vs `info`) and routes to IR or RAG *(records search/chat history if authenticated)* |
| `POST` | `/api/v1/classify` | Standalone ML intent prediction (`label`, `confidence`, `low_confidence`) |
| `POST` | `/api/v1/search` | Direct product search (`tfidf` \| `bm25` \| `dense` \| `hybrid`) with optional `category` & `max_price` *(records search history if authenticated)* |
| `POST` | `/api/v1/chat` | Direct RAG chatbot endpoint with optional `history` & `conversation_id` |
| `POST` | `/api/v1/chat/stream` | SSE streaming RAG chatbot (`text/event-stream`) with optional `conversation_id` |
| `GET` | `/api/v1/products` | Paginated catalog browse (`category`, `brand`, `min_price`, `max_price`, `sort`, `page`, `page_size`) |
| `GET` | `/api/v1/products/{product_id}` | Single product detail (supports colons in IDs, e.g. `angkor_meas:15619`) |
| `GET` | `/api/v1/categories` | Category list with counts and min/max prices for sidebar filters |
| `GET` | `/api/v1/model/info` | Active versioned classifier artifact metadata and search index stats |
| `GET` | `/api/v1/analytics` | Query log metrics, drift status, and low-confidence queries *(admin JWT or `X-API-Key`)* |
| `POST` | `/api/v1/feedback` | Persist a verified `(query, label)` correction to Postgres `feedback_labels` or local CSV *(admin JWT or `X-API-Key`)* |

*(Root aliases `/health`, `/query`, `/search`, `/chat`, `/chat/stream`, `/analytics` also remain active for backwards compatibility.)*

---

## TypeScript Types (copy into your frontend repo)

```ts
export type IntentLabel = "search" | "info";
export type RetrievalMethod = "tfidf" | "bm25" | "dense" | "hybrid";

export interface ProductItem {
  product_id: string;
  title: string;
  brand: string;
  category: string;
  price: number | null;
  rating: number | null;
  source: string;
  description: string;
  specs: Record<string, string>;
  image_url: string;
  source_url: string;
  score?: number | null;
  retrieval_method?: RetrievalMethod | null;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatResult {
  answer: string;
  retrieved_products: ProductItem[];
  grounded: boolean;
  conversation_id?: string | null;
}

export interface QueryResponse {
  intent: IntentLabel;
  confidence: number;
  low_confidence: boolean;
  route: "retrieval" | "rag";
  latency_ms: number;
  result: ProductItem[] | ChatResult;
  conversation_id?: string | null;
}

export interface UserPublic {
  id: string;
  email: string;
  display_name: string;
  role: "user" | "admin";
  created_at: string;
}

export interface AuthResponse {
  user: UserPublic;
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  expires_in: number;
}

export interface ConversationSummary {
  id: string;
  title: string;
  message_count: number;
  last_message_preview: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageItem {
  id: number;
  role: "user" | "assistant";
  content: string;
  retrieved_products: ProductItem[];
  grounded: boolean | null;
  created_at: string;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessageItem[];
}

export interface SearchHistoryItem {
  id: number;
  query: string;
  intent: string | null;
  route: string | null;
  method: RetrievalMethod | null;
  category: string | null;
  max_price: number | null;
  result_count: number;
  conversation_id: string | null;
  created_at: string;
}
```

---

## Frontend `fetch` Example

```ts
const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000/api/v1";

export async function sendQuery(
  query: string,
  options?: {
    sessionId?: string;
    method?: RetrievalMethod;
    topK?: number;
    category?: string;
    maxPrice?: number;
    history?: ChatTurn[];
  }
): Promise<QueryResponse> {
  const res = await fetch(`${API_BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      session_id: options?.sessionId ?? "web-client",
      method: options?.method ?? "hybrid",
      top_k: options?.topK ?? 10,
      category: options?.category,
      max_price: options?.maxPrice,
      history: options?.history,
    }),
  });
  if (!res.ok) throw new Error(`API error ${res.status}: ${await res.text()}`);
  return res.json();
}
```

Check `response.route === "retrieval"` to render the product grid (`response.result as ProductItem[]`), or `response.route === "rag"` to render the conversational answer card with cited products (`response.result as ChatResult`).

You can also auto-generate all frontend types directly from the live OpenAPI spec:

```bash
npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/types/catalogsearch-api.ts
```
