# Agent Orchestrator — Architecture

## 1. Overview

This system is a lightweight, framework-free multi-agent orchestration engine built in **Python 3.11**. It decomposes a user goal into a directed acyclic graph (DAG) of tasks, dispatches tasks to specialized worker agents equipped with tools, evaluates outputs with a critic agent, persists all state in **SQLite**, and exposes a **FastAPI** backend with a lightweight dashboard.

### Design Principles
- **No agent frameworks**: Pure Python 3.11 orchestration, explicit control flow, and direct HTTP/SDK LLM calls.
- **Typed end-to-end**: Strict type hints and Pydantic models for all schemas, messages, tool arguments, and API contracts.
- **Resumable & observable**: Every run, task, tool call, agent message, and critic verdict is persisted to SQLite.
- **Testable by design**: Every module under `src/orchestrator/` has a matching test suite under `tests/` using mocked LLM clients and in-memory SQLite databases.
- **Secrets safety**: Configuration loads from environment variables without reading or committing `.env` in tooling or version control.

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    User["User / Client"] --> API["FastAPI Server & Dashboard"]
    API --> Orch["Orchestrator Engine"]
    Orch --> Store[("SQLite State Store")]
    Orch --> Planner["Planner Agent"]
    Orch --> Workers["Worker Agents"]
    Orch --> Critic["Critic Agent"]
    Planner --> LLM["LLM Client"]
    Workers --> LLM
    Critic --> LLM
    Workers --> Registry["Tool Registry"]
    Registry --> Tools["Built-in Tools"]
```

---

## 3. Core Components

### 3.1 LLM Client (`src/orchestrator/llm/`)
- Defines a minimal `LLMClient` protocol supporting text generation, structured JSON output, and tool-calling responses.
- Tracks token usage, latency, and model name per request.
- Implements retries with exponential backoff and timeouts for transient failures.
- Includes a deterministic mock/fake client for unit and integration testing.

### 3.2 Tool Registry (`src/orchestrator/tools/`)
- Central registry mapping tool names to typed `Tool` definitions:
  - `name`: unique identifier
  - `description`: natural-language summary for LLM tool selection
  - `parameters_schema`: JSON Schema generated from Pydantic input models
  - `handler`: synchronous or async Python callable
- Validates arguments before execution, enforces per-tool timeouts, and captures structured results or errors without crashing the orchestrator loop.
- Initial planned tools: safe file read/write (scoped workspace), Python/calculator expression evaluator, HTTP fetch/web search wrapper, and structured note-taking.

### 3.3 Agents (`src/orchestrator/agents/`)
All agents inherit from a minimal `BaseAgent` abstraction (role, system prompt, LLM client, optional tool access, and step budget).

| Agent | Responsibility | Tool Access | Output |
| :--- | :--- | :--- | :--- |
| **Planner** | Breaks a goal into an ordered DAG of subtasks with dependencies, acceptance criteria, and assigned worker roles. Can replan on critic rejection. | None (or read-only inspection if needed) | Structured `ExecutionPlan` |
| **Worker** | Executes a single subtask using an iterative think -> tool call -> observe loop until done or step limit reached. | Registered tools (scoped per role) | `TaskResult` (output, artifacts, trace) |
| **Critic** | Evaluates a worker's output against the subtask's acceptance criteria and the overall goal. Approves, requests revision with feedback, or flags failure. | None | `CriticVerdict` (pass/revise/fail, score, feedback) |

### 3.4 Orchestrator (`src/orchestrator/core/`)
- Owns the execution state machine for a `Run`:
  1. **Initialize**: Create run record in SQLite with goal, config, and budget limits.
  2. **Plan**: Invoke Planner to produce a DAG of `Task` records.
  3. **Schedule**: Find all tasks whose dependencies are `completed` and dispatch ready tasks (sequentially initially, with optional `asyncio` concurrency limit).
  4. **Execute**: Run a Worker on each ready task, logging every LLM turn and tool invocation.
  5. **Critique**: Run the Critic on the task output.
     - `approve`: Mark task `completed`.
     - `revise`: If `attempt < max_retries`, feed critique back to the Worker and re-run.
     - `fail` (or retries exhausted): Mark task `failed` and optionally trigger bounded replanning.
  6. **Synthesize**: Once all tasks complete, assemble the final answer and mark the run `completed`.
- Enforces guardrails: max total steps, max retries per task, max wall-clock time, and token/cost budget.

### 3.5 SQLite State Store (`src/orchestrator/state/`)
Uses Python's `sqlite3` (or `aiosqlite`) in WAL mode for reliable concurrent reads from the FastAPI dashboard.

#### Core Tables
- **`runs`**: `id`, `goal`, `status` (`pending | planning | running | completed | failed | cancelled`), `final_output`, `config_json`, `total_tokens`, `created_at`, `updated_at`
- **`tasks`**: `id`, `run_id` (FK), `parent_task_id`, `title`, `description`, `role`, `acceptance_criteria`, `depends_on_json`, `status` (`pending | ready | running | critiquing | completed | failed`), `attempt`, `max_retries`, `output`, `error`, `created_at`, `updated_at`
- **`messages`**: `id`, `run_id` (FK), `task_id` (FK, nullable), `agent_role`, `direction` (`system | user | assistant | tool`), `content`, `tokens`, `created_at`
- **`tool_calls`**: `id`, `run_id` (FK), `task_id` (FK), `tool_name`, `args_json`, `result_json`, `status` (`ok | error | timeout`), `duration_ms`, `created_at`
- **`critiques`**: `id`, `run_id` (FK), `task_id` (FK), `attempt`, `verdict` (`approve | revise | fail`), `score`, `feedback`, `created_at`

### 3.6 FastAPI & Dashboard (`src/orchestrator/api/`)
Exposes REST endpoints (and optional Server-Sent Events for live updates):
- `GET /health` — Service health and DB status
- `POST /runs` — Create and start a new orchestration run
- `GET /runs` — List recent runs with status and summary stats
- `GET /runs/{run_id}` — Full run details including task DAG
- `GET /runs/{run_id}/events` — SSE stream of real-time state updates
- `GET /runs/{run_id}/tasks/{task_id}` — Task trace, messages, tool calls, and critiques
- `POST /runs/{run_id}/cancel` — Request graceful cancellation
- `GET /tools` — List registered tools and their schemas
- `GET /` — Serves the static web dashboard (`src/orchestrator/api/static/`)

---

## 4. Execution Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant O as Orchestrator
    participant DB as SQLite
    participant P as Planner
    participant W as Worker
    participant K as Critic

    C->>A: POST /runs {goal}
    A->>DB: Insert run (pending)
    A-->>C: 202 Accepted {run_id}
    A->>O: Start background run
    O->>P: Plan(goal)
    P-->>O: Task DAG
    O->>DB: Persist tasks
    loop Until all tasks done or budget hit
        O->>W: Execute(ready task, tools)
        W-->>O: TaskResult + trace
        O->>DB: Persist messages & tool_calls
        O->>K: Review(task, result)
        K-->>O: CriticVerdict
        O->>DB: Persist critique & update task status
    end
    O->>DB: Update run (completed, final_output)
```

---

## 5. Error Handling & Reliability
- **Malformed LLM output**: Validate with Pydantic; retry once with the validation error appended.
- **Tool failures**: Return structured error payload to the Worker so it can recover or choose an alternative tool.
- **Run cancellation**: Orchestrator checks run status before each planning, worker, or critic step.
- **Crash recovery**: Because task state is checkpointed in SQLite after every transition, interrupted runs can be inspected or resumed from the last completed task.
- **Observability**: Structured logging keyed by `run_id` and `task_id`.

---

## 6. Folder Structure

```text
agent-orchestrator/
├── AGENTS.md                   # Project rules and conventions
├── PROGRESS.md                 # Milestone checklist
├── ARCHITECTURE.md             # System design (this document)
├── src/
│   └── orchestrator/
│       ├── core/               # Config, shared models/schemas, orchestrator engine
│       ├── llm/                # LLM client protocol, provider adapters, fake client
│       ├── tools/              # Tool registry, schemas, built-in tools
│       ├── agents/             # BaseAgent, Planner, Worker, Critic
│       ├── state/              # SQLite connection, schema init, repository layer
│       └── api/                # FastAPI app, routes, SSE streamer
│           └── static/         # Lightweight HTML/CSS/JS dashboard
├── tests/
│   ├── core/                   # Tests for config, models, orchestrator
│   ├── llm/                    # Tests for LLM client and retries
│   ├── tools/                  # Tests for registry and built-in tools
│   ├── agents/                 # Tests for Planner, Worker, Critic
│   ├── state/                  # Tests for SQLite persistence
│   └── api/                    # Tests for FastAPI endpoints
├── data/                       # Local SQLite database directory (gitignored)
└── eval/                       # Evaluation scenarios and scoring scripts
```

---

## 7. Implementation Roadmap (Synced with `PROGRESS.md`)
1. Architecture (current milestone)
2. LLM client
3. Agent and tools
4. Orchestrator
5. Critic
6. API and dashboard
7. Extras (concurrency, replanning, SSE streaming, sandboxing)
8. README and evaluation
