# Custom provider handler for the LaunchDarkly AI SDK

A worked example of the thing the docs don't spell out: **how to write your own
provider handler** for the LaunchDarkly AI SDK (`launchdarkly-ai-server`) when no
shipped handler fits your provider.

The demo routes a support agent through Databricks model serving, with the model,
prompt, and parameters controlled at runtime by a LaunchDarkly AI Config.

## Why a custom handler at all

The SDK ships handlers for common providers — `launchdarkly-ai-openai-messages`,
`launchdarkly-ai-claude-messages`, and friends. Reach for one of those first.

They don't fit here for two reasons, and both are worth recognizing because they
generalize to any gateway or self-hosted provider:

1. **Wrong API surface.** The shipped OpenAI handler calls
   `client.responses.create` (the Responses API). Databricks only passes
   `/responses` through for OpenAI-hosted models; the Llama/Gemma/Qwen endpoints
   in this workspace speak Chat Completions.
2. **No client injection.** That handler builds its own `AsyncOpenAI()` from
   `OPENAI_*` environment variables. There is no hook to hand it a client
   pointed at `$DATABRICKS_HOST/serving-endpoints` with a Databricks token.

So we keep the SDK's config resolution, targeting, metrics, and telemetry, and
supply our own provider call. That is what `create_handler` exists for.

## The four pieces of a handler

### 1. A function with the handler signature

`call_databricks` in [`main.py`](main.py) — the SDK calls it with everything it
already resolved for you:

```python
async def call_databricks(
    ai_config: dict[str, Any],           # resolved variation: model, messages, tools
    user_input: str | None = None,
    tool_handlers: dict[str, Any] | None = None,
    variables: dict[str, Any] | None = None,   # your template vars + SDK's "__ld" payload
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ...
    return {"output": output, "usage": {"input_tokens": n, "output_tokens": m}}
```

The return shape is the contract. `execute_and_track` reads `usage` off that dict
to emit token metrics, so the key names matter — it accepts
`input_tokens`/`output_tokens`, `inputTokens`/`outputTokens`, or `input`/`output`,
and always recomputes `total` itself.

### 2. Render the prompt yourself

The SDK hands you the variation's `messages` (or `instructions`) with
`{{mustache}}` placeholders still in them. Interpolation is the handler's job —
use the SDK's own `parse_template` so behavior matches the shipped handlers:

```python
{"role": m["role"], "content": parse_template(m["content"], variables)}
```

`build_messages` also folds in `history` and appends `user_input` only when the
rendered prompt doesn't already end with a user turn, so a variation that
templates `{{user_input}}` into its own prompt doesn't get it twice.

### 3. Register it with `create_handler`

```python
databricks_handlers = [
    create_handler(("*", "messages"), call_databricks),
    create_handler(("*", "agent"), call_databricks),
]
```

Two details that will bite you:

- **The provider wildcard.** `select_handler` matches
  `config["provider"]["name"]` against the handler's `provides_for[0]` exactly,
  or accepts `"*"`. This AI Config declares provider `Databricks`, which no
  built-in name matches — so `"*"` is what makes it resolve.
- **Mode comes from the variation, not the call site.** There is no more
  `completion_config()` vs `agent_config()`. A variation in agent mode with only
  a `("*", "messages")` handler registered raises
  `Handler for provider X with mode agent not found`. Registering both modes
  against one function means flipping the mode in the LaunchDarkly UI needs no
  code change — the tool loop agent mode relies on is already in the handler.

### 4. Emit spans — metrics come free, traces do not

This is the easiest thing to miss. Metrics and traces travel different paths:

|                    | Who emits it                             | Works with a custom handler? |
| ------------------ | ---------------------------------------- | ---------------------------- |
| `$ld:ai:*` metrics | `execute_and_track`, around your handler | Yes, automatically           |
| LLM traces         | **the handler itself**                   | Only if you write them       |

If your handler creates no spans, the AI Config's dashboards populate but its
Traces tab reports _"No LLM traces detected"_ — a confusing signal, because
everything looks half-wired. The shipped handlers do this work internally; a
custom one has to do it explicitly. The SDK exports the helpers for it:

```python
span = trace.get_tracer(TRACER_NAME).start_span("databricks.chat")
span.set_attribute("gen_ai.request.model", model)
set_ld_span_attributes(span, variables)   # config/variation/run ids + feature_flag event
set_openllmetry_prompt(span, messages)    # gen_ai.prompt.N.* for the LLM Summary tab
...
set_openllmetry_completion(span, text, usage)
span.set_status(StatusCode.OK)
```

`set_ld_span_attributes` is the important one — it reads the `__ld` payload the
SDK injected into `variables` and stamps `launchdarkly.config.key`,
`launchdarkly.variation.key`, `launchdarkly.run.id`, and the `feature_flag` span
event. You never touch `TrackData` directly.

Note the `finally: span.end()` and the `except` that records the exception and
sets `StatusCode.ERROR`: a failed generation should still produce a trace.

## Custom metrics

There is no `tracker` object anymore. `create_tracker()` and
`tracker.track_success()` are gone; the built-in metrics are automatic. Custom
metrics go through the LD client, and the way you tie one to the AI Config that
served the request is to pass `result.track_data` as the event payload:

```python
client.track(ESCALATION_METRIC_KEY, to_ld_context(client, context), track_data, escalated)
```

That payload carries `configKey`, `variationKey`, `version`, `modelName`,
`providerName`, and a per-request `runId` — the same attribution the built-in
`$ld:ai:*` events use, so your metric stays comparable per variation.

`track_escalation` in `main.py` is a stand-in that rolls a random 0/1 in place of
a real human-handoff signal.

## No safe default anymore

The legacy SDK took a `default=` config so the agent still ran when LaunchDarkly
was unreachable. `config().invoke()` has no equivalent — it raises. If you need
a fallback, own it in your app. `inspect_config()` never raises and is the clean
way to tell the two failure modes apart:

```python
state = await inspect_config(KEY, context)
state["meta"] is None      # LaunchDarkly unreachable -> fall back locally
not state["enabled"]       # kill switch flipped -> return a disabled message
```

## Running it

```bash
uv sync
uv run python main.py
```

Requires a `.env` with `LD_SDK_KEY`, `LD_AGENT_CONFIG_KEY`, `DATABRICKS_HOST`,
`DATABRICKS_TOKEN`, and `DATABRICKS_ACCOUNT_ID`.

### Databricks endpoint gotcha

Two paths, two incompatible naming schemes:

| base_url                | expects                  | example                    |
| ----------------------- | ------------------------ | -------------------------- |
| `/serving-endpoints`    | serving endpoint name    | `databricks-gemma-3-12b`   |
| `/ai-gateway/mlflow/v1` | Unity Catalog model name | `system.ai.gemma-3-12b-it` |

This demo uses `/serving-endpoints`. The AI Gateway path needs _model provider
services_ provisioned, and rejects serving-endpoint names with
`501 NOT_IMPLEMENTED` pointing you at Unity Catalog names that then `404` on the
other path. [`models.txt`](models.txt) lists the endpoints verified live in this
workspace, split into chat / reasoning / embeddings — the model in your AI Config
has to be one of the chat names.
