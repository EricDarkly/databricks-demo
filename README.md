# Custom provider handler for the LaunchDarkly AI SDK

How to write your own provider handler for `launchdarkly-ai-server` when no
shipped handler fits. The demo routes a support agent through Databricks model
serving, with the model and prompt controlled at runtime by an AI Config.

## Why not a shipped handler

Try `launchdarkly-ai-openai-messages` first. It doesn't fit here because it calls
the Responses API (Databricks only passes that through for OpenAI-hosted models)
and builds its own `AsyncOpenAI()` from `OPENAI_*` env vars, with no way to point
it at `$DATABRICKS_HOST/serving-endpoints`. Both problems generalize to any
gateway or self-hosted provider.

## Writing the handler

**1. Match the signature.** `call_databricks` in [`main.py`](main.py) receives
everything the SDK already resolved:

```python
async def call_databricks(ai_config, user_input=None, tool_handlers=None,
                          variables=None, history=None) -> dict[str, Any]:
    return {"output": output, "usage": {"input_tokens": n, "output_tokens": m}}
```

The return shape is the contract — `execute_and_track` reads `usage` off it to
emit token metrics.

**2. Render the prompt.** The variation's messages arrive with `{{mustache}}`
placeholders intact. Use the SDK's `parse_template` so behavior matches the
shipped handlers.

**3. Register with `create_handler`.**

```python
databricks_handlers = [
    create_handler(("*", "messages"), call_databricks),
    create_handler(("*", "agent"), call_databricks),
]
```

The `"*"` provider wildcard matters: `select_handler` matches
`config["provider"]["name"]` exactly, and no built-in name matches `Databricks`.
Mode also comes from the variation now, so registering both modes means flipping
mode in the LaunchDarkly UI needs no code change.

**4. Emit spans.** Metrics and traces travel different paths — `$ld:ai:*` metrics
come from `execute_and_track` wrapping your handler, but **traces only exist if
the handler creates them.** Skip this and the AI Config's dashboards populate
while its Traces tab reports "No LLM traces detected."

```python
span = trace.get_tracer(TRACER_NAME).start_span("databricks.chat")
set_ld_span_attributes(span, variables)   # config/variation/run ids + feature_flag event
set_openllmetry_prompt(span, messages)    # gen_ai.prompt.N.* for the LLM Summary tab
```

`set_ld_span_attributes` reads the `__ld` payload the SDK injected into
`variables`, so you never touch `TrackData` directly.

## Custom metrics

No more `tracker` object. Pass `result.track_data` as the event payload to tie a
metric to the variation that served the request:

```python
client.track(ESCALATION_METRIC_KEY, to_ld_context(client, context), track_data, escalated)
```

## No safe default anymore

`config().invoke()` has no `default=` — it raises. `inspect_config()` never
raises and distinguishes the failure modes: `state["meta"] is None` means
LaunchDarkly is unreachable, `not state["enabled"]` means the kill switch is on.

## Running it

```bash
uv sync
uv run python main.py
```

Needs `.env` with `LD_SDK_KEY`, `LD_AGENT_CONFIG_KEY`, `DATABRICKS_HOST`,
`DATABRICKS_TOKEN`, `DATABRICKS_ACCOUNT_ID`.

Two Databricks paths, incompatible naming — this demo uses the first:

| base_url | expects | example |
|---|---|---|
| `/serving-endpoints` | serving endpoint name | `databricks-gemma-3-12b` |
| `/ai-gateway/mlflow/v1` | Unity Catalog model name | `system.ai.gemma-3-12b-it` |

[`models.txt`](models.txt) lists the endpoints verified live in this workspace,
split into chat / reasoning / embeddings. Your AI Config needs a chat name.

## Known gaps

- `LD_ENVIRONMENT_ID` unset, so spans omit `feature_flag.set.id`, which the
  Traces tab uses to correlate spans to the AI Config.
- `build_params` passes parameters through unmapped — a camelCase `maxTokens`
  from the LaunchDarkly UI raises `TypeError`.
- Reasoning models return `message.content` as a list of parts; the handler
  passes that through unflattened.
