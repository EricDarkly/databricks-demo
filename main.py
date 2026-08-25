import asyncio
import inspect
import json
import os
import random
from typing import Any

from openai import AsyncOpenAI
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from launchdarkly_ai_server import (
    config,
    create_handler,
    get_client,
    parse_template,
    set_ld_span_attributes,
    set_openllmetry_completion,
    set_openllmetry_prompt,
    shutdown,
    to_ld_context,
)

DATABRICKS_TOKEN = os.environ["DATABRICKS_TOKEN"]
DATABRICKS_HOST = os.environ["DATABRICKS_HOST"].rstrip("/")
DATABRICKS_ACCOUNT_ID = os.environ["DATABRICKS_ACCOUNT_ID"]

# The AI SDK initializes itself lazily from LD_SDK_KEY -- read it here only to
# fail fast on a missing key. Staging overrides now come from the environment
# (LD_BASE_URI / LD_STREAM_URI / LD_EVENTS_URI) or from an explicit
# init_client({"baseUri": ..., "streamUri": ..., "eventsUri": ...}) call.
LD_SDK_KEY = os.environ["LD_SDK_KEY"]
LD_AGENT_CONFIG_KEY = os.environ["LD_AGENT_CONFIG_KEY"]

MAX_TOOL_STEPS = 10

# Custom metric key -- must match the metric created in LaunchDarkly.
ESCALATION_METRIC_KEY = "escalation"

# Tracer name shows up as the instrumentation scope on every emitted span.
TRACER_NAME = "databricks-serving-endpoints"

databricks = AsyncOpenAI(
    api_key=DATABRICKS_TOKEN,
    base_url=f"{DATABRICKS_HOST}/serving-endpoints",
)


# --------------------------------------------------------------------------
# Provider handler.
#
# The shipped `launchdarkly-ai-openai-messages` handler talks to the OpenAI
# Responses API with a client built from OPENAI_* env vars. Databricks only
# passes /responses through for OpenAI-hosted models, so this demo registers
# its own chat-completions handler against /serving-endpoints instead. See
# models.txt for the endpoint names that path accepts.
# `create_handler` is the supported extension point; the "*" provider wildcard
# means it serves whatever provider name the AI Config declares.
# --------------------------------------------------------------------------
def build_messages(
    ai_config: dict[str, Any],
    user_input: str,
    variables: dict[str, Any],
    history: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    messages = [
        {"role": m["role"], "content": parse_template(m["content"], variables)}
        for m in (ai_config.get("messages") or [])
    ]
    if not messages and ai_config.get("instructions"):
        instructions = parse_template(ai_config["instructions"], variables)
        messages = [{"role": "system", "content": instructions}]

    for turn in history or []:
        if turn.get("role") in ("user", "assistant"):
            messages.append({"role": turn["role"], "content": turn.get("content", "")})

    # The prompt may already end with the templated user turn -- don't duplicate it.
    if user_input and (not messages or messages[-1]["role"] != "user"):
        messages.append({"role": "user", "content": user_input})
    return messages


def build_tools(ai_config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {}),
            },
        }
        for name, tool in (ai_config.get("tools") or {}).items()
    ]


def build_params(ai_config: dict[str, Any]) -> dict[str, Any]:
    # Model parameters are runtime-changeable alongside the model itself.
    params = dict(ai_config.get("model", {}).get("parameters") or {})
    return {**params}


async def call_databricks(
    ai_config: dict[str, Any],
    user_input: str | None = None,
    tool_handlers: dict[str, Any] | None = None,
    variables: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    messages = build_messages(ai_config, user_input or "", variables or {}, history)
    tools = build_tools(ai_config)
    kwargs = build_params(ai_config)
    if tools:
        kwargs["tools"] = tools

    # model name is runtime-changeable -> reroute w/o deploy
    model = ai_config["model"]["name"]

    # The LLM span. `invoke()` emits the $ld:ai:* metrics on its own, but traces
    # only exist if the handler creates them -- that is the shipped handlers'
    # job, so a custom handler has to do it too or the AI Config's Traces tab
    # stays empty. `set_ld_span_attributes` reads the track payload the SDK put
    # in variables["__ld"] and stamps the config/variation/run identifiers plus
    # the `feature_flag` event that correlates the span to the AI Config.
    span = trace.get_tracer(TRACER_NAME).start_span("databricks.chat")
    span.set_attribute("gen_ai.operation.name", "chat")
    span.set_attribute("gen_ai.system", "databricks")
    span.set_attribute("gen_ai.request.model", model)
    set_ld_span_attributes(span, variables)
    span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": json.dumps(messages)})
    set_openllmetry_prompt(
        span, [{"role": m["role"], "content": m["content"]} for m in messages]
    )

    input_tokens = 0
    output_tokens = 0

    try:
        for turn in range(MAX_TOOL_STEPS + 1):
            print(f"model: {model}")
            completion = await databricks.chat.completions.create(
                model=model,
                messages=messages,
                **kwargs,
            )
            if completion.usage:
                input_tokens += completion.usage.prompt_tokens or 0
                output_tokens += completion.usage.completion_tokens or 0

            message = completion.choices[0].message
            if not message.tool_calls:
                output = message.content or ""
                usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
                # Reasoning models return a list of parts rather than a string.
                text = output if isinstance(output, str) else json.dumps(output)

                span.set_attribute("gen_ai.response.model", model)
                span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
                span.set_attribute(
                    "gen_ai.usage.total_tokens", input_tokens + output_tokens
                )
                span.set_attribute("gen_ai.request.tool_call.turns", turn)
                span.add_event("gen_ai.content.completion", {"gen_ai.completion": text})
                set_openllmetry_completion(span, text, usage)
                span.set_status(StatusCode.OK)

                # The SDK reads `usage` back off this dict to emit token metrics.
                return {"output": output, "usage": usage}

            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                tool_fn = (tool_handlers or {}).get(call.function.name)
                if tool_fn is None:
                    raise ValueError(
                        f'No handler registered for tool "{call.function.name}"'
                    )
                span.add_event(
                    "gen_ai.tool.call",
                    {
                        "gen_ai.tool.name": call.function.name,
                        "gen_ai.tool.call_id": call.id,
                    },
                )
                result = tool_fn(json.loads(call.function.arguments))
                if inspect.isawaitable(result):
                    result = await result
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": str(result)}
                )

        raise RuntimeError(
            f"Tool loop exceeded the maximum number of steps ({MAX_TOOL_STEPS})"
        )

    except Exception as exc:
        # A failed generation should still show up as a trace, marked as an error.
        span.record_exception(exc)
        span.set_status(StatusCode.ERROR, str(exc))
        raise
    finally:
        span.end()


# Mode now comes from the variation, not the call site: one handler per mode so
# flipping the AI Config between completion and agent mode needs no code change.
# `call_databricks` already runs the tool loop that agent mode relies on.
databricks_handlers = [
    create_handler(("*", "messages"), call_databricks),
    create_handler(("*", "agent"), call_databricks),
]


def track_escalation(context: dict[str, Any], track_data: dict[str, Any] | None) -> int:
    """
    Emit a custom "escalation" metric for this request.

    The new SDK has no tracker object -- custom metrics go through the LD client
    directly. Passing `result.track_data` as the event payload is what ties the
    metric to the AI Config that served the request: it carries the config key,
    variation key, version, model name, and run ID, so escalation rate stays
    comparable per variation alongside the built-in $ld:ai:* metrics.
    """
    # Stand-in for a real signal (human handoff, "talk to a person" click, ...).
    escalated = random.randint(0, 1)
    client = get_client()
    client.track(
        ESCALATION_METRIC_KEY,
        to_ld_context(client, context),
        track_data,
        escalated,
    )
    return escalated


async def run_agent(user_msg: str) -> Any:
    # Per-tenant context drives targeting, progressive rollout, and kill switches.
    context = {"kind": "user", "key": "123"}

    # Resolve the AI Config, call Databricks through the handler, and emit
    # duration / success / error / token metrics -- all inside invoke().
    result = await config(
        key=LD_AGENT_CONFIG_KEY,
        handler=databricks_handlers,
    ).invoke(user_msg, context, {"user_input": user_msg})

    # Feed a quality signal back so a variation is judged on more than cost.
    escalated = track_escalation(context, result.track_data)
    variation = (result.track_data or {}).get("variationKey")
    print(f"{ESCALATION_METRIC_KEY}={escalated} variation={variation}")

    return result.response


async def main() -> None:
    try:
        print(await run_agent("How do I reset my password?"))
    finally:
        # Replaces the old ldclient flush -- drains LD events and OTel spans.
        await shutdown()


if __name__ == "__main__":
    asyncio.run(main())
