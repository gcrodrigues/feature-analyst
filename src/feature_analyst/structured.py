"""One question to a model that must be answered in a given format.

For the agents that do not investigate (router, planner, critic). They get a single
tool, whose arguments are the answer.
"""

from collections.abc import Callable, Sequence

from pydantic import BaseModel, ValidationError

from feature_analyst.agent import AgentError
from feature_analyst.agent_tools import format_validation_error
from feature_analyst.openrouter import ChatFn, Message, tool_result

MAX_ATTEMPTS = 3


class StructuredOutputError(AgentError):
    """The model did not answer in the expected format."""


def _no_problems(_: object) -> Sequence[str]:
    return ()


def structured_call[T: BaseModel](
    chat_fn: ChatFn,
    system: str,
    user: str,
    output: type[T],
    tool_name: str,
    check: Callable[[T], Sequence[str]] = _no_problems,
) -> T:
    """Ask until the reply fits `output` and `check` finds no problem in it.

    `check` is for rules a schema cannot express. The model sees each error and tries
    again, up to MAX_ATTEMPTS calls.
    """
    spec: Message = {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": "Submit your result. This is the only way to reply.",
            "parameters": output.model_json_schema(),
        },
    }
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    error = ""
    for _ in range(MAX_ATTEMPTS):
        reply = chat_fn(messages, [spec]).message
        messages.append(reply.to_message())
        calls = reply.tool_calls or []
        if not calls:
            error = f"reply by calling {tool_name}, not with text"
            messages.append({"role": "user", "content": f"Error: {error}."})
            continue
        try:
            if calls[0].function.name != tool_name:
                raise ValueError(f"unknown tool, call {tool_name}")
            value = output.model_validate_json(calls[0].function.arguments)
            if problems := check(value):
                raise ValueError("; ".join(problems))
        # ValidationError is a ValueError too, so it has to come first.
        except ValidationError as exc:
            error = format_validation_error(exc)
        except ValueError as exc:
            error = str(exc)
        else:
            return value
        # The API requires one result per call, even for calls that were ignored.
        text = f"Error: {error}. Fix it and call {tool_name} again."
        messages.extend(tool_result(call.id, text) for call in calls)
    raise StructuredOutputError(
        f"No valid {tool_name} after {MAX_ATTEMPTS} attempts. Last error: {error}"
    )
