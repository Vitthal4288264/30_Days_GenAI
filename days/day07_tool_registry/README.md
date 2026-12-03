# Day 7: Tool registry and dispatch loop

**Course link:** Week 2, Day 4 (how tool calling works).

## What I built

A new standard-library package, `src/genai30/tools`, on top of the Day 1 `ChatClient`. It is split into two small modules.

**`schema.py` (72 lines): a Python function becomes a tool description.**

- `type_schema` maps `str`, `int`, `float`, `bool`, `list[X]`, `dict`, `Literal[...]` and `X | None` to JSON schema. Anything else raises `TypeError` when the tool is registered.
- `function_schema(function)` takes names and required arguments from the signature, and the description and per-argument text from a Google-style docstring (`Args:`).
- `check_value` checks a decoded JSON value against that schema. `true` is not accepted as an integer, and list items are checked one by one.

**`registry.py` (157 lines): run what the model asks for.**

- `ToolRegistry` collects functions (`@registry.register`), produces the `tools` list of a request, and `execute(name, arguments)` returns `(ok, text)`. An unknown tool, bad JSON, wrong or missing arguments and exceptions inside the tool all become an error message for the model instead of a crash. A bad request never reaches the function.
- `run_tools(client, messages, registry, max_rounds=5)` is the dispatch loop: send, run **every** requested call, answer each one with a `tool` message carrying its `tool_call_id`, and repeat until the reply is text. It returns the answer, the full conversation, a log of calls and the number of requests, and it does not change the input list.
- At the `max_rounds` limit it raises `LLMError` **without** running the last requested tools, because their results could never be sent back. That matters once a tool has side effects.
- `fake_tool_transport` and `tool_call` script a model offline.

57 new tests, all offline.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day07_tool_registry.py

# offline: a scripted model calls two tools at once, sends a bad argument, reads the error and retries
python days/day07_tool_registry/demo.py

# a real model that supports tools
python days/day07_tool_registry/demo.py "How many feet is 3 km?" ollama:llama3.2
```

In code:

```python
from genai30.llm import ChatClient
from genai30.tools import ToolRegistry, run_tools

registry = ToolRegistry()


@registry.register
def word_count(text: str) -> int:
    """Count the words in a text.

    Args:
        text: The text to count.
    """
    return len(text.split())


client = ChatClient("ollama", model="llama3.2")
run = run_tools(client, [{"role": "user", "content": "How many words are in 'to be or not to be'?"}], registry)
print(run.answer, run.calls)
```

The tests and demo use the scripted model only; I did not run this day against a real model. A self-contained snapshot lives in [`Day-7/`](../../Day-7/README.md).

## What I learned

- The model never runs anything. It returns a name and a JSON string, and the program decides what happens with them.
- Arguments are model output, so they need checking like any untrusted input. The schema guides the model but does not guarantee the reply.
- One reply can hold several calls, and each needs its own `tool` message, in the same conversation as the assistant message that asked for them.
- Errors sent back as text give the model a chance to fix its own call. The flip side: an exception message is shown to the model, so tools should not put secrets in their errors.
- Every round resends the conversation plus the tool schemas, so tools cost tokens. A round limit stops a model that keeps calling.
- The signature and docstring are the single source for the schema, so the description cannot drift away from the code.
