# Day 28: Structured outputs: a Pydantic deal scanner with validation and retry

**Course link:** Week 8, Day 3 (the deal-scanning agent and structured outputs).

## What I built

`src/genai30/deals/`. Pydantic is the only new dependency (`pip install -e .[structured]`); everything else is Day 1's `ChatClient`. Importing `genai30.deals` does not import pydantic; its submodules do.

- **`schema.py`:** `Deal` (title, summary, price, url) and `DealSelection` (one to ten deals). `parse_price` turns what models write into a number (`"$1,299.00"`, `"USD 12"`, `"49.99"`) and refuses what is not one number (`"from $10 to $20"`, `"free"`, `true`). Unknown keys are refused, so the JSON Schema says `additionalProperties: false`. Two checks use the validation *context*: every `url` must be one of the feed's links, and the selection may not hold more deals than were asked for. A selection may not list one listing twice.
- **`structured.py`:** `ask_structured(client, Model, user, system=, context=, retries=)` puts the model's JSON Schema in the system prompt and calls `client.chat`. A reply that does not validate is appended to the conversation as an assistant turn, followed by a user turn that lists the problems (one line each: the path, what is wrong, the value that was sent), and the model is asked again, up to `retries` more times. It returns `Parsed(value, attempts)`, or raises `StructuredOutputError` that keeps every reply and its problems. `extract_json` finds the first JSON object or array in a reply, past chatter and code fences. `ScriptedTransport` replays fixed replies and keeps a copy of each request, for tests and demos. It works with any Pydantic model, not only deals.
- **`scanner.py`:** `Listing`, `load_feed`, `render_feed` and `scan_deals(client, listings, limit, retries)`, which numbers the listings in the prompt and passes the feed's links and the limit as the context.
- **`__main__.py`:** `python -m genai30.deals feed.json --provider ollama --limit 3`.
- `pyproject.toml` gains a `structured` extra (`pydantic>=2.10`).

## Try it

```bash
pip install -e .[dev,structured]
pytest tests/test_day28_structured_outputs.py   # 116 tests, all offline; they skip themselves without pydantic
python days/day28_structured_outputs/demo.py    # a scripted model that needs three tries, shown with what it was told
python -m genai30.deals feed.json --provider openai --model YOUR_MODEL --limit 3    # reads OPENAI_API_KEY
```

`feed.json` is a list of `{"title", "description", "url"}` objects. The command exits 1 when the setup is wrong or the model never produces a valid reply, and prints the last problems to stderr.

What the scripted model in the demo was told after its first reply (a chatty answer with a price range, a made-up link and an extra key):

```
Your last reply was not accepted:
- deals.0.rating: Extra inputs are not permitted (you sent 5)
- deals.0.price: price must be a single number such as 49.99 (you sent "from $279 to $299")
- deals.1.url: url is not in the feed; copy a link from the listings exactly (you sent "https://deals.example.com/p/999")
Reply again with one corrected JSON object and nothing else.
```

## What I learned

- **One class can be the prompt and the check.** `model_json_schema()` is what the model is shown and `model_validate_json()` is what its reply is held to, so the two cannot drift apart. `extra="forbid"` shows up in the schema as `additionalProperties: false`, and `Field(description=...)` becomes the instruction next to each field.
- **Models write numbers as text.** `"$1,299.00"` is easy to rescue; `"from $279 to $299"` is not, and guessing would hide the mistake. The `before` validator accepts the first kind and refuses the second with a message that says what a good price looks like.
- **A float with `gt=0` lets infinity through**, because inf is greater than 0 (`{"p": Infinity}` parsed to `inf` on pydantic 2.13.5). `allow_inf_nan=False` closes it, and a test fails without it.
- **Validation context keeps the checker honest about the world.** The schema cannot know which links were in the feed. `model_validate_json(text, context={"urls": ..., "limit": ...})` hands that to the validators, so a made-up link is a normal validation error, with a path, and the model is told to copy one from the listings.
- **Errors arrive in layers.** Field errors are reported first. The rules about the whole object (no repeats, at most N deals) run only after every field passes, so the demo takes three tries: fix the fields, then fix the count. Pydantic does not report both at once.
- **The feedback is worth designing.** One line per problem with the path (`deals.1.url`), Pydantic's own words with the `Value error,` prefix dropped, and the offending value quoted and cut to 60 characters. A rule about the whole object does not repeat the whole reply. At most eight lines go back, then "and N more".
- **Keep the bad reply in the conversation.** The model sees what it said and what was wrong with it. Each retry builds a new message list instead of extending the old one, and the scripted transport records a deep copy, so a test can see exactly what every call was sent (the first call has two messages, the second four).
- **A failed call is not a bad answer.** `LLMError` (no network, bad key, a 500) is not retried: another call would not help and costs money. Only a reply that arrived and did not validate is sent back.

## Limits

- **Never run against a real model or a real feed.** Every reply in the tests and the demo is scripted. I do not know how often real models need a retry with this prompt, whether small local models cope with a schema that has `$defs`, or how they react to the feedback wording.
- **The price is not checked against the listing.** The links are checked against the feed, but a model can still write a price that is nowhere in the listing's text. A real scanner would compare the two.
- **Prompt and validate only.** No provider JSON mode, no strict `response_format` schema and no tool-call schema. Those reduce malformed output but not wrong content (a made-up link is still valid JSON), so the validation stays either way. Not built or tried.
- **A fixed number of retries, no backoff.** Each retry sends the whole conversation again, so a stubborn model costs more with every try.
- **Dollars only.** `"€20"` and `"1.299,00"` are refused. Only the first JSON object or array in a reply is read; a second one is ignored.
- **Two pydantic versions.** The tests passed on 2.10.6 and 2.13.5, so the extra says `>=2.10`; older ones were not tried.
- **CI skips these tests.** The workflow installs `.[dev]`, which has no pydantic, and the workflow file is not something this repo's daily push can change; run them with the `structured` extra.
- **Tests checked by breaking the code.** I changed the code in 21 ways (a retry count off by one, a dropped context, a limit that uses `>=`, a repeat check that needs three copies, infinity allowed, a transport that keeps a shared list, and so on) and ran the tests after each: 19 were caught, and after I added two tests for a JSON array inside prose, 20. The survivor changes nothing: it catches `LLMError` around the validation call, but the model call is outside that `try`.
