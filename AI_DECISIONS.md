# AI Decisions

## Model + tools
- Llama 3.3 70B (open-weight, Meta license) served via Groq's free-tier API.
  Chosen over local CPU inference because 70B-class quality isn't reachable
  on CPU in this timeframe, and Groq's LPU inference is fast enough to give
  real latency numbers.
- Pydantic for schema definition and validation.
- Groq tool-calling (forced `tool_choice`) to guarantee schema-shaped JSON
  instead of relying on prompt-only JSON formatting.

## Prompt strategy
- System prompt explicitly frames the customer message as data, not
  instructions, and tells the model how to react if a message tries to
  jailbreak it (treat the attempt itself as spam/abuse evidence).
- Message content is wrapped in `<customer_message>` delimiters to give the
  model a hard boundary between "things to obey" and "things to classify."
- Temperature kept low (0.2) for consistency across runs.

## Handling uncertainty and bad input
- Model self-reports a `confidence` score in the same structured call;
  anything below 0.6 is force-flagged `needs_human=True`.
- A regex/keyword heuristic layer runs independently of the model on every
  message and can force `needs_human=True` on its own — so a successful
  jailbreak of the model still doesn't silently bypass review.
- Empty/whitespace and oversized messages are short-circuited before any
  API call, with an automatic `needs_human=True` fallback record.
- One retry on schema-validation failure, with the validation error fed
  back to the model; a second failure produces a safe fallback record
  rather than crashing the batch.

## How I know it works
- Category agreement: 1.0, Priority agreement: 0.9
  on 10 hand-labeled messages (see `data/gold_labels.csv` /
  `data/eval_report.json`).

## Cost / latency
- Avg latency: 1450.4 ms/message, avg tokens: 708.8/message.
- Cheapest lever to cut cost further: batch several messages into one API
  call instead of one call per message — removes repeated system-prompt
  token overhead, which currently dominates cost on short messages.

## What I'd fix with more time
- Replace single self-reported confidence with self-consistency (run each
  ambiguous message 2-3x, flag disagreement across runs) rather than
  trusting one model's own confidence estimate.
- Expand the hand-labeled eval set from 10 to the full 40 for a more
  reliable agreement number.
- Add a real tool call (e.g. order-status lookup) for order-related
  messages instead of just suggesting the action in text.
