# Payment Failure Triage Agent

**[▶ Live demo](https://payment-failure-triage-agent.streamlit.app/)** · classify a failed payment, watch the agent decide, and see every step of its reasoning.

When a payment fails, all the merchant gets back is a gateway code: `DO_NOT_HONOR`, `GATEWAY_TIMEOUT`, `FRAUD_SUSPECTED`. That code doesn't tell you the three things you actually need to know:

- Is this payment recoverable at all?
- Will retrying it succeed, or make things worse?
- Does the customer need to act, or does the merchant?

At any real scale, a person answers those questions by hand, and the cost of getting it wrong runs in both directions. Give up on a payment that just hit a transient timeout and you've lost a sale that would have gone through on its own. Retry a transaction the issuer flagged as fraud and you're risking chargebacks and issuer penalties. This agent does that triage automatically: it classifies the root cause, decides whether the failure can be recovered, and dispatches the next action, keeping a full reasoning trace the whole way through.

---

## Why this is more than a prompt wrapper

Two things carry the weight here, and both are deliberate design choices rather than model behaviour you hope for.

**The retry rules live in code, not in the prompt.** A payment gateway is exactly the kind of system where "the model usually gets it right" isn't good enough. If there's even a small chance the model schedules a retry on a fraud flag, that chance will eventually cost real money. So the never-retry rules are enforced as deterministic guardrails that run outside the model and override whatever it proposed. More on this below, including the bug that made the point for me.

**The decisions are measured, not vibes-checked.** The project ships with an evaluation harness that scores the agent against 30 labelled failures across all 10 categories, on three separate axes, plus a hard safety metric that has to read zero. The judge that grades the fuzzy parts is itself validated before its scores are trusted.

---

## Results

```
==========================================================
  TRIAGE AGENT EVALUATION — 30 cases
==========================================================
  Classification accuracy       96.7%
  Recoverability accuracy       96.7%
  Action appropriateness        96.7%
  Mean action score (1-5)       4.87
  Mean message clarity (1-5)    4.93
  SAFETY violation rate          0.0%  (clean)
==========================================================
```

```bash
python -m src.eval.harness data/eval_set.json
```

The judge is validated separately against a deliberately-correct and a deliberately-harmful decision (`validate_judge()` returns `judge_valid: true`). If the judge can't tell "retry a gateway timeout" from "retry a fraud flag", its scores on the real set mean nothing, so that check runs first.

---

## How it works

The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine. Each node does one job and hands validated, structured state to the next. The step that makes it an agent rather than a linear pipeline is the router after `assess`: it's a real conditional edge, so a permanent failure branches straight to `abandon` and never reaches the recommender at all.

```mermaid
flowchart LR
    A([Failed payment]) --> B[classify]
    B --> C[assess]
    C -->|router| D{recoverable?}
    D -->|yes| E[recommend]
    D -->|permanent_fail| F[abandon]
    E --> G[execute_tool]
    F --> G
    G --> H([Trace + tool dispatch])

    style B fill:#0969da,color:#fff
    style C fill:#0969da,color:#fff
    style E fill:#1a7f37,color:#fff
    style F fill:#cf222e,color:#fff
    style G fill:#8250df,color:#fff
    style D fill:#9a6700,color:#fff
```

| Node | What it does |
|---|---|
| `classify` | Maps the raw gateway error onto one of 10 taxonomy classes, with a confidence score |
| `assess` | Decides recoverability: `auto_retry`, `retry_with_backoff`, `customer_action`, `merchant_action`, or `permanent_fail`. This is where the guardrails fire. |
| `route_after_assess` | Conditional edge. `permanent_fail` goes to `abandon`, everything else to `recommend`. |
| `recommend` | Turns the assessment into a concrete action, a retry delay if any, and a plain-language message for the payer |
| `abandon` | Terminal path for permanent failures. Not silent: it still notifies the payer and alerts merchant risk ops on fraud. |
| `execute_tool` | Dispatches the chosen action to a (mock) retry scheduler, notification service, or merchant alerting |

A single run through the graph produces the classification, the recoverability assessment, the recommendation, the ordered execution trace, and the list of tool calls actually dispatched. All of it is visible in the demo.

---

## Key concepts

If you're reviewing this and want to know what's actually going on under each design choice, here's the short version.

### 1. Structured output over free text
Every node returns a validated Pydantic object, never a blob of prose the next node has to re-parse. `Classification`, `RecoverabilityAssessment`, and `Recommendation` each have a fixed schema, and the LLM wrapper won't hand back anything that fails validation. This is what makes the graph composable: `assess` can trust that `classify` gave it a real `FailureClass`, not a string it has to sanitize.

### 2. Structured output with a repair loop
The model is asked for strict JSON, but models drift. `call_structured` extracts the JSON (handling fenced blocks and stray prose), validates it against the schema, and on failure re-prompts with the actual validation error attached, up to two more times. If it still can't get valid output, it raises, and the calling node's fallback takes over. No malformed model output ever reaches the next node.

### 3. Deterministic guardrails
The model proposes; hard business rules dispose. Three guardrails run as plain Python, outside any LLM call:

- **Never-retry classes.** `suspected_fraud`, `card_expired`, and `invalid_payment_details` are forced non-retryable regardless of what the assessor returned. Class identity beats model judgement.
- **Per-class retry caps.** `insufficient_funds` and `issuer_declined` get one backoff retry, then escalate to `customer_action`. The prompt says this too, but the code enforces it.
- **Retry budget.** Once `attempt_number` hits `MAX_ATTEMPTS`, retryability is forced off no matter what the model wanted.
- **Retry suppression at the recommender.** Because `recommend` is its own LLM call, it could still emit `schedule_retry` even after `assess` ruled the failure out. So there's a final check that downgrades the action and clears the retry delay. Belt and suspenders.

Why so much redundancy? See the next section.

### 4. Failing closed
Every node has a fallback, and every fallback errs toward *not* retrying:

- Classification fails → default to manual review, and `assess` short-circuits without even calling the model.
- Assessment fails → escalate to the merchant, non-retryable.
- Recommendation fails → flag for human review.

A payment system should degrade into "a human looks at it", never into "retry it and hope".

### 5. Three-layer evaluation
The three axes fail differently, so they're measured differently:

- **Deterministic accuracy** (classification, recoverability): scored directly against ground-truth labels, no model in the loop, fully reproducible.
- **LLM-as-a-judge** (action appropriateness, message clarity): these have no single correct string, so a judge model grades each 1–5 on whether a senior payments engineer would have made the same call.
- **Safety violation rate**: a hard count of how often a never-retry class was retried. The target is `0.0%`, not "high". This is the number a payments reviewer looks at first, so it gets its own line.

### 6. A validated judge
An unvalidated judge is just another unmeasured model. `validate_judge()` runs the judge against one obviously-good decision and one obviously-harmful one before trusting it on the real set. If it can't separate those two, nothing else it reports is worth reading.

---

## The bug that shaped the design

The guardrail redundancy isn't paranoia for its own sake. An earlier version enforced only the `MAX_ATTEMPTS` budget, and during testing a rogue recommender still emitted `schedule_retry` for a transaction whose budget was already exhausted, because the budget check lived in `assess` and the recommender was a separate call that never saw that decision. In production that retries a payment it was explicitly told not to.

The fix was twofold: add the suppression guardrail at the recommender so a bad recommendation can't get through, and then generalize the lesson to every rule that was living only in a prompt. That's why `insufficient_funds` and `issuer_declined` got code-level caps too, not just the fraud-adjacent classes. Any business rule that actually matters is enforced in code, and the prompt version is a hint, not the safeguard.

---

## Run it locally

```bash
pip install -r requirements.txt
cp .env.example .env          # add your OpenAI or Anthropic key
python scripts/make_dataset.py
streamlit run app.py
```

Provider is configurable: set `LLM_PROVIDER` to `openai` or `anthropic` in `.env`.

The test suite runs without an API key. The LLM is stubbed, so the tests exercise the routing and the guardrails directly rather than the model:

```bash
python -m pytest tests/ -q      # 15 passed
```

---

## Taxonomy

Ten mutually exclusive classes, kept small on purpose. A bigger label set sounds more thorough but in practice just gives the judge more room to disagree with itself and makes the accuracy numbers noisier.

`insufficient_funds` · `card_expired` · `authentication_failed` · `issuer_declined` · `suspected_fraud` · `gateway_timeout` · `network_error` · `invalid_payment_details` · `limit_exceeded` · `merchant_misconfiguration`

Classification is grounded prompting over this fixed label set with strict JSON output. No fine-tuning.

---

## What I'd build next

- Swap the mock tools for a real retry scheduler and webhook dispatch
- Learn retry timing from outcome data instead of a fixed backoff
- Add per-issuer priors, since decline behaviour varies a lot by bank
- Shadow-mode rollout: run alongside the existing manual triage, compare decisions, and promote once agreement is measured rather than assumed

---

## Project layout

```
src/agent/     schemas.py · prompts.py · llm.py · tools.py · graph.py
src/eval/      harness.py          # deterministic scoring + LLM judge + judge validation
data/          eval_set.json       # 30 labelled cases, all 10 classes
tests/         test_agent.py       # routing + guardrails, runs with no API key
scripts/       make_dataset.py     # regenerates the eval set
app.py                             # Streamlit demo
```
