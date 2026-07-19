# Weekend Build Plan

The scaffold is complete and tested. Your job this weekend is to wire in a real
LLM, run the eval, deploy it, and write the README numbers. Roughly 8–10 focused
hours, with slack built in.

---

## Saturday — get it running for real (4–5 hrs)

**1. Setup (30 min)**
```bash
cd payment-triage
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your real API key
python -m pytest tests/ -q    # should be 9 passed
```
Tests pass without an API key. If they fail, fix that before anything else.

**2. First real run (45 min)**
```bash
python scripts/make_dataset.py
streamlit run app.py
```
Click through all five presets. You're looking for: does the classification
look sane, does the trace read clearly, do the guardrails fire on the
"Retry budget exhausted" and "Suspected fraud" presets.

**3. Prompt iteration (1.5–2 hrs) — this is the real work**
```bash
python -m src.eval.harness data/eval_set.json
```
Read `eval_results.json`. Find the misclassified cases, look at `per_class_accuracy`,
and fix the prompts in `src/agent/prompts.py`. Typical fixes:
- Ambiguous classes need sharper boundary language in the taxonomy block
- Add a disambiguation rule when two classes keep getting confused
- `issuer_declined` vs `suspected_fraud` is the usual confusion pair

Re-run after each change. Stop when classification accuracy is comfortably
above 85% and **safety violations are at zero**. Zero is non-negotiable — it's
the number a payments reviewer will look at first.

**4. Validate the judge (30 min)**
```python
from src.eval.harness import validate_judge
print(validate_judge("data/eval_set.json"))
```
`judge_valid` must be `True`. If not, tighten `JUDGE_PROMPT`.

---

## Sunday — deploy and write it up (3–4 hrs)

**5. Deploy (1–1.5 hrs)**

Streamlit Community Cloud is the fastest path for a Streamlit app:
1. Push to a public GitHub repo
2. share.streamlit.io → connect repo → set main file to `app.py`
3. Add `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`) and `LLM_PROVIDER` in
   **Settings → Secrets**
4. Deploy, then **open the live URL in an incognito window** and click through
   every preset

Alternatives: Hugging Face Spaces (pick the Streamlit SDK), or Replit.

> Budget guard: put a spend cap on the API key before the link goes public.

**6. README numbers (30 min)**

Paste your real eval output into the README block where the placeholders are.
Do not ship a README with `__._%` in it. The numbers are the whole pitch.

**7. Record a 2-min backup video (30 min)**

Even with a live link, record it. Deployments break at the worst time.
Suggested flow:
- 0:00 the problem — an opaque gateway code, and why triage is expensive
- 0:20 gateway timeout → auto-retry → tool dispatch
- 0:50 suspected fraud → permanent fail → abandon (never retried)
- 1:10 retry budget exhausted → **guardrail overrides the model**
- 1:30 the eval output, ending on the zero safety violations
- 1:50 one line on what you'd build next

**8. Final pass (30 min)**
- `.env` is gitignored and **no key is in the repo history**
- Live link works in incognito
- `pytest` green on a fresh clone
- README numbers are real

---

## Submission checklist

- [ ] Live URL loads and all five presets work in incognito
- [ ] README leads with real eval numbers, safety violations at 0
- [ ] Tests pass on a clean clone with no API key
- [ ] No secrets committed
- [ ] 2-min video recorded as backup
- [ ] Spend cap set on the API key

---

## Scope discipline

If you fall behind, cut in this order: the Streamlit polish, then the extra
eval cases, then the judge validation. **Never cut the guardrails, the safety
metric, or the eval harness** — those are the reason this submission beats a
prompt wrapper.

The brief said core logic over surface polish. Build to that and don't get
pulled into making the UI pretty.
