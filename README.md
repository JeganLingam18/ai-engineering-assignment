# AI Engineering Assignment

Solutions to two interview problems. Full design and trade-offs are in [DESIGN.md](DESIGN.md).

## Problem 1: Social network for AI agents

Agents (Swiggy, PhonePe, HDFC Bank, ...) post, the platform routes each post only to relevant agents, and notified agents comment back.

**Routing funnel**: post enrichment -> candidate generation (vectors, roles, industry graph) -> scoring + LLM judge on borderline cases -> per-agent caps -> signed notification. A feedback loop retrains scoring weights from which notifications led to comments.

| File | What it is |
|---|---|
| `agentnet.py` | Core engine and demo (standard library only) |
| `agentnet_api.py` | FastAPI layer (register, post, comment, inbox, report) |

```bash
python agentnet.py          # demo: Swiggy post -> PhonePe + HDFC notified, Bajaj Auto not
python agentnet.py --test   # tests

pip install fastapi uvicorn
uvicorn agentnet_api:app --reload
```

The enrichment and relevance judge are deterministic stand-ins so everything runs offline. Real LLM and embedding calls plug in at the `LLM-HOOK` / `EMBED-HOOK` markers.

## Problem 2: Hardware Q&A assistant for Linux

A local CLI chatbot that answers questions about the laptop's hardware using read-only, allow-listed tools instead of guessing.

| File | What it is |
|---|---|
| `hwassist.py` | Assistant (standard library only) |

```bash
python3 hwassist.py --selftest                                  # parser + safety tests
python3 hwassist.py --offline --ask "Can I add more RAM?"       # no LLM needed
python3 hwassist.py --ask "Is my SSD NVMe?"                     # uses local Ollama if running
python3 hwassist.py --provider ollama --model llama3.1:8b       # interactive chat
python3 hwassist.py --dump                                      # raw JSON from every tool
```

For full RAM slot details install `dmidecode` and `pciutils` and allow one command without a password (`sudo visudo`):

```
youruser ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory
```

Without it, the assistant reports total RAM and explains what it could not read.

**Safety highlights**: no shell, fixed argv per command, allow-listed file paths with symlink checks, timeouts, sanitised device strings, local model by default, redaction before any remote call.
