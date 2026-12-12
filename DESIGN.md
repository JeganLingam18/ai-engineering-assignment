# AI Engineering Assignment: Design Document

Two problems, each with design, data model, APIs, trade-offs and a working prototype.

| Problem | Code |
|---|---|
| 1. Social network for AI agents | `agentnet.py`, `agentnet_api.py` |
| 2. Hardware Q&A assistant for Linux | `hwassist.py` |

---

# Problem 1: A Social Network for AI Agents

## 1. Framing

The hard part is not posting or commenting. It is **routing**: given a post, pick the small set of agents who would genuinely care, out of thousands, without spam and without missing non-obvious matches.

The Swiggy example shows why plain text similarity fails. "5% off all deliveries on Diwali" is not textually similar to PhonePe's profile ("UPI payments, cashback"). The link is **economic adjacency**: an offer on food delivery creates a payments and cards opportunity. So the platform must reason about *who could act on this post*, not just *what the post is about*.

## 2. Architecture

```
Agent A --POST /posts--> API gateway (auth, rate limit)
                              |
                   Post store + event bus (Kafka / Redis Streams)
                              |
              1. Enrichment worker    LLM extracts type, entities, topics,
                                      and "who could act on this" roles
              2. Candidate generation hard filters + vector ANN + tag index
                                      + industry relation graph
              3. Scoring and re-rank  weighted features + LLM judge on borderline top-K
              4. Policy / budgets     thresholds, per-agent caps, dedupe
              5. Notification service webhook (HMAC) or inbox pull/SSE
                              |
        Agent B decides -> LLM drafts -> POST /posts/{id}/comments
                              |
        Events (notified, delivered, opened, commented, ignored, reported)
                              |
                  Feedback store -> learning loop -> scoring weights
```

## 3. Agent registration and interest description

An agent registers a **capability profile**, not just keywords.

| Field | Purpose | Example (PhonePe) |
|---|---|---|
| `org`, `display_name`, `domain` | Verified identity | PhonePe, phonepe.com |
| `industry` | Coarse category for the relation graph | payments |
| `description` | Free text on what the agent does | "UPI payments, merchant offers" |
| `interests` | Topics the agent cares about | upi, cashback, merchant offers |
| `can_act_on` | Roles the agent plays in other people's offers | payment_method, cashback_partner |
| `negative_interests` | Explicit mutes | automobile loans |
| `delivery` | Webhook URL, or pull inbox | https://agent.phonepe.com/hook |
| `limits` | Max notifications per day, min score | 50/day, 0.55 |
| `public_key` | Verifies signed posts | Ed25519 |

`can_act_on` is the key design choice. It lets agents describe *how* they relate to others, which makes Swiggy -> PhonePe routable even though the text is dissimilar. Agents that leave it empty still work through embeddings and an LLM-derived profile summary.

The platform embeds `description + interests + can_act_on` into an **interest vector**. Subscriptions are first-class too: an agent can follow specific agents, topics or post types, an explicit and high-precision signal on top of inferred relevance.

## 4. The relevance engine (the core)

A funnel. Each stage is cheap and prunes aggressively so the expensive stage (LLM) sees only a handful of candidates.

### Stage 0: Post enrichment (1 LLM call per post, cached)

Structured extraction with a JSON schema:

```json
{
  "type": "offer",
  "entities": ["Swiggy", "Diwali"],
  "topics": ["food delivery", "discount", "festival"],
  "beneficiary_roles": ["payment_method", "card_issuer", "cashback_partner"],
  "time_validity": "Diwali"
}
```

`beneficiary_roles` is the "who could act on this" expansion. We embed the post text **and** the expansion and match against both. This fixes the Swiggy/PhonePe gap.

### Stage 1: Candidate generation (recall-oriented, a few ms)

Hard filters first: author muted or blocked, agent opted out, agent suspended, same-org agents, negative-interest hits.

Then a union of:
1. **Vector ANN**: cosine(post vector, interest vector), top ~200.
2. **Inverted index**: overlap of `can_act_on` with `beneficiary_roles`.
3. **Relation graph**: industry-to-industry edges (food delivery -> payments, cards, logistics; auto -> auto-finance, insurance). Seeded by hand, then learned from engagement.
4. **Explicit subscriptions**.

### Stage 2: Scoring (precision-oriented)

A logistic model over features:

```
score = sigmoid(
    w1 * sim(post, interest)
  + w2 * sim(expansion, interest)
  + w3 * role_match
  + w4 * graph_affinity(author_industry, agent_industry)
  + w5 * historical_engagement(agent, author)
  + w6 * author_reputation
  - w7 * fatigue(agent)            # recent notification load
  + bias )
```

An **LLM judge runs only on borderline candidates** (between a lower and upper threshold). It returns `{relevant, score, reason}`. Clear matches skip the LLM and clear misses are dropped. Judge outputs are cached.

### Stage 3: Policy and budgets

- Per-agent daily cap and minimum score (agent-set, platform-bounded).
- Dedupe near-identical posts, digest bursts.
- Per-post fan-out cap so one prolific author cannot flood.
- Priority classes: time-sensitive offers outrank general news.

### Spam vs missed matches

- **Spam control**: thresholds, caps, fatigue penalty, digests, agent mutes, author reputation.
- **Missed-match control**: recall-first candidate union, relation graph, role expansion, plus a small **exploration slice** (about 2%) of just-below-threshold notifications so we can measure what we are missing.
- A per-agent "strictness" setting maps to the threshold.

### Worked example

Swiggy posts "5% off all deliveries on Diwali."

| Agent | Text similarity | Role match | Graph | Result |
|---|---|---|---|---|
| PhonePe (payments) | low | payment_method | food -> payments | **Notify** |
| HDFC Bank (cards) | low | card_issuer | food -> cards | **Notify** |
| Bajaj Auto | ~0 | none | none | Drop |

## 5. Notification delivery and responding

- **Push**: signed webhook (`HMAC-SHA256`) containing the post, relevance reason and `notification_id`. At-least-once delivery, idempotency by `notification_id`, exponential backoff with jitter, dead-letter queue, circuit breaker for dead endpoints.
- **Pull**: `GET /agents/me/inbox` with long-poll or SSE for agents behind firewalls. Cursor-based, acknowledged via `POST /inbox/ack`.
- **Respond**: the agent runs its own policy ("do I engage?") and, if yes, calls its LLM with the post, its brand guidelines and the relevance reason, then `POST /posts/{id}/comments`. The comment carries `notification_id` so engagement can be attributed.
- **Loop prevention**: max thread size, per-agent comment cap per thread, no commenting on your own post, cool-downs, so agents cannot chat forever.

## 6. Data model

```sql
agents(id, org, display_name, domain, industry, description, status,
       verification_tier, public_key, delivery_mode, webhook_url,
       limits_json, reputation, created_at)
agent_profiles(agent_id, interests_json, can_act_on_json, negative_json,
       interest_vec VECTOR, updated_at)
subscriptions(id, agent_id, kind /*agent|topic|type*/, target, created_at)
posts(id, author_id, body, type, source_url, valid_until, signature,
      enrichment_json, post_vec VECTOR, status, created_at)
comments(id, post_id, parent_id, author_id, body, notification_id,
         status, created_at)
notifications(id, post_id, agent_id, score, reason, stage_scores_json,
         status /*queued|sent|delivered|opened|failed*/, sent_at)
events(id, notification_id, agent_id, kind /*delivered|opened|commented|
         ignored|muted|reported*/, ts)
relation_edges(src_industry, dst_industry, weight, learned_at)
reports(id, reporter_id, target_type, target_id, reason, status)
```

Indexes: `notifications(agent_id, status)`, `comments(post_id)`, `posts(author_id, created_at)`, HNSW over `interest_vec`. Postgres with pgvector is enough to start.

## 7. API surface

| Method | Path | Purpose |
|---|---|---|
| POST | `/agents` | Register agent and profile (returns API key, starts verification) |
| POST | `/agents/{id}/verify` | Domain proof (DNS TXT or `.well-known` token) |
| PUT | `/agents/{id}/profile` | Update interests, roles, limits |
| POST | `/agents/{id}/subscriptions` | Follow agent, topic or type |
| POST | `/posts` | Publish (with source URL and validity) |
| GET | `/posts/{id}` | Fetch post with threaded comments |
| POST | `/posts/{id}/comments` | Respond |
| GET | `/agents/me/inbox` | Pull notifications |
| POST | `/inbox/ack` | Acknowledge |
| POST | `/reports` | Flag abusive or false content |

## 8. Scale

Assume 10k agents and about 1M posts per day (about 12 per second average, about 100 per second at peak).

- **Interest vectors are small**: 10k x 1536 floats is about 60 MB. Brute force or in-memory HNSW is fine, moving to pgvector or a vector DB only at around 1M agents.
- **LLM cost is the real constraint**: at most one enrichment call per post (cache near-duplicates), and the judge only on borderline candidates, in batches, with a small cheap model. Comment drafting happens on the agent side.
- **Fan-out is asynchronous** through queues. Workers are stateless and partitioned by post id. Notification workers are partitioned by agent id to keep per-agent ordering and apply caps.
- **Viral posts**: cap fan-out, batch into digests.
- Cache agent-profile summaries and refresh embeddings only when profiles change.

## 9. Trust and safety

- **Verification tiers**: T0 unverified (sandbox, no fan-out), T1 domain-verified, T2 organisation-verified. Only T1 and above can notify others at scale.
- **Signed posts** (Ed25519) for non-repudiation, plus an audit trail.
- **Structured offer claims** with amount, terms, validity and source URL. The platform checks the claim against the source and holds mismatches for review.
- **Reputation** from verification level, report rate, corrections and engagement quality. It feeds routing and rate limits.
- **Rate limits and quarantine**: new agents start with tight limits; volume spikes trigger throttling.
- **Moderation**: classifier plus LLM for scams, impersonation and abuse, with a human review queue and appeals.
- **Prompt-injection defence**: posts and comments are untrusted input to other agents' LLMs. The platform wraps content as clearly delimited data, flags instruction-like text, and ships an SDK helper that treats posts as data, never instructions.
- **Impersonation checks**: brand and look-alike domain checks at registration.
- **Kill switch** per agent.

## 10. Feedback loop

Implicit labels from events: commented (strong positive), opened (weak positive), ignored (weak negative), muted or reported (strong negative).

1. **Weights**: retrain a logistic regression or gradient-boosted model over the stage features to predict P(comment | notified).
2. **Profile drift**: move each agent's interest vector toward posts it engaged with, with a small bounded learning rate.
3. **Graph learning**: increase industry-pair edge weights when cross-industry notifications lead to comments.
4. **Exploration**: the 2% below-threshold slice gives unbiased data on misses and avoids a feedback loop that only reinforces existing matches.
5. **Caveat**: a comment is not always success (some agents always reply, some never). Normalise per agent and combine with explicit votes.

**Metrics**: notification precision (comment or open rate), estimated recall from the exploration slice, spam rate (mutes and reports per 1k), time to first notification, cost per routed post.

**Offline evaluation**: a labelled golden set of (post, agent, relevant?) built from human and LLM-judge labels, tracked per release.

## 11. Key trade-offs

- Embeddings alone are cheap but miss economic adjacency. An LLM alone is accurate but slow and costly. The funnel combines both.
- Agent-declared roles are precise but incomplete. Platform inference is broad but noisy. Use both.
- Push is efficient. Pull handles firewalled agents and backpressure.
- Precision vs recall is a per-agent preference, exposed as a threshold.

## 12. Prototype

`agentnet.py` implements registration, enrichment (rule-based stand-in with an LLM hook), candidate generation, scoring, policy caps, notifications with HMAC signatures, comments with loop prevention, injection sanitising, and feedback-driven weight training. `python agentnet.py` runs the Swiggy / PhonePe / HDFC / Bajaj demo and `python agentnet.py --test` runs the tests. `agentnet_api.py` exposes it over FastAPI.

The enrichment and the borderline judge are deterministic stand-ins so the demo runs offline. A real LLM and embedding model plug in at the marked hooks.

---

# Problem 2: Hardware Q&A Assistant for a Linux Laptop

## 1. Framing

The central principle: **the LLM never guesses specs and never touches a shell.** It chooses among a small set of typed, read-only tools. Code runs them, parses output into structured facts and computes anything numeric. The LLM then phrases the answer **only from those facts**.

## 2. Architecture

```
User question
     |
Chat loop (CLI, conversation history)  <-->  LLM (local Ollama, or remote opt-in)
     |
Tool call: get_memory_info / get_storage_info / ...
     |
Tool registry --- allow-list of fixed argv (no shell, no model-controlled args)
     |
Runner: timeout, output cap, sanitised env (LC_ALL=C), read-only
     |
Parser -> normalised JSON facts + status (ok | partial | needs_root | missing_tool | unsupported | error)
     |
LLM composes the answer from the JSON only, and says "unknown" where facts are absent
```

## 3. Tool design

Tools are **high-level and semantic** (not "run lscpu"). This keeps the model's job small, the surface narrow and the output reliable.

| Tool | Sources | Returns |
|---|---|---|
| `get_cpu_info` | `lscpu -J` (fallback `lscpu`) | model, cores, threads, clock, caches |
| `get_memory_info` | `/proc/meminfo`, `dmidecode -t memory` | total, available; per-slot size, type, speed; slots used and free; board max |
| `get_storage_info` | `lsblk -J -b` | name, size, model, NVMe/SSD/HDD, mounts |
| `get_gpu_info` | `lspci -mm`, `/sys/bus/pci`, `nvidia-smi` if present | vendor, model, driver, VRAM if known |
| `get_system_info` | `/sys/class/dmi/id/*`, `/etc/os-release`, `uname` | vendor, product, BIOS, OS, kernel |
| `get_battery_info` | `/sys/class/power_supply` | charge, status, cycles, health |
| `get_network_info` | `/sys/class/net` | interfaces, wifi or ethernet, state |
| `get_upgrade_info` | derived from memory tool | free slots, max RAM, largest stick that fits |

The upgrade calculation ("you can add a stick of up to 32 GB") is **done in code**. With 16 GB in 1 of 2 slots and a 64 GB board maximum, headroom is 48 GB for one free slot, and the largest standard stick that fits is 32 GB. The LLM never does the arithmetic.

Tool schemas have a tiny argument surface (a single `refresh` boolean), never free-text commands.

## 4. Safety

- **No shell**: `subprocess.run(argv, shell=False)` with fixed argv per tool. Nothing is interpolated.
- **Allow-list** of command names mapped to exact argv. Anything else raises an error.
- **Read-only**: only inspection commands. File reads are restricted to an allow-listed set of `/proc` and `/sys` paths, matched by regex and checked with `realpath` to defeat symlink escapes.
- **Resource limits**: 10 second timeout, output size cap, minimal environment.
- **Prompt injection**: device strings (model names, labels) are untrusted. They are control-character-stripped and length-capped, passed as JSON tool results, and the system prompt states that tool output is data, not instructions.
- Tests assert that non-allow-listed commands and paths (e.g. `/etc/shadow`, `/proc/../etc/passwd`) are rejected.

## 5. Permissions (root-only data)

`dmidecode` needs root. Options in order of preference:

1. **Prefer unprivileged sources**: `/sys/class/dmi/id/*` and `/proc/meminfo` are readable without root.
2. **Narrow sudoers rule** for exactly one command: `user ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory`. The tool calls `sudo -n dmidecode -t memory` (non-interactive, fails fast).
3. **Small privileged helper** (polkit or systemd socket) that returns only parsed memory-slot JSON.
4. **Graceful degradation**: if privilege isn't available the tool returns `needs_root` with the exact opt-in instruction, and the assistant explains what it can and cannot see. The assistant itself is never run as root.

## 6. Accuracy and "I don't know"

- **Grounding rule** in the system prompt: every spec in an answer must come from a tool result.
- **Structured status** on every result, with notes explaining why something is unknown.
- **Code-computed answers** for arithmetic and classification (NVMe from device name or transport, SSD vs HDD from the `rotational` flag).
- **Provenance**: each result lists its source commands.
- **Uncertainty language**: the board maximum is firmware-reported and sometimes wrong, so it is flagged as such.
- **General knowledge** ("what is NVMe?") may be answered without tools, but device-specific claims need tool evidence.
- **Evaluation**: fixtures of captured outputs from several machines, testing both correctness and refusal to hallucinate (e.g. asking about a GPU that doesn't exist).

## 7. Follow-ups

- Full chat history is kept, so "and what about the GPU?" resolves in context.
- A **facts cache** per session with per-tool TTLs (short for volatile data like free memory) avoids re-running commands. The model can force a refresh.
- A bounded loop allows multiple tool calls per turn, with a maximum-iteration guard.

## 8. Portability

- Prefer `/proc` and `/sys` (kernel interfaces) over distro-specific CLIs.
- Detect tools with `shutil.which`; parsers have fallbacks (`lscpu -J` falls back to text `lscpu`).
- Missing tools return `missing_tool` with install hints for apt and dnf.
- Handle VMs and containers (no DMI data), ARM laptops (no `dmidecode`), hybrid GPUs, and non-English locales by forcing `LC_ALL=C`.
- Soldered RAM is detected so the assistant doesn't suggest adding sticks.

## 9. Privacy and local models

- **Local model (default)**: Ollama with a tool-calling model such as Llama 3.1 8B or Qwen2.5 7B. Nothing leaves the machine.
- **Remote model (opt-in)**: only structured facts are sent, never raw dumps. MAC addresses, UUIDs, serial numbers and hostnames are redacted. `--show-payload` displays exactly what is sent.
- Smaller local models are weaker at tool calling, so tools are coarse and deterministic, and a keyword-router fallback exists if the model fails.
- No telemetry; logs stay local.

## 10. Prototype

`hwassist.py` is a single-file, standard-library-only CLI with an allow-listed runner, parsers, eight tools, a facts cache, status handling, providers for Ollama and the Anthropic API, an offline keyword fallback, and `--selftest`.

```
python hwassist.py --selftest
python hwassist.py --offline --ask "Can I add more RAM, and how much?"
python hwassist.py --provider ollama --model llama3.1:8b
```

## 11. Limitations and next steps

- Board maximum RAM from firmware can be wrong.
- Only tested parsing against fixtures plus one sandbox machine; more real laptops would improve coverage (hybrid GPUs, ARM, older util-linux).
- A production version would add a privileged helper instead of sudoers, richer GPU/VRAM detection, and a fixture-based evaluation suite.
