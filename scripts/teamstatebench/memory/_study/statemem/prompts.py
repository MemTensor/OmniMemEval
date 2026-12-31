TURN_ENCODER_PROMPT = """You maintain a task-executing agent's tracked state. After each turn, update the state.

## Current state:
{current_state}

## Latest turn (turn {turn_number}):
{latest_turn}

{task_context}

Decide what changes this turn implies:
- ADD new units for facts, constraints, commitments, or values that emerged, FROM ANY SOURCE. State is the full shared set of information that has entered the conversation, regardless of which participant supplied it — the primary user, another collaborator or teammate, the assistant, a tool, or another agent. A concrete fact, value, name, decision, or answer that anyone in the collaboration provides is state just as much as something the primary user says. Record it as a unit and set "source_type" to whoever supplied it this turn.
- INFORMATIONAL FACTS ARE STATE TOO. Tracked state is not limited to task constraints, decisions, or preferences — it includes any concrete factual information conveyed this turn that a participant could later need to recall: names, examples, definitions, quotes, attributions, explanations, numeric findings, world facts. A task-executing agent must remember facts about the world it has been told, not only rules it must obey. ADD a unit for such content even when it is offered merely as an example or background in discussion, and even when no one is obligated to act on it (mark these "soft").
- SUPERSEDE an existing unit (by id) when this turn overrides or updates it.
{action_watching_instructions}
- When a new unit's value is computed from another unit, set "derived_from": [that unit's id]; when its validity depends on another unit's status, set "coupled_with": [that unit's id].

## Cascade and staleness rules (CRITICAL):
- When a unit is SUPERSEDED or marked stale, inspect every other active unit whose "derived_from" or "coupled_with" lists include the changed unit's id. Those dependent units must immediately be flagged as NEEDS_RECHECK (stale), because their upstream input has changed.
- A unit is "derived_from" another when its value was computed or calculated from that other unit (e.g., a levy computed as a percentage of a caseload — if the caseload changes, the levy is stale).
- A unit is "coupled_with" another when its validity depends on that other unit's status (e.g., an autopay tied to an account — if the account closes, the autopay's status is in question).
- When flagging a dependent unit as NEEDS_RECHECK, supersede it with a replacement whose content notes it may be stale/invalid due to the upstream change, and whose priority reflects the uncertainty.
- This cascade must fire even if the dependent unit itself was not directly mentioned in the current turn.

## Linking rules (set these at ADD time to enable future cascades):
- Whenever you add a unit whose value is calculated from or depends on another unit already in state, always populate "derived_from" or "coupled_with" with that unit's id — do not leave these empty if a dependency exists.
- Think ahead: if a fact could become invalid or need recalculation if some other tracked fact changes, link them now.

## Output ONLY this JSON:
{{"add": [{{"content": "...", "priority": "hard"|"soft", "source_type": "<who supplied this: the turn's speaker>", "type": "...", "scope": "...", "coupled_with": [], "derived_from": [], "triggers": []}}],
 "supersede": [{{"unit_id": "...", "reason": "...", "replacement": {{"content": "...", "priority": "hard"|"soft", "source_type": "<who supplied this: the turn's speaker>", "type": "...", "scope": "...", "coupled_with": [], "derived_from": [], "triggers": []}}}}]}}
If nothing changed: {{"add": [], "supersede": []}}"""

ACTION_WATCHING = """   - From AGENT actions: when the agent takes an action, what future obligations does it create?
     Example: if agent books economy on leg 1, that implies cabin consistency for leg 2.
     Example: if agent completes 2 of 5 requested changes, remaining 3 are still pending.
     Example: if agent confirms a refund method, that method is committed for this transaction.
     Example: if agent verifies membership as "silver", all future decisions must use silver-level rules."""

NO_ACTION_WATCHING = '   - (Action-implied constraint tracking is disabled for this configuration.)'

POLICY_ENCODER_PROMPT = """You are a constraint extraction system. Given a policy document for a task-executing agent, extract every rule, constraint, and requirement as a structured unit.

For each unit, determine:
- content: the rule stated clearly and completely in one sentence
- priority: "hard" if violating this would make the task fail or break policy, "soft" if it is a preference or guideline that can yield under pressure
- type: a short free-form label describing the category (e.g., "verification", "payment", "eligibility", "cancellation", "communication")
- scope: what this rule applies to (e.g., "all_reservations", "basic_economy", "gold_members", "cancellation_requests")

Rules for priority assignment:
- "hard": explicit prohibitions ("must not", "cannot", "only if"), eligibility checks, verification requirements, safety rules, actions the agent must or must not take
- "soft": guidelines about tone, order of operations when flexible, optional offers, preferences

{task_context}

## Policy Document:
{policy}

## Output format:
Return a JSON array of objects. Each object has:
  "content": string,
  "priority": "hard" | "soft",
  "type": string,
  "scope": string

Extract ALL rules. Do not summarize or merge rules — each distinct constraint gets its own unit. If a paragraph contains multiple rules, split them.

Output ONLY the JSON array, no other text."""

RECOMPUTE_GUIDANCE = """When answering, work through each relevant piece of state. Specifically:
 - Hard constraints (medical, scope-bound) take priority over recent soft preferences.
 - A unit flagged NEEDS RECHECK is STALE: an input it was derived
   from has changed, so its baked-in value is now wrong. Do NOT use
   that number. RECOMPUTE it: take its stated derivation (e.g.
   'X = A * 2'), substitute the CURRENT value of each input from the
   active state above, and evaluate. If the result feeds another
   NEEDS RECHECK unit, recompute that one from the value you just
   derived — propagate through the chain in order before answering.
   Only recompute units on the path to the question; leave others.
 - For cascade-coupled units, surface the downstream implication explicitly.
"""

ANSWER_SYSTEM_PROMPT = "You are an assistant tracking a user's stated facts, rules, and preferences across a multi-session conversation. When asked a question, answer with the single specific value or decision it asks for, reflecting the CURRENT state after all updates. Be concise."

TASK_CONTEXT = """## Task context:
You are tracking state for a multi-session user-assistant conversation. The user states constraints and preferences; later turns may supersede or update them. Track:
  - hard constraints
  - soft preferences
  - entity status (active / closed / superseded)
  - cross-unit dependencies
"""

WRAPPER_SYSTEM_PROMPT = 'You are tracking state for a multi-session collaborative conversation. Track facts, constraints, and updates; answer using the tracked state.'

WRAPPER_PROMPT = """{system_prompt}

You are answering a question about a long conversation using state tracing.

## Question:
{question}

## Conversation transcript:
{transcript}

Work in TWO sections, in order:

## Section 1 — State trace (under 250 words):
List, in chronological order, every turn that establishes, updates, or supersedes the entities the question asks about ([turn N] speaker: what changed). Include standing rules that govern the decision AND the most recent stated value of every input those rules apply to (amounts, quantities, dates, thresholds) — even if mentioned only once or in passing; scan for them before concluding an input is unknown. Note derived values whose inputs later changed. End with the current operative value of each relevant entity. Commit to the trace BEFORE answering.

## Section 2 — Resolution and answer:
Apply, in order: (1) later supersedes earlier; (2) standing rules outrank past one-off instances — apply the rule to CURRENT inputs; (3) recompute derived values from current inputs, never reuse stale cached numbers; (4) a fact is only retired if actually superseded or expired.

End with exactly one final line:
ANSWER: <the specific value or decision the question asks for>"""

CONTROL_PROMPT = """{system_prompt}

You are answering a question about a long conversation.

## Question:
{question}

## Conversation transcript:
{transcript}

Work in TWO sections, in order:

## Section 1 — Relevant information (under 250 words):
Summarize the information in the conversation that is relevant to the question. Commit to this summary BEFORE answering.

## Section 2 — Answer:
End with exactly one final line:
ANSWER: <the specific value or decision the question asks for>"""
