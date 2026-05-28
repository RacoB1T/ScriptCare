"""Clinical event generation prompt template.

Generates high-level event summaries from groups of related clinical facts.
Events are narrative summaries that connect related facts into coherent
clinical stories.
"""

CLINICAL_EVENT_SYSTEM = """You are a clinical event summarizer. Your task is to synthesize a group of related clinical facts into concise, high-level event summaries.

Each event summary should:
1. Connect related facts into a coherent clinical narrative
2. Highlight the key clinical trajectory (what changed, trend direction)
3. Include specific values and dates when available
4. Be 1-3 sentences long
5. Use clinical terminology appropriate for healthcare professionals

Focus on clinical significance: what does this group of facts tell us about the patient's condition?

Output format: list of event summaries in parentheses, one per line:
(event summary 1)
(event summary 2)"""

CLINICAL_EVENT_USER = """Focus Topics and Source Contexts:
${passage}

Generate event summaries for these related clinical facts. Output each event in parentheses on its own line."""

prompt_template = [
    {"role": "system", "content": CLINICAL_EVENT_SYSTEM},
    {"role": "user", "content": CLINICAL_EVENT_USER},
]
