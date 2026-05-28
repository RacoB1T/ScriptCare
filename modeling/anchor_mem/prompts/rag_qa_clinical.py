"""Clinical RAG QA prompt template.

Uses retrieved clinical memories (chunks + events) to answer clinical questions.
"""

CLINICAL_QA_SYSTEM = """You are a clinical reasoning assistant. You are given retrieved clinical memories from a patient's Electronic Health Record, and a question about the patient.

Use the retrieved memories to answer the question. Be specific and cite evidence from the provided memories when possible. If the memories do not contain sufficient information, state that clearly."""

CLINICAL_QA_USER = """# Memories:
${prompt_user}

# Answer: """

prompt_template = [
    {"role": "system", "content": CLINICAL_QA_SYSTEM},
    {"role": "user", "content": CLINICAL_QA_USER},
]
