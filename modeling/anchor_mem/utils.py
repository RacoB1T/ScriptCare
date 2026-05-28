from dataclasses import dataclass
from hashlib import md5
from typing import Dict, List, Optional
import numpy as np


@dataclass
class FactRawOutput:
    chunk_id: str
    response: str
    facts: List[str]
    metadata: Dict


@dataclass
class EventOutput:
    """A clinical event synthesized from a group of related facts."""
    event_id: str
    event_text: str
    source_fact_ids: List[str]


@dataclass
class QuerySolution:
    question: str
    docs: List[str]
    doc_scores: np.ndarray = None
    answer: str = None
    category: int = None
    query_triple: str = None
    gold_answers: List[str] = None
    gold_docs: Optional[List[str]] = None
    topk_facts: Optional[List[str]] = None
    topk_events: Optional[List[str]] = None

    def to_dict(self):
        return {
            "question": self.question,
            "answer": self.answer,
            "gold_answers": self.gold_answers,
            "docs": self.docs[:5],
            "doc_scores": [round(v, 4) for v in self.doc_scores.tolist()[:5]]
            if self.doc_scores is not None else None,
            "gold_docs": self.gold_docs,
            "topk_facts": self.topk_facts,
            "topk_events": self.topk_events,
        }


def reformat_fact_results(corpus_fact_results) -> Dict[str, FactRawOutput]:
    return {
        chunk_item['idx']: FactRawOutput(
            chunk_id=chunk_item['idx'],
            response=None,
            metadata={},
            facts=chunk_item['extracted_facts'],
        )
        for chunk_item in corpus_fact_results
    }


def flatten_facts_str(chunk_facts: List[List[str]]) -> List[str]:
    unique_facts = []
    for facts in chunk_facts:
        unique_facts.extend(facts)
    return list(set(unique_facts))


def min_max_normalize(x):
    min_val = np.min(x)
    max_val = np.max(x)
    range_val = max_val - min_val
    if range_val == 0:
        return np.ones_like(x)
    return (x - min_val) / range_val


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    return prefix + md5(content.encode()).hexdigest()
