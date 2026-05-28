from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClinicalMemoryConfig:
    """Configuration for ClinicalMemory — gold example memory only."""

    # Core toggles
    enabled: bool = False
    enable_gold_memory: bool = False

    # Gold retrieval
    gold_top_k: int = 1
    gold_max_pairs: int =  800
    gold_score_threshold: float = 0.97  # cosine similarity, discard below this

    # Embedding
    embedding_model_name: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    embedding_batch_size: int = 128
    embedding_model_dtype: str = "auto"

    # LLM (kept for compat / future use)
    llm_name: str = ""
    llm_base_url: str = ""
    max_new_tokens: int = 4096
    temperature: float = 0.0

    # Storage
    save_dir: str = "./memory_outputs"
    force_index_from_scratch: bool = False

    # Fact/Event pipeline
    fact_sim_threshold: float = 0.90       # cosine similarity threshold for fact association
    related_fact_top_k: int = 3            # max related facts per group
    linking_top_k: int = 3                 # top-K facts/events at retrieval
    force_fact_extraction_from_scratch: bool = False
    save_fact_results: bool = True

    # Task
    dataset: str = "clinical"
    task: str = "ds"

    # Legacy compat
    azure_endpoint: Optional[str] = None
    azure_embedding_endpoint: Optional[str] = None
    response_format: dict = field(default_factory=lambda: {"type": "json_object"})
    max_retry_attempts: int = 5
