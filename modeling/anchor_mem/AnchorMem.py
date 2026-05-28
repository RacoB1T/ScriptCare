"""ClinicalMemory — fact/event memory for the med multi-agent clinical reasoning system.

Implements the full AnchorMem pipeline adapted for clinical EHR data:
  1. Raw EHR → chunks → clinical facts (Fact Base)
  2. Fact association via SapBERT embedding similarity (anchor mechanism)
  3. Event abstraction via LLM (Event Base)
  4. Dual retrieval: query → Fact Base + Event Base

Also retains gold-example memory and chunk-level RAG for backward compatibility.
"""

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from .config import ClinicalMemoryConfig
from .embedding_store import EmbeddingStore
from .clinical_extraction import (
    ClinicalFactExtractor,
    extract_event_list,
    get_query_instruction,
)
from .llm_utils import fix_broken_generated_json
from .logging_utils import setup_logger
from .prompt_manager import PromptTemplateManager
from .utils import (
    EventOutput,
    FactRawOutput,
    QuerySolution,
    compute_mdhash_id,
    flatten_facts_str,
    min_max_normalize,
    reformat_fact_results,
)

import logging

logger = logging.getLogger(__name__)


class ClinicalMemory:
    """Fact/Event memory with dual retrieval for clinical reasoning.

    Builds a hierarchical memory from raw EHR:
      chunks → clinical facts → fact groups → clinical events

    At inference time, performs dual retrieval against both Fact Base
    and Event Base, returning fine-grained evidence and high-level
    clinical patterns for downstream agents (Forager, Verifier).
    """

    def __init__(
        self,
        llm_adapter=None,
        embedding_model=None,
        config: ClinicalMemoryConfig = None,
        save_dir: str = None,
    ):
        if config is None:
            self.config = ClinicalMemoryConfig()
        else:
            self.config = config

        if save_dir is not None:
            self.config.save_dir = save_dir

        if not os.path.exists(self.config.save_dir):
            os.makedirs(self.config.save_dir, exist_ok=True)

        self.logger = setup_logger(
            os.path.join(self.config.save_dir, "clinical_memory.log"))

        self.llm_model = llm_adapter
        self.embedding_model = embedding_model

        embed_label = self.config.embedding_model_name.replace("/", "_")
        self.working_dir = os.path.join(self.config.save_dir, embed_label)

        if not os.path.exists(self.working_dir):
            os.makedirs(self.working_dir, exist_ok=True)

        # ---- Embedding stores ----

        # Gold memory store (backward compat)
        self.gold_embedding_store = EmbeddingStore(
            self.embedding_model,
            os.path.join(self.working_dir, "gold_embeddings"),
            self.config.embedding_batch_size, 'gold')
        self.gold_id_to_metadata: Dict[str, dict] = {}

        # Chunk store (backward compat + fact pipeline)
        self.chunk_embedding_store = EmbeddingStore(
            self.embedding_model,
            os.path.join(self.working_dir, "chunk_embeddings"),
            self.config.embedding_batch_size, 'chunk')

        # Fact store (new)
        self.fact_embedding_store = EmbeddingStore(
            self.embedding_model,
            os.path.join(self.working_dir, "fact_embeddings"),
            self.config.embedding_batch_size, 'fact')

        # Event store (new)
        self.event_embedding_store = EmbeddingStore(
            self.embedding_model,
            os.path.join(self.working_dir, "event_embeddings"),
            self.config.embedding_batch_size, 'event')

        # ---- Fact extraction ----
        self.fact_extractor = None
        if llm_adapter is not None:
            self.fact_extractor = ClinicalFactExtractor(llm_model=llm_adapter)

        # ---- Prompt manager ----
        self.prompt_template_manager = PromptTemplateManager(
            role_mapping={"system": "system", "user": "user", "assistant": "assistant"})

        # ---- Mapping tables ----
        self.fact_to_chunk_ids: Dict[str, Set[str]] = defaultdict(set)
        self.fact_to_event_ids: Dict[str, Set[str]] = defaultdict(set)

        # ---- Cache paths ----
        llm_label = (self.config.llm_name or "default").replace("/", "_")
        self.fact_results_path = os.path.join(
            self.config.save_dir, f"fact_results_{llm_label}.json")

        # ---- Retrieval state ----
        self.ready_to_retrieve = False

        # ---- Cost tracking ----
        self.cost_stats = {
            'index': {'time': 0.0},
            'fact_extraction': {'prompt': 0, 'completion': 0, 'calls': 0, 'time': 0.0},
            'event_generation': {'prompt': 0, 'completion': 0, 'calls': 0, 'time': 0.0},
            'retrieval': {'calls': 0, 'time': 0.0},
        }
        self.start_time = time.time()

    # ================================================================
    # Gold memory indexing (backward compat — unchanged)
    # ================================================================

    def index_gold(self, gold_pairs: List[Dict]):
        """Index input-gold pairs for later retrieval.

        Args:
            gold_pairs: List of dicts with keys:
                input (str): EHR input text (used as retrieval key).
                gold (str): Gold standard output text (returned on match).
                patient_id (str): Optional patient identifier.
        """
        if not gold_pairs:
            self.logger.info("No gold pairs to index")
            return

        t0 = time.time()
        self.logger.info("Indexing %d gold pairs", len(gold_pairs))

        input_texts = [p['input'] for p in gold_pairs]
        self.gold_embedding_store.insert_strings(input_texts)

        self.gold_id_to_metadata = {}
        for pair in gold_pairs:
            gid = compute_mdhash_id(content=pair['input'], prefix="gold-")
            if gid not in self.gold_id_to_metadata:
                self.gold_id_to_metadata[gid] = {
                    "gold_text": pair['gold'],
                    "patient_id": pair.get('patient_id', ''),
                }

        self.cost_stats['index']['time'] += time.time() - t0
        self.logger.info("Gold indexing complete: %d unique inputs (%.1fs)",
                         len(self.gold_id_to_metadata), time.time() - t0)

    # ================================================================
    # Chunk-only indexing (RAG baseline backward compat)
    # ================================================================

    def index_chunks_only(self, docs: List[str]):
        """Index only chunk embeddings — fast path for RAG baselines.

        No LLM calls, no fact extraction. Embeds chunks into chunk_embedding_store
        and sets up for chunk-direct retrieval via retrieve().
        """
        t0 = time.time()
        self.logger.info("Indexing %d documents (chunks only)", len(docs))
        self.chunk_embedding_store.insert_strings(docs)
        self.cost_stats['index']['time'] += time.time() - t0
        self.logger.info("Chunks-only indexing complete (%.1fs)", time.time() - t0)

    # ================================================================
    # Full fact/event indexing (new — the core pipeline)
    # ================================================================

    def index(self, docs: List[str]):
        """Index documents through the full fact→event pipeline.

        1. Embed chunks into chunk_embedding_store
        2. Extract clinical facts from each chunk via LLM
        3. Embed facts into fact_embedding_store
        4. Associate related facts via embedding similarity (anchor mechanism)
        5. Abstract fact groups into clinical events via LLM
        6. Embed events into event_embedding_store
        """
        index_start_time = time.time()
        self.logger.info("Indexing %d documents (full fact/event pipeline)", len(docs))

        # Step 1: Embed chunks
        self.chunk_embedding_store.insert_strings(docs)
        chunk_to_rows = self.chunk_embedding_store.get_all_id_to_rows()

        # Step 2: Extract facts (with cache)
        fact_results_payload, chunk_keys_to_process = self._load_existing_fact_results(
            list(chunk_to_rows.keys()))
        all_fact_info = fact_results_payload["docs"]
        cached_event_results = fact_results_payload.get("events", [])

        if chunk_keys_to_process and self.fact_extractor is not None:
            new_fact_rows = {k: chunk_to_rows[k] for k in chunk_keys_to_process}
            t0 = time.time()
            new_fact_results = self.fact_extractor.batch_extract_facts(new_fact_rows)
            self.cost_stats['fact_extraction']['time'] += time.time() - t0
            self.cost_stats['fact_extraction']['calls'] += len(new_fact_rows)

            for item in new_fact_results.values():
                if hasattr(item, 'metadata'):
                    self.cost_stats['fact_extraction']['prompt'] += \
                        item.metadata.get('prompt_tokens', 0)
                    self.cost_stats['fact_extraction']['completion'] += \
                        item.metadata.get('completion_tokens', 0)

            self._merge_fact_results(all_fact_info, new_fact_rows, new_fact_results)

        fact_results_dict = reformat_fact_results(all_fact_info)

        if len(chunk_to_rows) != len(fact_results_dict):
            self.logger.warning(
                "chunk count (%d) != fact result count (%d) — some chunks may have no facts",
                len(chunk_to_rows), len(fact_results_dict))

        # Step 3: Embed facts
        chunk_ids = list(chunk_to_rows.keys())
        chunk_facts = [
            [f for f in fact_results_dict.get(cid, FactRawOutput(cid, "", [], {})).facts]
            for cid in chunk_ids
        ]
        facts = flatten_facts_str(chunk_facts)

        self.logger.info("Encoding %d facts", len(facts))
        if facts:
            self.fact_embedding_store.insert_strings(facts)

        # Step 4: Build fact→chunk mappings
        self.logger.info("Constructing fact-to-chunk mappings")
        self.fact_to_chunk_ids = defaultdict(set)
        all_facts_str = []
        all_chunk_ids = []

        for chunk_id, facts_in_chunk in zip(chunk_ids, chunk_facts):
            for fact_str in facts_in_chunk:
                fact_id = self.fact_embedding_store.text_to_hash_id.get(fact_str, "")
                if fact_id:
                    self.fact_to_chunk_ids[fact_id].add(chunk_id)
                    all_facts_str.append(fact_str)
                    all_chunk_ids.append(chunk_id)

        # Step 5: Generate fact groups (anchor mechanism)
        if all_facts_str:
            llm_contexts = self._generate_fact_groups(all_facts_str, all_chunk_ids)

            # Step 6: Generate events
            if cached_event_results:
                self._load_cached_events(cached_event_results)
                self.logger.info("Loaded %d cached events", len(cached_event_results))
                event_results = cached_event_results
            else:
                t0 = time.time()
                event_results = self._generate_and_map_events(llm_contexts)
                self.cost_stats['event_generation']['time'] += time.time() - t0

            # Attach events to fact results for caching
            self._attach_events_to_fact_results(all_fact_info, event_results)
        else:
            event_results = []

        # Save cache
        if self.config.save_fact_results:
            self._save_fact_results(all_fact_info, event_results)

        self.cost_stats['index']['time'] += time.time() - index_start_time
        self.logger.info(
            "Full indexing complete: %d chunks, %d facts, %d events (%.1fs)",
            len(chunk_to_rows), len(facts), len(event_results),
            time.time() - index_start_time)

    # ================================================================
    # Fact association — anchor mechanism
    # ================================================================

    def _generate_fact_groups(
        self, all_facts_str: List[str], all_chunk_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Group related facts via embedding similarity with anchor mechanism.

        For each fact, finds top-K most similar facts from different chunks,
        then deduplicates groups to ensure diversity.

        Returns list of context dicts: {"main_fact": {...}, "supporting_facts": [...]}
        """
        sim_threshold = self.config.fact_sim_threshold
        related_fact_top_k = self.config.related_fact_top_k
        min_diff_threshold = 3

        total_facts = len(all_facts_str)
        if total_facts < 2:
            self.logger.info("Too few facts (%d) for grouping, skipping", total_facts)
            return []

        self.logger.info("Encoding %d facts for similarity matrix", total_facts)
        embeddings = self.embedding_model.batch_encode(
            all_facts_str, norm=True, show_progress_bar=True)

        # Cosine similarity via dot product of L2-normalized embeddings
        self.logger.info("Computing similarity matrix (%d x %d)", total_facts, total_facts)
        cos_sim_matrix = np.dot(embeddings, embeddings.T)
        np.fill_diagonal(cos_sim_matrix, 0)

        # Phase 1: Build raw fact groups
        self.logger.info(
            "Phase 1: Building fact groups (threshold=%.2f, top_k=%d)",
            sim_threshold, related_fact_top_k)
        raw_fact_groups = []

        for i in tqdm(range(total_facts), desc="Building fact groups", mininterval=1.0):
            candidate_indices = np.where(cos_sim_matrix[i] > sim_threshold)[0]
            if len(candidate_indices) == 0:
                continue

            candidate_scores = cos_sim_matrix[i][candidate_indices]
            sorted_order = np.argsort(candidate_scores)[::-1]
            sorted_indices = candidate_indices[sorted_order]
            sorted_scores = candidate_scores[sorted_order]

            valid_matches = []
            seen_chunks = {all_chunk_ids[i]}
            group_score_sum = 0.0

            for rank, match_idx in enumerate(sorted_indices):
                match_chunk = all_chunk_ids[match_idx]
                if match_chunk in seen_chunks:
                    continue
                valid_matches.append(match_idx)
                seen_chunks.add(match_chunk)
                group_score_sum += float(sorted_scores[rank])
                if len(valid_matches) >= related_fact_top_k:
                    break

            if valid_matches:
                raw_fact_groups.append({
                    "query_idx": i,
                    "match_indices": valid_matches,
                    "score_sum": group_score_sum,
                    "total_items": 1 + len(valid_matches),
                })

        raw_fact_groups.sort(
            key=lambda x: (x['total_items'], x['score_sum']), reverse=True)

        # Phase 2: Inter-group deduplication
        self.logger.info("Phase 2: Inter-group deduplication")
        final_groups = []

        for group in tqdm(raw_fact_groups, desc="Deduplicating groups"):
            current_ids = {group['query_idx']} | set(group['match_indices'])
            is_redundant = False

            for kept_group in final_groups:
                kept_ids = {kept_group['query_idx']} | set(kept_group['match_indices'])
                diff_ids = current_ids - kept_ids
                if len(diff_ids) < min_diff_threshold:
                    is_redundant = True
                    break

            if not is_redundant:
                final_groups.append(group)

        self.logger.info(
            "Reduced from %d to %d unique fact groups", len(raw_fact_groups), len(final_groups))

        # Build LLM contexts
        llm_contexts = []
        for group in final_groups:
            query_idx = group['query_idx']
            matches = group['match_indices']

            context_pack = {
                "main_fact": {
                    "text": all_facts_str[query_idx],
                    "chunk_id": all_chunk_ids[query_idx],
                },
                "supporting_facts": [],
            }

            for m_idx in matches:
                context_pack["supporting_facts"].append({
                    "text": all_facts_str[m_idx],
                    "chunk_id": all_chunk_ids[m_idx],
                    "score": float(cos_sim_matrix[query_idx][m_idx]),
                })

            llm_contexts.append(context_pack)

        return llm_contexts

    # ================================================================
    # Event abstraction
    # ================================================================

    def _generate_and_map_events(
        self, llm_contexts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """For each fact group, prompt LLM to synthesize a clinical event narrative."""
        tasks = []
        self.fact_to_event_ids = defaultdict(set)

        for idx, context in enumerate(llm_contexts):
            main_text = context["main_fact"]["text"]
            supporting_blocks = []
            related_fact_texts = [main_text]

            for sup in context["supporting_facts"]:
                s_text = sup["text"]
                related_fact_texts.append(s_text)
                chunk_id = sup["chunk_id"]
                chunk_content = self.chunk_embedding_store.get_row(chunk_id)["content"]
                supporting_blocks.append(
                    f"[Topic]: {s_text}\n[Source]: {chunk_content}")

            all_related_fact_texts = "\n- ".join(related_fact_texts)
            full_prompt = (
                f"Focus Topics:\n- {all_related_fact_texts}\n"
                + "Source Contexts:\n" + "\n---\n".join(supporting_blocks)
            )

            related_fact_ids = [
                compute_mdhash_id(content=ft, prefix="fact-")
                for ft in related_fact_texts
            ]

            tasks.append({
                "id": idx,
                "prompt": full_prompt,
                "fact_ids": related_fact_ids,
            })

        return self._batch_process_events(tasks)

    def _llm_event_worker(
        self, task_id: int, prompt: str, related_fact_ids: List[str]
    ) -> Dict[str, Any]:
        """Single event generation worker (runs in thread pool)."""
        try:
            input_message = self.prompt_template_manager.render(
                name='event', passage=prompt)
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=input_message)

            if metadata.get('finish_reason') == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response

            extracted_events = extract_event_list(real_response)

            return {
                "status": "success",
                "task_id": task_id,
                "events": extracted_events,
                "related_fact_ids": related_fact_ids,
                "metadata": metadata,
                "cache_hit": cache_hit,
            }
        except Exception as e:
            return {
                "status": "error",
                "task_id": task_id,
                "error": str(e),
                "related_fact_ids": related_fact_ids,
            }

    def _batch_process_events(
        self, tasks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Process all event generation tasks in parallel."""
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0
        all_event_results = []

        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = {
                executor.submit(
                    self._llm_event_worker,
                    task['id'], task['prompt'], task['fact_ids']): task
                for task in tasks
            }

            pbar = tqdm(
                as_completed(futures), total=len(futures),
                desc="Generating clinical events")

            for future in pbar:
                result = future.result()
                if result["status"] == "error":
                    self.logger.warning(
                        "Event generation failed for task %s: %s",
                        result.get("task_id"), result.get("error"))
                    continue

                events = result["events"]
                fact_ids = result["related_fact_ids"]

                for event_content in events:
                    event_text = (
                        event_content if isinstance(event_content, str)
                        else str(event_content))
                    event_id = compute_mdhash_id(
                        content=event_text, prefix="event-")

                    for f_id in fact_ids:
                        self.fact_to_event_ids[f_id].add(event_id)

                    all_event_results.append({
                        "idx": event_id,
                        "event": event_text,
                        "source_facts": fact_ids,
                    })

                meta = result.get("metadata", {})
                total_prompt_tokens += meta.get('prompt_tokens', 0)
                total_completion_tokens += meta.get('completion_tokens', 0)
                if result.get("cache_hit"):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'tk_in': total_prompt_tokens,
                    'tk_out': total_completion_tokens,
                    'hits': num_cache_hit,
                })

        self.cost_stats['event_generation']['prompt'] = total_prompt_tokens
        self.cost_stats['event_generation']['completion'] = total_completion_tokens
        self.cost_stats['event_generation']['calls'] = len(tasks)

        # Embed all generated events
        event_texts = [item['event'] for item in all_event_results]
        if event_texts:
            self.event_embedding_store.insert_strings(event_texts)

        return all_event_results

    # ================================================================
    # Cache helpers
    # ================================================================

    def _load_existing_fact_results(
        self, chunk_keys: List[str]
    ) -> Tuple[Dict, Set[str]]:
        """Load cached fact extraction results, returning uncached chunk keys."""
        chunk_keys_to_save = set()
        fact_results_payload = {"docs": [], "events": []}

        if self.config.force_fact_extraction_from_scratch:
            return fact_results_payload, set(chunk_keys)

        if not os.path.isfile(self.fact_results_path):
            return fact_results_payload, set(chunk_keys)

        with open(self.fact_results_path, "r", encoding="utf-8") as f:
            loaded_results = json.load(f)

        fact_docs = loaded_results.get("docs", [])
        normalized_fact_docs = []
        for fact_info in fact_docs:
            normalized_fact_docs.append({
                "idx": fact_info.get("idx", compute_mdhash_id(
                    fact_info.get("passage", ""), "chunk-")),
                "passage": fact_info.get("passage", ""),
                "extracted_facts": fact_info.get(
                    "extracted_facts",
                    fact_info.get("extracted_entities", [])),
                "extracted_events": fact_info.get(
                    "extracted_events",
                    fact_info.get("extracted_triples", [])),
            })

        event_results = loaded_results.get("events", [])
        fact_results_payload = {"docs": normalized_fact_docs, "events": event_results}

        existing_fact_keys = {info["idx"] for info in normalized_fact_docs}
        chunk_keys_to_save = {
            k for k in chunk_keys if k not in existing_fact_keys}

        self.logger.info(
            "Loaded %d cached fact results, %d new chunks to process",
            len(normalized_fact_docs), len(chunk_keys_to_save))

        return fact_results_payload, chunk_keys_to_save

    def _merge_fact_results(
        self,
        all_fact_info: List[dict],
        chunks_to_save: Dict[str, dict],
        fact_results_dict: Dict[str, FactRawOutput],
    ) -> None:
        """Merge newly extracted facts into the full results list."""
        for chunk_key, row in chunks_to_save.items():
            passage = row.get("content", "")
            try:
                chunk_fact_info = {
                    "idx": chunk_key,
                    "passage": passage,
                    "extracted_facts": fact_results_dict[chunk_key].facts,
                    "extracted_events": [],
                }
            except Exception:
                self.logger.exception("Error processing chunk %s", chunk_key)
                chunk_fact_info = {
                    "idx": chunk_key,
                    "passage": passage,
                    "extracted_facts": [],
                    "extracted_events": [],
                }
            all_fact_info.append(chunk_fact_info)

    def _attach_events_to_fact_results(
        self, all_fact_info: List[dict], event_results: List[dict]
    ) -> None:
        """Link generated events back to their source chunks in fact info."""
        fact_info_by_chunk_id = {item["idx"]: item for item in all_fact_info}

        for item in all_fact_info:
            item.setdefault("extracted_events", [])

        for event_item in event_results:
            event_text = event_item["event"]
            for fact_id in event_item.get("source_facts", []):
                for chunk_id in self.fact_to_chunk_ids.get(fact_id, set()):
                    chunk_result = fact_info_by_chunk_id.get(chunk_id)
                    if chunk_result is None:
                        continue
                    if event_text not in chunk_result["extracted_events"]:
                        chunk_result["extracted_events"].append(event_text)

    def _save_fact_results(
        self, all_fact_info: List[dict], event_results: List[dict]
    ) -> None:
        """Persist fact extraction and event results to JSON cache."""
        fact_result_dict = {"docs": all_fact_info, "events": event_results}
        with open(self.fact_results_path, "w", encoding="utf-8") as f:
            json.dump(fact_result_dict, f, indent=2, ensure_ascii=False)
        self.logger.info("Fact results saved to %s", self.fact_results_path)

    def _load_cached_events(self, cached_event_results: List[dict]) -> None:
        """Restore fact→event mappings from cached event results."""
        self.fact_to_event_ids = defaultdict(set)
        for item in cached_event_results:
            event_id = item.get("idx", "")
            for fact_id in item.get("source_facts", []):
                self.fact_to_event_ids[fact_id].add(event_id)
        event_texts = [item["event"] for item in cached_event_results]
        if event_texts:
            self.event_embedding_store.insert_strings(event_texts)

    # ================================================================
    # Retrieval
    # ================================================================

    def prepare_retrieval_objects(self):
        """Load all embeddings into memory for fast dot-product retrieval."""
        self.logger.info("Preparing retrieval objects")

        # Gold embeddings
        self.gold_node_keys = list(self.gold_embedding_store.get_all_ids())
        self.gold_embeddings = np.array(
            self.gold_embedding_store.get_embeddings(self.gold_node_keys)
        ) if self.gold_node_keys else np.array([])
        if len(self.gold_embeddings) > 0:
            norms = np.linalg.norm(self.gold_embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self.gold_embeddings = self.gold_embeddings / norms

        # Chunk embeddings (RAG compat)
        self.passage_node_keys = list(self.chunk_embedding_store.get_all_ids())
        self.passage_embeddings = np.array(
            self.chunk_embedding_store.get_embeddings(self.passage_node_keys)
        ) if self.passage_node_keys else np.array([])

        # Fact embeddings (new)
        self.fact_node_keys = list(self.fact_embedding_store.get_all_ids())
        self.fact_embeddings = np.array(
            self.fact_embedding_store.get_embeddings(self.fact_node_keys)
        ) if self.fact_node_keys else np.array([])

        # Event embeddings (new)
        self.event_node_keys = list(self.event_embedding_store.get_all_ids())
        self.event_embeddings = np.array(
            self.event_embedding_store.get_embeddings(self.event_node_keys)
        ) if self.event_node_keys else np.array([])

        self.ready_to_retrieve = True
        self.logger.info(
            "Retrieval ready: %d gold, %d chunks, %d facts, %d events",
            len(self.gold_node_keys), len(self.passage_node_keys),
            len(self.fact_node_keys), len(self.event_node_keys))

    # ---- Gold retrieval (backward compat — unchanged) ----

    def retrieve_gold(
        self, queries: List[str], top_k: int = None
    ) -> List[QuerySolution]:
        """Retrieve relevant gold examples for each query."""
        if top_k is None:
            top_k = self.config.gold_top_k

        if not self.ready_to_retrieve:
            self.prepare_retrieval_objects()

        results = []
        for query in tqdm(queries, desc="Retrieving gold examples", total=len(queries)):
            query_emb = self.embedding_model.batch_encode(
                [query],
                instruction=get_query_instruction('query_to_passage'),
                norm=True)

            if len(self.gold_embeddings) == 0:
                results.append(QuerySolution(question=query, docs=[], gold_docs=[]))
                continue

            scores = np.dot(self.gold_embeddings, query_emb.T)
            scores = np.squeeze(scores) if scores.ndim == 2 else scores

            n = min(top_k, len(scores))
            if n == 0:
                results.append(QuerySolution(question=query, docs=[], gold_docs=[]))
                continue

            top_indices = np.argsort(scores)[-n:][::-1]
            threshold = self.config.gold_score_threshold
            gold_docs = []
            seen = set()
            for idx in top_indices:
                score = float(scores[idx])
                if score < threshold:
                    continue
                gid = self.gold_node_keys[idx]
                meta = self.gold_id_to_metadata.get(gid, {})
                gold_text = meta.get("gold_text", "")
                if gold_text and gold_text not in seen:
                    seen.add(gold_text)
                    gold_docs.append(gold_text)

            results.append(QuerySolution(
                question=query, docs=[], gold_docs=gold_docs[:top_k]))

        return results

    # ---- Dual retrieval (new — fact + event) ----

    def retrieve(
        self, queries: List[str], top_k: int = None
    ) -> List[QuerySolution]:
        """Dual retrieval: query → Fact Base + Event Base.

        If facts/events are available, performs dual retrieval returning
        fine-grained facts and high-level events with their source chunks.
        Falls back to chunk-direct retrieval if facts are not indexed.
        """
        if not self.ready_to_retrieve:
            self.prepare_retrieval_objects()

        if top_k is None:
            top_k = self.config.linking_top_k

        # Use dual retrieval if facts are available
        if len(self.fact_node_keys) > 0:
            return self._retrieve_dual(queries, top_k)

        # Fallback: chunk-direct retrieval (RAG compat)
        if len(self.passage_node_keys) > 0:
            return self._retrieve_chunks_direct(queries, top_k)

        return [QuerySolution(question=q, docs=[]) for q in queries]

    def _retrieve_dual(
        self, queries: List[str], top_k: int
    ) -> List[QuerySolution]:
        """Dual retrieval against Fact Base and Event Base."""
        retrieval_results = []

        for query in tqdm(queries, desc="Dual retrieval", total=len(queries)):
            query_fact_scores, query_event_scores = self._get_query_scores(query)
            _, top_k_facts, _, top_k_events = self._rerank_facts(
                query_fact_scores, query_event_scores, top_k)

            # Map facts back to source chunks
            top_k_fact_ids = [
                compute_mdhash_id(content=f, prefix="fact-")
                for f in top_k_facts
            ]
            initial_chunk_ids = set()
            for fact_id in top_k_fact_ids:
                initial_chunk_ids.update(
                    self.fact_to_chunk_ids.get(fact_id, set()))

            context_chunks = []
            for chunk_id in initial_chunk_ids:
                row = self.chunk_embedding_store.get_row(chunk_id)
                if row:
                    context_chunks.append(row['content'])

            # Add events as high-level context
            for event_text in top_k_events:
                context_chunks.append(event_text)

            retrieval_results.append(QuerySolution(
                question=query,
                docs=context_chunks,
                topk_facts=top_k_facts,
                topk_events=top_k_events,
            ))

        return retrieval_results

    def _get_query_scores(
        self, query: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute normalized similarity scores between query and fact/event embeddings."""
        query_embedding = self.embedding_model.batch_encode(
            [query],
            instruction=get_query_instruction('query_to_atomic'),
            norm=True)

        if len(self.fact_embeddings) == 0:
            return np.array([]), np.array([])

        query_fact_scores = np.dot(self.fact_embeddings, query_embedding.T)
        query_fact_scores = np.squeeze(
            query_fact_scores) if query_fact_scores.ndim == 2 else query_fact_scores
        query_fact_scores = min_max_normalize(query_fact_scores)

        if len(self.event_embeddings) == 0:
            query_event_scores = np.array([])
        else:
            query_event_scores = np.dot(self.event_embeddings, query_embedding.T)
            query_event_scores = np.squeeze(
                query_event_scores) if query_event_scores.ndim == 2 else query_event_scores
            query_event_scores = min_max_normalize(query_event_scores)

        return query_fact_scores, query_event_scores

    def _rerank_facts(
        self,
        query_fact_scores: np.ndarray,
        query_event_scores: np.ndarray,
        top_k: int,
    ) -> Tuple[List[int], List[str], dict, List[str]]:
        """Select top-K facts and top-K events from similarity scores."""
        if len(query_fact_scores) == 0 or len(self.fact_node_keys) == 0:
            return [], [], {'facts_before_rerank': [], 'facts_after_rerank': []}, []

        # Top-K facts
        if len(query_fact_scores) <= top_k:
            candidate_fact_indices = np.argsort(query_fact_scores)[::-1].tolist()
        else:
            candidate_fact_indices = np.argsort(
                query_fact_scores)[-top_k:][::-1].tolist()

        # Top-K events
        if len(query_event_scores) == 0 or len(self.event_node_keys) == 0:
            candidate_event_indices = []
        elif len(query_event_scores) <= top_k:
            candidate_event_indices = np.argsort(query_event_scores)[::-1].tolist()
        else:
            candidate_event_indices = np.argsort(
                query_event_scores)[-top_k:][::-1].tolist()

        # Resolve fact IDs to text
        real_candidate_fact_ids = [
            self.fact_node_keys[idx] for idx in candidate_fact_indices]
        fact_row_dict = self.fact_embedding_store.get_rows(real_candidate_fact_ids)
        candidate_facts = [
            fact_row_dict[fid]['content'] for fid in real_candidate_fact_ids
            if fid in fact_row_dict]

        # Resolve event IDs to text
        real_candidate_event_ids = [
            self.event_node_keys[idx] for idx in candidate_event_indices]
        event_row_dict = self.event_embedding_store.get_rows(real_candidate_event_ids)
        candidate_events = [
            event_row_dict[eid]['content'] for eid in real_candidate_event_ids
            if eid in event_row_dict]

        rerank_log = {
            'facts_before_rerank': candidate_facts,
            'facts_after_rerank': candidate_facts,
        }

        return candidate_fact_indices, candidate_facts, rerank_log, candidate_events

    # ---- Chunk-direct retrieval (backward compat) ----

    def _retrieve_chunks_direct(
        self, queries: List[str], top_k: int = None
    ) -> List[QuerySolution]:
        """Retrieve chunks by direct embedding similarity (RAG baseline)."""
        if top_k is None:
            top_k = getattr(self.config, 'linking_top_k', 5)

        results = []
        for query in queries:
            query_emb = self.embedding_model.batch_encode(
                [query],
                instruction=get_query_instruction('query_to_passage'),
                norm=True)

            if len(self.passage_embeddings) == 0:
                results.append(QuerySolution(question=query, docs=[]))
                continue

            scores = np.dot(self.passage_embeddings, query_emb.T)
            scores = np.squeeze(scores) if scores.ndim == 2 else scores

            n = min(top_k, len(scores))
            if n == 0:
                results.append(QuerySolution(question=query, docs=[]))
                continue

            top_indices = np.argsort(scores)[-n:][::-1]
            context = []
            for idx in top_indices:
                chunk_id = self.passage_node_keys[idx]
                row = self.chunk_embedding_store.get_row(chunk_id)
                if row:
                    context.append(row['content'])

            results.append(QuerySolution(question=query, docs=context))

        return results

    # ================================================================
    # Persistence
    # ================================================================

    def save_cost_summary(self, filename: str = "cost_summary.json"):
        total_time = time.time() - self.start_time

        output = {
            "stages": self.cost_stats,
            "total": {
                "time_seconds": total_time,
                "gold_pairs_indexed": len(self.gold_id_to_metadata),
                "chunks_indexed": len(self.chunk_embedding_store.get_all_ids()),
                "facts_indexed": len(self.fact_embedding_store.get_all_ids()),
                "events_indexed": len(self.event_embedding_store.get_all_ids()),
            },
            "meta": {
                "embedding_model": self.config.embedding_model_name,
                "dataset": self.config.dataset,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
        }
        path = os.path.join(self.config.save_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=4, ensure_ascii=False)
        self.logger.info("Cost summary saved to %s", path)
