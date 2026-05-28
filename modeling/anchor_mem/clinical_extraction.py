"""Clinical fact and event extraction — adapted from AnchorMem.

Replaces AnchorMem's FactExtractor (which uses openai SDK) with extraction
based on MedLLMAdapter and clinical-specific prompts.
"""

import ast
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from .llm_utils import fix_broken_generated_json
from .utils import FactRawOutput
from .prompt_manager import PromptTemplateManager

import logging
logger = logging.getLogger(__name__)


# ---- Parsing helpers (from AnchorMem) ----


def extract_fact_list(llm_output: str) -> List[str]:
    """Parse LLM output into a list of fact strings."""
    if not llm_output:
        return []

    text = llm_output.strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```$", "", text, flags=re.MULTILINE)

    match = re.search(r"\[(.*)\]", text, re.DOTALL)
    list_content = match.group(1) if match else text

    try:
        candidate = f"[{list_content}]" if match else text
        data = json.loads(candidate)
        if _is_valid_str_list(data):
            return data
    except json.JSONDecodeError:
        pass

    try:
        candidate = f"[{list_content}]" if match else text
        data = ast.literal_eval(candidate)
        if _is_valid_str_list(data):
            return data
    except (ValueError, SyntaxError):
        pass

    return _fallback_regex_parsing(list_content)


def extract_event_list(llm_output: str) -> List[str]:
    """Parse LLM output into a list of event strings."""
    if not llm_output:
        return []

    text = llm_output.strip().replace("<|COMPLETE|>", "").strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```$", "", text, flags=re.MULTILINE)

    events = []
    for raw_event in re.findall(r"\((.*?)\)", text, re.DOTALL):
        event = raw_event.strip()
        if event:
            events.append(event)
    return events


def _is_valid_str_list(data) -> bool:
    return isinstance(data, list) and all(isinstance(i, str) for i in data)


def _fallback_regex_parsing(text_content: str) -> List[str]:
    results = []
    quoted_items = re.findall(r'(["\'])(.*?)\1', text_content, re.DOTALL)
    if quoted_items:
        for _, content in quoted_items:
            content = content.strip()
            if content:
                results.append(content)
        return results

    raw_items = text_content.split(',')
    for item in raw_items:
        clean_item = item.strip().strip('"\'')
        if clean_item:
            results.append(clean_item)
    return results


def get_query_instruction(linking_method: str) -> str:
    instructions = {
        'query_to_atomic':
            'Instruction: Given a question, represent this question for '
            'searching relevant clinical passages.',
        'query_to_passage':
            'Given a clinical question, retrieve relevant clinical documents '
            'that best answer the question.',
    }
    default = 'Given a clinical question, retrieve relevant documents.'
    return instructions.get(linking_method, default)


# ---- Clinical Fact Extractor ----


class ClinicalFactExtractor:
    """Extracts clinical facts from EHR text chunks using an LLM adapter."""

    def __init__(self, llm_model):
        self.prompt_template_manager = PromptTemplateManager(
            role_mapping={"system": "system", "user": "user"}
        )
        self.llm_model = llm_model

    def extract_facts(self, chunk_key: str, passage: str) -> FactRawOutput:
        messages = self.prompt_template_manager.render(
            name="fact", passage=passage)
        raw_response = ""
        metadata = {}
        try:
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages)
            metadata["cache_hit"] = cache_hit
            if metadata.get("finish_reason") == "length":
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            facts = extract_fact_list(real_response)
        except Exception as e:
            logger.warning("Fact extraction failed for %s: %s", chunk_key, e)
            metadata.update({"error": str(e)})
            return FactRawOutput(
                chunk_id=chunk_key, response=raw_response,
                facts=[], metadata=metadata)

        return FactRawOutput(
            chunk_id=chunk_key, response=raw_response,
            facts=facts, metadata=metadata)

    def batch_extract_facts(
        self, chunks: Dict[str, dict]
    ) -> Dict[str, FactRawOutput]:
        chunk_passages = {
            ck: ch["content"] for ck, ch in chunks.items()}

        max_workers = 16
        fact_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.extract_facts, ck, passage): ck
                for ck, passage in chunk_passages.items()
            }

            pbar = tqdm(as_completed(futures), total=len(futures),
                        desc="Fact Extraction")
            for future in pbar:
                result = future.result()
                fact_results_list.append(result)
                meta = result.metadata
                total_prompt_tokens += meta.get("prompt_tokens", 0)
                total_completion_tokens += meta.get("completion_tokens", 0)
                if meta.get("cache_hit"):
                    num_cache_hit += 1
                pbar.set_postfix({
                    "tk_in": total_prompt_tokens,
                    "tk_out": total_completion_tokens,
                    "hits": num_cache_hit,
                })

        return {res.chunk_id: res for res in fact_results_list}
