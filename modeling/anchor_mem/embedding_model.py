"""Medical-domain embedding model using SapBERT.

Loads `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` (already cached at
/home/qluai/lzy/models/SapBERT-from-PubMedBERT-fulltext) and applies mean
pooling over last hidden states to produce 768-dim embeddings.

SapBERT is PubMedBERT fine-tuned on UMLS concepts — purpose-built for
clinical concept similarity.

Defaults to CPU to avoid competing with LLM inference for GPU memory.
"""

import logging
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)


class MedEmbeddingModel:
    """Mean-pooling embedding model backed by SapBERT."""

    def __init__(
        self,
        model_name: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        model_path: str = "/home/qluai/lzy/models/SapBERT-from-PubMedBERT-fulltext",
        batch_size: int = 64,
        device: Optional[str] = None,
    ):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.model_name = model_name
        self.batch_size = batch_size

        # Default to CPU — SapBERT is small enough, and GPU is usually
        # occupied by the LLM inference server.
        if device is None:
            self.device = "cpu"
        else:
            self.device = device

        logger.info("Loading SapBERT on %s", self.device)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModel.from_pretrained(model_path)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

    def batch_encode(
        self,
        texts: List[str],
        convert_to_tensor: bool = False,
        show_progress_bar: bool = False,
        norm: bool = False,
        instruction: Optional[str] = None,
    ) -> np.ndarray:
        if len(texts) == 0:
            result = np.array([], dtype=np.float32)
            if convert_to_tensor:
                import torch
                return torch.from_numpy(result)
            return result

        import torch
        from tqdm import tqdm

        all_embeddings = []
        total = len(texts)

        iterator = range(0, total, self.batch_size)
        if show_progress_bar:
            iterator = tqdm(
                iterator, desc="Encoding", total=(total + self.batch_size - 1) // self.batch_size
            )

        for start in iterator:
            batch_texts = texts[start:start + self.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=2048,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)
                # Mean pooling over last hidden state
                attention_mask = encoded["attention_mask"]
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                embeddings = torch.sum(
                    token_embeddings * input_mask_expanded, dim=1
                ) / torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)

                if norm:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                all_embeddings.append(embeddings.cpu().numpy())

        result = np.concatenate(all_embeddings, axis=0)

        if convert_to_tensor:
            import torch
            return torch.from_numpy(result)

        return result
