import numpy as np
import os
import tempfile
import threading
from typing import List
import logging
from copy import deepcopy
import pandas as pd

from .utils import compute_mdhash_id

logger = logging.getLogger(__name__)

# Per-file locks so multiple EmbeddingStore instances pointing to the
# same parquet file don't race on concurrent read-modify-write cycles.
_file_locks: dict = {}
_file_locks_lock = threading.Lock()


def _get_file_lock(path: str) -> threading.Lock:
    with _file_locks_lock:
        return _file_locks.setdefault(os.path.realpath(path), threading.Lock())


class EmbeddingStore:
    def __init__(self, embedding_model, db_filename, batch_size, namespace):
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.namespace = namespace

        if not os.path.exists(db_filename):
            logger.info(f"Creating working directory: {db_filename}")
            os.makedirs(db_filename, exist_ok=True)

        self.filename = os.path.join(
            db_filename, f"vdb_{self.namespace}.parquet"
        )
        self._file_lock = _get_file_lock(self.filename)
        self._load_data()

    def get_missing_string_hash_ids(self, texts: List[str]):
        nodes_dict = {}
        for text in texts:
            nodes_dict[compute_mdhash_id(text, prefix=self.namespace + "-")] = {
                'content': text}

        all_hash_ids = list(nodes_dict.keys())
        if not all_hash_ids:
            return {}

        existing = self.hash_id_to_row.keys()
        missing_ids = [h for h in all_hash_ids if h not in existing]
        texts_to_encode = [nodes_dict[h]["content"] for h in missing_ids]

        return {h: {"hash_id": h, "content": t}
                for h, t in zip(missing_ids, texts_to_encode)}

    def insert_strings(self, texts: List[str]):
        nodes_dict = {}
        for text in texts:
            nodes_dict[compute_mdhash_id(text, prefix=self.namespace + "-")] = {
                'content': text}

        all_hash_ids = list(nodes_dict.keys())
        if not all_hash_ids:
            return

        existing = self.hash_id_to_row.keys()
        missing_ids = [h for h in all_hash_ids if h not in existing]

        logger.info(
            f"Inserting {len(missing_ids)} new records, "
            f"{len(all_hash_ids) - len(missing_ids)} records already exist.")

        if not missing_ids:
            return {}

        texts_to_encode = [nodes_dict[h]["content"] for h in missing_ids]
        missing_embeddings = self.embedding_model.batch_encode(texts_to_encode)
        self._upsert(missing_ids, texts_to_encode, missing_embeddings)

    def _load_data(self):
        if os.path.exists(self.filename):
            try:
                df = pd.read_parquet(self.filename)
            except Exception:
                logger.warning(
                    "Corrupted parquet file %s, removing and starting fresh",
                    self.filename, exc_info=True,
                )
                os.unlink(self.filename)
            else:
                self.hash_ids = df["hash_id"].values.tolist()
                self.texts = df["content"].values.tolist()
                self.embeddings = df["embedding"].values.tolist()
                self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
                self.hash_id_to_row = {
                    h: {"hash_id": h, "content": t}
                    for h, t in zip(self.hash_ids, self.texts)
                }
                self.hash_id_to_text = {
                    h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
                self.text_to_hash_id = {
                    self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}
                assert len(self.hash_ids) == len(self.texts) == len(self.embeddings)
                logger.info(f"Loaded {len(self.hash_ids)} records from {self.filename}")
                return

        self.hash_ids, self.texts, self.embeddings = [], [], []
        self.hash_id_to_idx, self.hash_id_to_row = {}, {}
        self.text_to_hash_id = {}

    def _save_data(self):
        data_to_save = pd.DataFrame({
            "hash_id": self.hash_ids,
            "content": self.texts,
            "embedding": self.embeddings
        })
        tmp = tempfile.NamedTemporaryFile(
            delete=False,
            dir=os.path.dirname(self.filename),
            prefix=".tmp_",
            suffix=".parquet",
        )
        try:
            data_to_save.to_parquet(tmp.name, index=False)
            with self._file_lock:
                os.replace(tmp.name, self.filename)
        except Exception:
            os.unlink(tmp.name)
            raise
        self.hash_id_to_row = {
            h: {"hash_id": h, "content": t}
            for h, t in zip(self.hash_ids, self.texts)}
        self.hash_id_to_idx = {
            h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_text = {
            h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
        self.text_to_hash_id = {
            self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}
        logger.info(f"Saved {len(self.hash_ids)} records to {self.filename}")

    def _upsert(self, hash_ids, texts, embeddings):
        self.embeddings.extend(embeddings)
        self.hash_ids.extend(hash_ids)
        self.texts.extend(texts)
        logger.info("Saving new records.")
        self._save_data()

    def delete(self, hash_ids):
        indices = []
        for h in hash_ids:
            indices.append(self.hash_id_to_idx[h])
        sorted_indices = np.sort(indices)[::-1]
        for idx in sorted_indices:
            self.hash_ids.pop(idx)
            self.texts.pop(idx)
            self.embeddings.pop(idx)
        logger.info("Saving record after deletion.")
        self._save_data()

    def get_row(self, hash_id):
        return self.hash_id_to_row[hash_id]

    def get_hash_id(self, text):
        return self.text_to_hash_id[text]

    def get_rows(self, hash_ids):
        if not hash_ids:
            return {}
        return {id: self.hash_id_to_row[id] for id in hash_ids}

    def get_all_ids(self):
        return deepcopy(self.hash_ids)

    def get_all_id_to_rows(self):
        return deepcopy(self.hash_id_to_row)

    def get_all_texts(self):
        return set(row['content'] for row in self.hash_id_to_row.values())

    def get_embedding(self, hash_id, dtype=np.float32) -> np.ndarray:
        return self.embeddings[self.hash_id_to_idx[hash_id]].astype(dtype)

    def get_embeddings(self, hash_ids, dtype=np.float32) -> list:
        if not hash_ids:
            return []
        indices = np.array([self.hash_id_to_idx[h] for h in hash_ids],
                           dtype=np.intp)
        return np.array(self.embeddings, dtype=dtype)[indices]
