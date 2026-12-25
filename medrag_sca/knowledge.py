from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from .config import Config, DEFAULT_GUIDELINES_PATH, normalize_modality

try:
    import faiss
except ImportError:
    faiss = None

try:
    import torch
except ImportError:
    torch = None

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    AutoModel = None
    AutoTokenizer = None


VALID_SOURCES = ("ACR", "NIH", "MedlinePlus")
SOURCE_TO_LEVEL = {"ACR": "high", "NIH": "medium", "MedlinePlus": "low"}
SOURCE_PRIORITY = {"ACR": 3, "NIH": 2, "MedlinePlus": 1}


@dataclass(frozen=True)
class GuidelineDocument:

    id: str
    text: str
    modality: str
    anatomy: str
    pathology: str
    source: str

    def __post_init__(self) -> None:
        if self.source not in SOURCE_TO_LEVEL:
            raise ValueError(f"Invalid source '{self.source}'. Expected one of {VALID_SOURCES}.")

    @property
    def evidence_level(self) -> str:
        return SOURCE_TO_LEVEL[self.source]

    @property
    def priority(self) -> int:
        return SOURCE_PRIORITY[self.source]


@dataclass(frozen=True)
class RetrievedDocument:

    document: GuidelineDocument
    score: float
    rank: int


class TextEncoder(Protocol):

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        ...


class HashingTFIDFEncoder:

    def __init__(self, dim: int = 384) -> None:
        self.dim = int(dim)
        self._idf: Dict[str, float] = {}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def fit(self, corpus: Sequence[str]) -> "HashingTFIDFEncoder":
        n_docs = max(1, len(corpus))
        df: Dict[str, int] = {}
        for doc in corpus:
            for tok in set(self._tokenize(doc)):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {
            tok: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0 for tok, count in df.items()
        }
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = self._tokenize(text)
            if not tokens:
                continue
            tf: Dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            for tok, count in tf.items():
                weight = (1.0 + math.log(count)) * self._idf.get(tok, 1.0)
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 17) & 1) == 0 else -1.0
                vecs[row_idx, bucket] += float(sign * weight)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (vecs / norms).astype(np.float32)


class BioBERTEncoder:

    def __init__(
        self,
        model_name: str = "dmis-lab/biobert-base-cased-v1.1",
        device: str = "cpu",
        use_pretrained: bool = True,
        fallback_dim: int = 384,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._tokenizer = None
        self._model = None
        self._fallback = HashingTFIDFEncoder(dim=fallback_dim)
        self.backend = "hashing_tfidf"

        if use_pretrained and AutoTokenizer is not None and AutoModel is not None and torch is not None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._model = AutoModel.from_pretrained(model_name).to(device)
                self._model.eval()
                self.backend = "biobert"
            except Exception:
                self._tokenizer = None
                self._model = None
                self.backend = "hashing_tfidf"

    def fit_fallback(self, corpus: Sequence[str]) -> None:
        if self.backend == "hashing_tfidf":
            self._fallback.fit(corpus)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self.backend == "biobert" and self._model is not None and self._tokenizer is not None and torch is not None:
            with torch.no_grad():
                batch = self._tokenizer(
                    list(texts),
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self._model(**batch)
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                return pooled.detach().cpu().numpy().astype(np.float32)
        return self._fallback.encode(texts)


class ProtocolKnowledgeBase:

    def __init__(
        self,
        documents: Sequence[GuidelineDocument],
        encoder: Optional[TextEncoder] = None,
        config: Optional[Config] = None,
    ) -> None:
        self.config = config or Config()
        self.documents: List[GuidelineDocument] = list(documents)
        if encoder is None:
            enc = BioBERTEncoder(
                model_name=self.config.biobert_model,
                device=self.config.device,
                use_pretrained=self.config.use_pretrained_encoders,
            )
            enc.fit_fallback([d.text for d in self.documents])
            self.encoder: TextEncoder = enc
        else:
            self.encoder = encoder

        self._embeddings: np.ndarray = (
            self.encoder.encode([d.text for d in self.documents])
            if self.documents
            else np.zeros((0, 1), dtype=np.float32)
        )
        self.uses_faiss: bool = faiss is not None

    @classmethod
    def from_jsonl(
        cls,
        path: Union[str, Path] = DEFAULT_GUIDELINES_PATH,
        encoder: Optional[TextEncoder] = None,
        config: Optional[Config] = None,
    ) -> "ProtocolKnowledgeBase":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Guidelines file not found: {p}")
        docs: List[GuidelineDocument] = []
        with p.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                docs.append(
                    GuidelineDocument(
                        id=str(row["id"]),
                        text=str(row["text"]),
                        modality=normalize_modality(str(row["modality"])),
                        anatomy=str(row.get("anatomy", "brain")).strip().lower(),
                        pathology=str(row.get("pathology", "general")).strip().lower(),
                        source=str(row["source"]).strip(),
                    )
                )
        return cls(docs, encoder=encoder, config=config)

    def stage1_filter(
        self,
        target_mod: str,
        pathology: str = "glioma",
        anatomy: str = "brain",
    ) -> List[int]:
        mod = normalize_modality(target_mod)
        path_norm = pathology.strip().lower()
        anat_norm = anatomy.strip().lower()

        exact_indices: List[int] = []
        fallback_indices: List[int] = []
        for idx, doc in enumerate(self.documents):
            if doc.modality != mod:
                continue
            if doc.anatomy not in (anat_norm, "any", "all"):
                continue
            if doc.pathology == path_norm:
                exact_indices.append(idx)
            elif doc.pathology in ("general", "any", "normal"):
                fallback_indices.append(idx)

        candidates = exact_indices if len(exact_indices) >= self.config.top_k else exact_indices + fallback_indices
        if not candidates:
            candidates = [idx for idx, doc in enumerate(self.documents) if doc.modality == mod]

        max_cands = max(self.config.top_k, int(self.config.stage1_max_candidates))
        if len(candidates) > max_cands:
            candidates.sort(key=lambda i: self.documents[i].priority, reverse=True)
            candidates = candidates[:max_cands]
        return candidates

    def _cosine_search(
        self,
        query_vec: np.ndarray,
        candidate_indices: Sequence[int],
        top_k: int,
    ) -> List[Tuple[int, float]]:
        if not candidate_indices:
            return []
        cand_mat = np.ascontiguousarray(self._embeddings[list(candidate_indices)], dtype=np.float32)
        q_vec = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        k = min(top_k, len(candidate_indices))

        if faiss is not None:
            index = faiss.IndexFlatIP(cand_mat.shape[1])
            index.add(cand_mat)
            scores, local_ids = index.search(q_vec, k)
            pairs = [
                (candidate_indices[int(local_idx)], float(score))
                for local_idx, score in zip(local_ids[0], scores[0])
                if int(local_idx) >= 0
            ]
        else:
            scores = (cand_mat @ q_vec.T).reshape(-1)
            order = np.argsort(-scores)
            pairs = [(candidate_indices[int(i)], float(scores[int(i)])) for i in order[:k]]

        pairs.sort(key=lambda item: (round(item[1], 6), self.documents[item[0]].priority), reverse=True)
        return pairs[:k]

    def retrieve(
        self,
        source_mod: str,
        target_mod: str,
        pathology: str = "glioma",
        top_k: Optional[int] = None,
        anatomy: str = "brain",
        query_text: Optional[str] = None,
    ) -> List[RetrievedDocument]:
        src = normalize_modality(source_mod)
        tgt = normalize_modality(target_mod)
        k = int(top_k if top_k is not None else self.config.top_k)

        candidate_indices = self.stage1_filter(target_mod=tgt, pathology=pathology, anatomy=anatomy)
        if not candidate_indices:
            return []

        if query_text is None:
            query_text = (
                f"Clinical MRI protocol guidelines for {tgt} {anatomy} MRI synthesis from {src} "
                f"in {pathology}: normal CSF WM GM relative signal intensity standards ACR NIH."
            )
        q_vec = self.encoder.encode([query_text])[0]
        ranked = self._cosine_search(q_vec, candidate_indices, top_k=k)
        return [
            RetrievedDocument(document=self.documents[doc_idx], score=score, rank=rank)
            for rank, (doc_idx, score) in enumerate(ranked, start=1)
        ]

    def __len__(self) -> int:
        return len(self.documents)

    def __iter__(self) -> Iterable[GuidelineDocument]:
        return iter(self.documents)
