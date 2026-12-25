from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from .config import (
    Config,
    DEFAULT_LOOKUP_TABLE_PATH,
    MODALITY_DISPLAY_NAMES,
    NORMAL_TISSUES,
    normalize_modality,
)
from .knowledge import GuidelineDocument, RetrievedDocument, SOURCE_PRIORITY, SOURCE_TO_LEVEL

try:
    import spacy
except ImportError:
    spacy = None

try:
    import torch
except ImportError:
    torch = None


TISSUE_ALIASES: Dict[str, str] = {
    "csf": "CSF",
    "cerebrospinal fluid": "CSF",
    "ventricular fluid": "CSF",
    "ventricles": "CSF",
    "wm": "WM",
    "white matter": "WM",
    "gm": "GM",
    "gray matter": "GM",
    "grey matter": "GM",
    "cortex": "GM",
    "cortical gm": "GM",
}

QUALITATIVE_PHRASES_ORDERED: Tuple[str, ...] = (
    "isointense to mildly hyperintense",
    "markedly hyperintense",
    "strongly hyperintense",
    "moderately hyperintense",
    "mildly hyperintense",
    "slightly hyperintense",
    "variable hyperintense",
    "incompletely suppressed",
    "markedly hypointense",
    "moderately hypointense",
    "mildly hypointense",
    "slightly hypointense",
    "fluid-suppressed",
    "variable contrast",
    "very bright",
    "low signal",
    "hyperintense",
    "hypointense",
    "isointense",
    "suppressed",
    "nulled",
    "darker",
    "bright",
    "dark",
)


@dataclass(frozen=True)
class LookupEntry:

    id: int
    modality: str
    tissue_a: str
    tissue_b: str
    phrase: str
    tau_lo: float
    tau_hi: float
    edge_case: bool = False


@dataclass(frozen=True)
class ProtocolConstraint:

    tissue_a: str
    tissue_b: str
    tau_lo: float
    tau_hi: float
    level: str
    source: str
    statement: str
    modality: str = "t2w"

    def as_tuple(self) -> Tuple[str, str, float, float, str, str, str]:
        return (
            self.tissue_a,
            self.tissue_b,
            self.tau_lo,
            self.tau_hi,
            self.level,
            self.source,
            self.statement,
        )

    def prompt_text(self) -> str:
        mod_name = MODALITY_DISPLAY_NAMES.get(self.modality, self.modality)
        return (
            f"{mod_name} brain MRI: {self.tissue_a}/{self.tissue_b} intensity ratio "
            f"within [{self.tau_lo:.2f}, {self.tau_hi:.2f}] ({self.statement})"
        )


@dataclass
class ProtocolGraph:

    modality: str
    constraints: List[ProtocolConstraint] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.constraints)

    def __iter__(self):
        return iter(self.constraints)

    def normal_tissue_constraints(
        self, excluded_regions: Optional[Iterable[str]] = None
    ) -> List[ProtocolConstraint]:
        excluded = set(excluded_regions or ())
        return [
            c
            for c in self.constraints
            if c.tissue_a in NORMAL_TISSUES
            and c.tissue_b in NORMAL_TISSUES
            and c.tissue_a not in excluded
            and c.tissue_b not in excluded
        ]

    def get(self, tissue_a: str, tissue_b: str) -> Optional[ProtocolConstraint]:
        for c in self.constraints:
            if c.tissue_a == tissue_a and c.tissue_b == tissue_b:
                return c
        return None


class ConstraintLookupTable:

    def __init__(self, entries: Sequence[LookupEntry]) -> None:
        self.entries: List[LookupEntry] = list(entries)
        self._by_key: Dict[Tuple[str, str, str, str], LookupEntry] = {}
        self._by_pair: Dict[Tuple[str, str, str], List[LookupEntry]] = {}
        self._edge_cases: Dict[Tuple[str, str, str], LookupEntry] = {}
        self._edge_by_mod: Dict[str, LookupEntry] = {}

        for entry in self.entries:
            mod = normalize_modality(entry.modality)
            key = (mod, entry.tissue_a, entry.tissue_b, entry.phrase.lower().strip())
            self._by_key[key] = entry
            self._by_pair.setdefault((mod, entry.tissue_a, entry.tissue_b), []).append(entry)
            if entry.edge_case:
                self._edge_cases[(mod, entry.tissue_a, entry.tissue_b)] = entry
                self._edge_by_mod.setdefault(mod, entry)

    @classmethod
    def from_yaml(cls, path: Union[str, Path] = DEFAULT_LOOKUP_TABLE_PATH) -> "ConstraintLookupTable":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Lookup table file not found: {p}")
        with p.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        entries = [
            LookupEntry(
                id=int(item["id"]),
                modality=normalize_modality(str(item["modality"])),
                tissue_a=str(item["tissue_a"]).strip(),
                tissue_b=str(item["tissue_b"]).strip(),
                phrase=str(item["phrase"]).strip().lower(),
                tau_lo=float(item["tau_lo"]),
                tau_hi=float(item["tau_hi"]),
                edge_case=bool(item.get("edge_case", False)),
            )
            for item in raw["entries"]
        ]
        return cls(entries)

    @property
    def edge_case_entries(self) -> List[LookupEntry]:
        return [e for e in self.entries if e.edge_case]

    def __len__(self) -> int:
        return len(self.entries)

    def lookup(
        self,
        modality: str,
        tissue_a: str,
        tissue_b: str,
        phrase: str,
    ) -> Optional[Tuple[float, float, bool]]:
        mod = normalize_modality(modality)
        norm_phrase = re.sub(r"\s+", " ", phrase.strip().lower())

        direct = self._by_key.get((mod, tissue_a, tissue_b, norm_phrase))
        if direct is not None:
            return (direct.tau_lo, direct.tau_hi, direct.edge_case)

        candidates = self._by_pair.get((mod, tissue_a, tissue_b), [])
        best = self._match_phrase(norm_phrase, candidates)
        if best is not None:
            return (best.tau_lo, best.tau_hi, best.edge_case)

        rev_candidates = self._by_pair.get((mod, tissue_b, tissue_a), [])
        rev_best = self._match_phrase(norm_phrase, rev_candidates)
        if rev_best is not None and rev_best.tau_lo > 0 and rev_best.tau_hi > 0:
            return (round(1.0 / rev_best.tau_hi, 4), round(1.0 / rev_best.tau_lo, 4), rev_best.edge_case)

        edge = self._edge_cases.get((mod, tissue_a, tissue_b))
        if edge is not None:
            return (edge.tau_lo, edge.tau_hi, True)
        if candidates:
            lo = min(c.tau_lo for c in candidates)
            hi = max(c.tau_hi for c in candidates)
            return (lo, hi, True)
        return None

    @staticmethod
    def _match_phrase(norm_phrase: str, candidates: Sequence[LookupEntry]) -> Optional[LookupEntry]:
        if not candidates:
            return None
        for entry in candidates:
            if not entry.edge_case and (entry.phrase in norm_phrase or norm_phrase in entry.phrase):
                return entry
        query_tokens = set(re.findall(r"[a-z]+", norm_phrase))
        best_entry: Optional[LookupEntry] = None
        best_score = 0.0
        for entry in candidates:
            if entry.edge_case:
                continue
            cand_tokens = set(re.findall(r"[a-z]+", entry.phrase))
            if not cand_tokens:
                continue
            overlap = len(query_tokens & cand_tokens) / float(len(query_tokens | cand_tokens))
            if overlap > best_score and overlap >= 0.45:
                best_score = overlap
                best_entry = entry
        return best_entry


class ConstraintExtractor:

    def __init__(
        self,
        lookup_table: Optional[ConstraintLookupTable] = None,
        config: Optional[Config] = None,
        use_spacy: bool = True,
    ) -> None:
        self.config = config or Config()
        self.lookup_table = lookup_table or ConstraintLookupTable.from_yaml(
            self.config.lookup_table_path
        )
        self._nlp = None
        self.parser_backend = "rule_dependency"
        if use_spacy and spacy is not None:
            try:
                self._nlp = spacy.load(self.config.spacy_model)
                self.parser_backend = "spacy"
            except Exception:
                self._nlp = None
                self.parser_backend = "rule_dependency"

    @staticmethod
    def _canonical_tissue(text: str) -> Optional[str]:
        low = text.strip().lower()
        for alias, canon in sorted(TISSUE_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
            if re.search(rf"\b{re.escape(alias)}\b", low):
                return canon
        return None

    @staticmethod
    def _find_phrases(text: str) -> List[Tuple[int, int, str]]:
        low = text.lower()
        found: List[Tuple[int, int, str]] = []
        occupied: List[Tuple[int, int]] = []
        for phrase in QUALITATIVE_PHRASES_ORDERED:
            for match in re.finditer(rf"\b{re.escape(phrase)}\b", low):
                span = (match.start(), match.end())
                if any(not (span[1] <= s or span[0] >= e) for s, e in occupied):
                    continue
                occupied.append(span)
                found.append((span[0], span[1], phrase))
        found.sort(key=lambda item: item[0])
        return found

    def parse_relations(self, text: str) -> List[Tuple[str, str, str]]:
        if self._nlp is not None:
            spacy_rels = self._parse_with_spacy(text)
            if spacy_rels:
                return spacy_rels
        return self._parse_with_rules(text)

    def _parse_with_spacy(self, text: str) -> List[Tuple[str, str, str]]:
        assert self._nlp is not None
        doc = self._nlp(text)
        relations: List[Tuple[str, str, str]] = []

        for sent in doc.sents:
            sent_text = sent.text
            phrase_hits = self._find_phrases(sent_text)
            if not phrase_hits:
                continue
            for token in sent:
                tok_low = token.text.lower()
                matched_phrase = next((p for _, _, p in phrase_hits if tok_low in p.split()), None)
                if matched_phrase is None:
                    continue
                subj_tissue = None
                head = token.head
                for cand in list(token.children) + list(head.children) + [head]:
                    if cand.dep_ in ("nsubj", "nsubjpass", "npadvmod", "compound", "ROOT"):
                        t = self._canonical_tissue(cand.text)
                        if t is not None:
                            subj_tissue = t
                            break
                ref_tissues: List[str] = []
                for descendant in head.subtree:
                    if descendant.dep_ in ("pobj", "conj") and descendant.i > token.i:
                        t = self._canonical_tissue(descendant.text)
                        if t is not None and t != subj_tissue:
                            ref_tissues.append(t)
                if subj_tissue and ref_tissues:
                    for ref in ref_tissues:
                        relations.append((subj_tissue, ref, matched_phrase))

        if not relations:
            return self._parse_with_rules(text)
        seen = set()
        unique: List[Tuple[str, str, str]] = []
        for rel in relations:
            if rel not in seen:
                seen.add(rel)
                unique.append(rel)
        return unique

    def _parse_with_rules(self, text: str) -> List[Tuple[str, str, str]]:
        relations: List[Tuple[str, str, str]] = []
        tissue_pattern = "|".join(
            sorted((re.escape(k) for k in TISSUE_ALIASES), key=len, reverse=True)
        )
        phrase_pattern = "|".join(re.escape(p) for p in QUALITATIVE_PHRASES_ORDERED)

        rel_regex = re.compile(
            rf"\b(?P<ta>{tissue_pattern})\b"
            rf"(?:\s+(?:is|are|remains|appears|shows|displays))?\s+"
            rf"(?P<phrase>{phrase_pattern})"
            rf"(?:\s+relative\s+to|\s+compared\s+(?:to|with)|\s+than)\s+"
            rf"(?P<tb>{tissue_pattern})\b"
            rf"(?:\s+and\s+(?P<tc>{tissue_pattern})\b"
            rf"(?!\s+(?:(?:is|are|remains|appears|shows|displays)\b|(?:{phrase_pattern})\b)))?",
            flags=re.IGNORECASE,
        )
        for match in rel_regex.finditer(text):
            ta = self._canonical_tissue(match.group("ta"))
            tb = self._canonical_tissue(match.group("tb"))
            tc = self._canonical_tissue(match.group("tc")) if match.group("tc") else None
            phrase = match.group("phrase").lower()
            if ta and tb and ta != tb:
                relations.append((ta, tb, phrase))
            if ta and tc and ta != tc:
                relations.append((ta, tc, phrase))

        if not relations:
            clauses = re.split(r"[.;]|,\s*(?:while|whereas|and)\s+", text)
            for clause in clauses:
                phrase_hits = self._find_phrases(clause)
                if not phrase_hits:
                    continue
                tissues = [
                    (m.start(), self._canonical_tissue(m.group(0)))
                    for m in re.finditer(rf"\b(?:{tissue_pattern})\b", clause, flags=re.IGNORECASE)
                ]
                tissues = [(pos, t) for pos, t in tissues if t is not None]
                for p_start, p_end, phrase in phrase_hits:
                    before = [t for pos, t in tissues if pos < p_start]
                    after = [t for pos, t in tissues if pos >= p_end]
                    if before and after:
                        ta = before[-1]
                        for tb in after:
                            if ta != tb:
                                relations.append((ta, tb, phrase))
                    elif before:
                        ta = before[-1]
                        default_ref = "WM" if ta != "WM" else "GM"
                        relations.append((ta, default_ref, phrase))

        seen = set()
        unique: List[Tuple[str, str, str]] = []
        for rel in relations:
            if rel not in seen:
                seen.add(rel)
                unique.append(rel)
        return unique

    def extract_graph(
        self,
        documents: Sequence[Union[RetrievedDocument, GuidelineDocument]],
        target_mod: str,
    ) -> ProtocolGraph:
        mod = normalize_modality(target_mod)
        raw_by_pair: Dict[Tuple[str, str], List[Tuple[int, str, str, float, float, str]]] = {}

        for item in documents:
            doc = item.document if isinstance(item, RetrievedDocument) else item
            relations = self.parse_relations(doc.text)
            for tissue_a, tissue_b, phrase in relations:
                if tissue_a not in NORMAL_TISSUES or tissue_b not in NORMAL_TISSUES:
                    continue
                resolved = self.lookup_table.lookup(mod, tissue_a, tissue_b, phrase)
                if resolved is None:
                    continue
                tau_lo, tau_hi, _is_edge = resolved
                prio = SOURCE_PRIORITY.get(doc.source, 1)
                level = SOURCE_TO_LEVEL.get(doc.source, "low")
                stmt = f"{tissue_a} {phrase} relative to {tissue_b}"
                raw_by_pair.setdefault((tissue_a, tissue_b), []).append(
                    (prio, doc.source, level, tau_lo, tau_hi, stmt)
                )

        constraints: List[ProtocolConstraint] = []
        for (tissue_a, tissue_b), entries in raw_by_pair.items():
            entries.sort(key=lambda e: e[0], reverse=True)
            top_prio, top_source, top_level, lo, hi, top_stmt = entries[0]

            for prio, _src, _lvl, cand_lo, cand_hi, _stmt in entries[1:]:
                inter_lo = max(lo, cand_lo)
                inter_hi = min(hi, cand_hi)
                if inter_lo <= inter_hi:
                    lo, hi = inter_lo, inter_hi
                elif prio == top_prio:
                    lo, hi = min(lo, cand_lo), max(hi, cand_hi)

            constraints.append(
                ProtocolConstraint(
                    tissue_a=tissue_a,
                    tissue_b=tissue_b,
                    tau_lo=round(float(lo), 4),
                    tau_hi=round(float(hi), 4),
                    level=top_level,
                    source=top_source,
                    statement=top_stmt,
                    modality=mod,
                )
            )

        constraints.sort(
            key=lambda c: (-SOURCE_PRIORITY.get(c.source, 0), c.tissue_a, c.tissue_b)
        )
        return ProtocolGraph(modality=mod, constraints=constraints)


class ProtocolConditioner:

    def __init__(
        self,
        lambda_cond: float = 0.5,
        text_encoder: Optional[Callable[[str], Union[np.ndarray, "torch.Tensor"]]] = None,
        embedding_dim: int = 768,
        clip_model_id: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.lambda_cond = float(lambda_cond)
        self.embedding_dim = int(embedding_dim)
        self.device = device
        self._custom_encoder = text_encoder
        self._hf_tokenizer = None
        self._hf_model = None
        self.backend = "custom" if text_encoder is not None else "deterministic_clip_fallback"

        if text_encoder is None and clip_model_id is not None and torch is not None:
            try:
                from transformers import CLIPTextModel, CLIPTokenizer

                self._hf_tokenizer = CLIPTokenizer.from_pretrained(clip_model_id)
                self._hf_model = CLIPTextModel.from_pretrained(clip_model_id).to(device)
                self._hf_model.eval()
                self.embedding_dim = int(self._hf_model.config.hidden_size)
                self.backend = "hf_clip"
            except Exception:
                self._hf_tokenizer = None
                self._hf_model = None

    @staticmethod
    def build_base_prompt(source_mod: str, target_mod: str, pathology: str = "glioma") -> str:
        src_name = MODALITY_DISPLAY_NAMES.get(normalize_modality(source_mod), source_mod)
        tgt_name = MODALITY_DISPLAY_NAMES.get(normalize_modality(target_mod), target_mod)
        return (
            f"Clinical {tgt_name} brain MRI synthesized from {src_name} "
            f"in {pathology}, adhering to ACR neuro-oncology imaging protocol."
        )

    @staticmethod
    def build_enhanced_prompt(
        base_prompt: str,
        graph: ProtocolGraph,
        violated_only: Optional[Sequence[ProtocolConstraint]] = None,
    ) -> str:
        active = list(violated_only) if violated_only is not None else list(graph.constraints)
        if not active:
            return base_prompt
        clauses = "; ".join(c.prompt_text() for c in active)
        return f"{base_prompt} Protocol constraints: {clauses}."

    def encode_text(self, text: str, as_torch: bool = False):
        if self._custom_encoder is not None:
            vec = self._custom_encoder(text)
            if as_torch and torch is not None and not isinstance(vec, torch.Tensor):
                return torch.as_tensor(vec, dtype=torch.float32, device=self.device)
            if not as_torch and torch is not None and isinstance(vec, torch.Tensor):
                return vec.detach().cpu().numpy().astype(np.float32)
            return vec

        if self._hf_model is not None and self._hf_tokenizer is not None and torch is not None:
            with torch.no_grad():
                toks = self._hf_tokenizer(
                    [text],
                    padding="max_length",
                    truncation=True,
                    max_length=self._hf_tokenizer.model_max_length,
                    return_tensors="pt",
                )
                toks = {k: v.to(self.device) for k, v in toks.items()}
                out = self._hf_model(**toks).last_hidden_state.squeeze(0)
                return out if as_torch else out.detach().cpu().numpy().astype(np.float32)

        vec_np = self._deterministic_embedding(text, self.embedding_dim)
        if as_torch and torch is not None:
            return torch.from_numpy(vec_np).to(self.device)
        return vec_np

    @staticmethod
    def _deterministic_embedding(text: str, dim: int) -> np.ndarray:
        tokens = re.findall(r"[a-z0-9._-]+", text.lower())
        vec = np.zeros(dim, dtype=np.float32)
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            vec += rng.standard_normal(dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-12 else vec

    def compute_context(
        self,
        base_prompt: str,
        graph: ProtocolGraph,
        lambda_cond: Optional[float] = None,
        as_torch: bool = False,
    ):
        lam = self.lambda_cond if lambda_cond is None else float(lambda_cond)
        c_base = self.encode_text(base_prompt, as_torch=as_torch)
        if len(graph) == 0 or lam == 0.0:
            return c_base

        embeds = [self.encode_text(c.prompt_text(), as_torch=as_torch) for c in graph.constraints]
        if as_torch and torch is not None and isinstance(c_base, torch.Tensor):
            proto_mean = torch.stack(embeds, dim=0).mean(dim=0)
            return c_base + lam * proto_mean

        proto_mean_np = np.mean(np.stack(embeds, axis=0), axis=0)
        return (np.asarray(c_base, dtype=np.float32) + lam * proto_mean_np).astype(np.float32)


def hinge_protocol_loss_numpy(
    image: np.ndarray,
    masks: Dict[str, np.ndarray],
    graph: ProtocolGraph,
    excluded_regions: Optional[Iterable[str]] = None,
    eps: float = 1e-6,
) -> Tuple[float, Dict[Tuple[str, str], float]]:
    img = np.asarray(image, dtype=np.float32)
    total_loss = 0.0
    ratios: Dict[Tuple[str, str], float] = {}
    for c in graph.normal_tissue_constraints(excluded_regions=excluded_regions):
        ma = masks.get(c.tissue_a)
        mb = masks.get(c.tissue_b)
        if ma is None or mb is None:
            continue
        ma_f = np.asarray(ma, dtype=np.float32)
        mb_f = np.asarray(mb, dtype=np.float32)
        na = float(ma_f.sum())
        nb = float(mb_f.sum())
        if na < 1.0 or nb < 1.0:
            continue
        mu_a = float((img * ma_f).sum() / na)
        mu_b = float((img * mb_f).sum() / nb)
        r_ab = mu_a / (mu_b + eps)
        ratios[(c.tissue_a, c.tissue_b)] = r_ab
        total_loss += max(0.0, c.tau_lo - r_ab) + max(0.0, r_ab - c.tau_hi)
    return float(total_loss), ratios


def hinge_protocol_grad_numpy(
    image: np.ndarray,
    masks: Dict[str, np.ndarray],
    graph: ProtocolGraph,
    excluded_regions: Optional[Iterable[str]] = None,
    eps: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    img = np.asarray(image, dtype=np.float32)
    grad = np.zeros_like(img, dtype=np.float32)
    total_loss = 0.0

    for c in graph.normal_tissue_constraints(excluded_regions=excluded_regions):
        ma = masks.get(c.tissue_a)
        mb = masks.get(c.tissue_b)
        if ma is None or mb is None:
            continue
        ma_f = np.asarray(ma, dtype=np.float32)
        mb_f = np.asarray(mb, dtype=np.float32)
        na = float(ma_f.sum())
        nb = float(mb_f.sum())
        if na < 1.0 or nb < 1.0:
            continue
        mu_a = float((img * ma_f).sum() / na)
        mu_b = float((img * mb_f).sum() / nb)
        denom = mu_b + eps
        r_ab = mu_a / denom

        if r_ab < c.tau_lo:
            total_loss += c.tau_lo - r_ab
            d_loss_dr = -1.0
        elif r_ab > c.tau_hi:
            total_loss += r_ab - c.tau_hi
            d_loss_dr = 1.0
        else:
            continue

        grad += np.float32(d_loss_dr) * (
            (ma_f / np.float32(na * denom)) - (np.float32(mu_a) * mb_f / np.float32(nb * denom * denom))
        )
    return float(total_loss), grad


def hinge_protocol_loss_torch(
    image_tensor: "torch.Tensor",
    masks: Dict[str, Union[np.ndarray, "torch.Tensor"]],
    graph: ProtocolGraph,
    excluded_regions: Optional[Iterable[str]] = None,
    eps: float = 1e-6,
) -> "torch.Tensor":
    if torch is None:
        raise ImportError("hinge_protocol_loss_torch requires PyTorch.")

    if image_tensor.ndim == 4:
        spatial_img = image_tensor.mean(dim=1)[0]
    elif image_tensor.ndim == 3:
        spatial_img = image_tensor.mean(dim=0)
    elif image_tensor.ndim == 2:
        spatial_img = image_tensor
    else:
        raise ValueError(f"Expected 2-D, 3-D, or 4-D tensor, got shape {tuple(image_tensor.shape)}.")

    total_loss = spatial_img.sum() * 0.0
    for c in graph.normal_tissue_constraints(excluded_regions=excluded_regions):
        ma_raw = masks.get(c.tissue_a)
        mb_raw = masks.get(c.tissue_b)
        if ma_raw is None or mb_raw is None:
            continue
        ma = (
            ma_raw.to(device=spatial_img.device, dtype=spatial_img.dtype)
            if isinstance(ma_raw, torch.Tensor)
            else torch.as_tensor(ma_raw, device=spatial_img.device, dtype=spatial_img.dtype)
        )
        mb = (
            mb_raw.to(device=spatial_img.device, dtype=spatial_img.dtype)
            if isinstance(mb_raw, torch.Tensor)
            else torch.as_tensor(mb_raw, device=spatial_img.device, dtype=spatial_img.dtype)
        )
        na = ma.sum()
        nb = mb.sum()
        if float(na.detach().item()) < 1.0 or float(nb.detach().item()) < 1.0:
            continue
        mu_a = (spatial_img * ma).sum() / na
        mu_b = (spatial_img * mb).sum() / nb
        r_ab = mu_a / (mu_b + eps)
        loss_pair = torch.relu(torch.as_tensor(c.tau_lo, dtype=spatial_img.dtype, device=spatial_img.device) - r_ab) + torch.relu(
            r_ab - torch.as_tensor(c.tau_hi, dtype=spatial_img.dtype, device=spatial_img.device)
        )
        total_loss = total_loss + loss_pair
    return total_loss


def hinge_protocol_loss(
    image: Union[np.ndarray, "torch.Tensor"],
    masks: Dict[str, Union[np.ndarray, "torch.Tensor"]],
    graph: ProtocolGraph,
    excluded_regions: Optional[Iterable[str]] = None,
    eps: float = 1e-6,
):
    if torch is not None and isinstance(image, torch.Tensor):
        return hinge_protocol_loss_torch(
            image_tensor=image,
            masks=masks,
            graph=graph,
            excluded_regions=excluded_regions,
            eps=eps,
        )
    loss, _ = hinge_protocol_loss_numpy(
        image=np.asarray(image, dtype=np.float32),
        masks={k: np.asarray(v, dtype=np.float32) for k, v in masks.items()},
        graph=graph,
        excluded_regions=excluded_regions,
        eps=eps,
    )
    return loss
