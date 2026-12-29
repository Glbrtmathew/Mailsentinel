"""Hybrid spaCy + rule-based EntityRuler + regex NER for phishing and BEC intelligence."""

from __future__ import annotations

import re
from typing import Any

import spacy
from spacy.language import Language

from src.config import SPACY_MODEL

INVOICE_RE = re.compile(r"\b(?:inv(?:oice)?|ref(?:erence)?|po|order)\s*[#:\-]?\s*([A-Z0-9-]{4,20})\b", re.IGNORECASE)
BANK_ACCOUNT_RE = re.compile(
    r"(?:account(?:\s+number|\s+no\.?)?|acct|rekening|iban|routing)\s*[#:\-]?\s*([A-Z0-9-]{6,34})",
    re.IGNORECASE,
)
MONEY_RE = re.compile(
    r"(?:(?:US\$|USD|EUR|GBP|IDR|Rp\.?|[$€£¥])\s*\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?|\b\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?\s*(?:USD|EUR|GBP|IDR|dollars?|rupiah)\b)",
    re.IGNORECASE,
)
DUE_DATE_RE = re.compile(
    r"(?:due\s+(?:date|by|on)|jatuh\s+tempo|deadline|before)\s*[:\-]?\s*([A-Za-z0-9,./\-\s]{4,30})",
    re.IGNORECASE,
)
COMPANY_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.\- ]{2,40}\s+(?:Inc\.?|Corp\.?|LLC|Ltd\.?|PT|CV|GmbH|Co\.?|Bank|Group))\b"
)


class EntityExtractor:
    """Extracts BEC-critical entities using spaCy and domain-specific transaction rules."""

    def __init__(self, model_name: str = SPACY_MODEL) -> None:
        self.model_name = model_name
        self.nlp: Language = self._load_spacy(model_name)

    @staticmethod
    def _load_spacy(model_name: str) -> Language:
        try:
            nlp = spacy.load(model_name, disable=["lemmatizer"])
        except Exception:
            nlp = spacy.blank("en")

        if "entity_ruler" not in nlp.pipe_names:
            ruler_cfg = {"overwrite_ents": False}
            if "ner" in nlp.pipe_names:
                ruler = nlp.add_pipe("entity_ruler", before="ner", config=ruler_cfg)
            else:
                ruler = nlp.add_pipe("entity_ruler", config=ruler_cfg)
            patterns = [
                {"label": "ORG", "pattern": [{"TEXT": {"REGEX": r"(?i)^(microsoft|paypal|apple|amazon|google|chase|citibank|hsbc|bca|mandiri|bri|bni|dhl|fedex|ups|docusign)$"}}]},
                {"label": "FINANCIAL_TERM", "pattern": [{"LOWER": {"IN": ["wire", "invoice", "remittance", "swift", "iban", "payroll", "rekening"]}}]},
            ]
            ruler.add_patterns(patterns)
        return nlp

    def extract(self, text: str) -> dict[str, Any]:
        """Extract grouped entities and flat entity spans from an email."""
        raw = text or ""
        doc = self.nlp(raw[:10000])

        grouped: dict[str, list[str]] = {
            "ORG": [],
            "PERSON": [],
            "MONEY": [],
            "DATE": [],
            "BANK_ACCOUNT": [],
            "INVOICE_ID": [],
            "DUE_DATE": [],
        }

        for ent in doc.ents:
            if ent.label_ in grouped:
                val = " ".join(ent.text.split()).strip(" ,.;:")
                if not val or len(val) < 2 or len(val) > 50:
                    continue
                # Skip lowercase non-entity fragments (common when en_core_web_sm reads non-English text)
                if ent.label_ in {"ORG", "PERSON"} and not any(c.isupper() for c in val):
                    continue
                if val not in grouped[ent.label_]:
                    grouped[ent.label_].append(val)

        for match in COMPANY_SUFFIX_RE.findall(raw):
            val = match.strip()
            if val and val not in grouped["ORG"]:
                grouped["ORG"].append(val)

        for match in MONEY_RE.findall(raw):
            val = match.strip()
            if val and val not in grouped["MONEY"]:
                grouped["MONEY"].append(val)

        for match in BANK_ACCOUNT_RE.findall(raw):
            val = match.strip()
            if val and val not in grouped["BANK_ACCOUNT"]:
                grouped["BANK_ACCOUNT"].append(val)

        for match in INVOICE_RE.findall(raw):
            val = match.strip()
            if val and val not in grouped["INVOICE_ID"]:
                grouped["INVOICE_ID"].append(val)

        for match in DUE_DATE_RE.findall(raw):
            val = match.strip().split("\n")[0][:40]
            if val and val not in grouped["DUE_DATE"]:
                grouped["DUE_DATE"].append(val)

        # Deduplicate and bound sizes
        for k in grouped:
            grouped[k] = list(dict.fromkeys(grouped[k]))[:15]

        total_entities = sum(len(v) for v in grouped.values())
        return {
            "entities": grouped,
            "total_entities": total_entities,
            "has_financial_entities": bool(
                grouped["MONEY"] or grouped["BANK_ACCOUNT"] or grouped["INVOICE_ID"]
            ),
        }

    def extract_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.extract(t) for t in texts]


def extract_entities(text: str) -> dict[str, Any]:
    """Module-level convenience wrapper using default EntityExtractor."""
    return EntityExtractor().extract(text)
