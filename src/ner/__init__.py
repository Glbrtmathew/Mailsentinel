"""Named Entity Recognition for BEC entities (ORG, MONEY, BANK_ACCOUNT, INVOICE_ID, DATE)."""

from src.ner.entity_extractor import EntityExtractor, extract_entities

__all__ = ["EntityExtractor", "extract_entities"]
