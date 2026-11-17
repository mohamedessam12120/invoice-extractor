"""Data shapes shared by the extractor, the validator, the API and the evaluation.

Every field is optional on purpose: when the extractor cannot find a value it
returns None (null in JSON) instead of guessing, and the validator flags it.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    amount: Decimal | None = None


class InvoiceFields(BaseModel):
    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    currency: str | None = Field(default=None, description="ISO 4217 code, e.g. USD")
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = None
    line_items: list[LineItem] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    fields: InvoiceFields
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)
