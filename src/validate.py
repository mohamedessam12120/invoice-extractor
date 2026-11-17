"""Business-rule checks on extracted invoice fields.

The validator never changes a value. It only lists what looks wrong, and any
reason at all sets needs_review=True so a human checks the invoice.
"""
from __future__ import annotations

import re
from decimal import Decimal

from src.schema import ExtractionResult, InvoiceFields

# Allowed rounding difference for money checks (one cent).
TOLERANCE = Decimal("0.01")

REQUIRED_FIELDS = ["vendor_name", "invoice_number", "invoice_date",
                   "currency", "subtotal", "tax", "total"]
ITEM_FIELDS = ["description", "quantity", "unit_price", "amount"]


def review_reasons(f: InvoiceFields) -> list[str]:
    reasons: list[str] = []

    # 1. Required fields are present (due_date is optional).
    for name in REQUIRED_FIELDS:
        if getattr(f, name) is None:
            reasons.append(f"missing {name}")
    if not f.line_items:
        reasons.append("missing line_items")

    # 2. Values have a sensible shape.
    if f.currency is not None and not re.fullmatch(r"[A-Z]{3}", f.currency):
        reasons.append(f"currency is not a 3-letter ISO code: {f.currency!r}")
    if f.invoice_date and f.due_date and f.due_date < f.invoice_date:
        reasons.append("due_date is before invoice_date")

    # 3. Each line item is complete and quantity x unit_price = amount.
    for i, item in enumerate(f.line_items, start=1):
        missing = [k for k in ITEM_FIELDS if getattr(item, k) is None]
        if missing:
            reasons.append(f"line item {i}: missing {', '.join(missing)}")
        elif abs(item.quantity * item.unit_price - item.amount) > TOLERANCE:
            reasons.append(
                f"line item {i}: quantity x unit_price = "
                f"{item.quantity * item.unit_price} but amount is {item.amount}")

    # 4. Line items add up to the subtotal.
    amounts = [item.amount for item in f.line_items]
    if f.subtotal is not None and amounts and None not in amounts:
        items_sum = sum(amounts, Decimal("0"))
        if abs(items_sum - f.subtotal) > TOLERANCE:
            reasons.append(
                f"line items sum to {items_sum} but subtotal is {f.subtotal}")

    # 5. Subtotal + tax = total.
    if None not in (f.subtotal, f.tax, f.total):
        if abs(f.subtotal + f.tax - f.total) > TOLERANCE:
            reasons.append(
                f"subtotal + tax = {f.subtotal + f.tax} but total is {f.total}")

    return reasons


def validate(f: InvoiceFields) -> ExtractionResult:
    reasons = review_reasons(f)
    return ExtractionResult(fields=f, needs_review=bool(reasons),
                            review_reasons=reasons)
