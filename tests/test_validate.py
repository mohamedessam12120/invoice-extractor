from datetime import date
from decimal import Decimal

from src.schema import InvoiceFields, LineItem
from src.validate import validate


def good_invoice(**overrides) -> InvoiceFields:
    data = dict(
        vendor_name="Cedarridge Supplies Ltd",
        invoice_number="INV-00042",
        invoice_date=date(2026, 3, 15),
        due_date=date(2026, 4, 14),
        currency="USD",
        subtotal=Decimal("130.00"),
        tax=Decimal("10.40"),
        total=Decimal("140.40"),
        line_items=[
            LineItem(description="Wireless mouse", quantity=Decimal("2"),
                     unit_price=Decimal("25.00"), amount=Decimal("50.00")),
            LineItem(description="Toner cartridge black", quantity=Decimal("1"),
                     unit_price=Decimal("80.00"), amount=Decimal("80.00")),
        ],
    )
    data.update(overrides)
    return InvoiceFields(**data)


def test_consistent_invoice_passes():
    result = validate(good_invoice())
    assert result.needs_review is False
    assert result.review_reasons == []


def test_missing_due_date_is_allowed():
    assert validate(good_invoice(due_date=None)).needs_review is False


def test_missing_required_field_is_flagged():
    result = validate(good_invoice(invoice_number=None))
    assert result.needs_review is True
    assert "missing invoice_number" in result.review_reasons


def test_no_line_items_is_flagged():
    result = validate(good_invoice(line_items=[]))
    assert "missing line_items" in result.review_reasons


def test_items_not_adding_up_to_subtotal_is_flagged():
    result = validate(good_invoice(subtotal=Decimal("131.00"),
                                   total=Decimal("141.40")))
    assert any("sum to 130.00" in r for r in result.review_reasons)


def test_subtotal_plus_tax_not_total_is_flagged():
    result = validate(good_invoice(total=Decimal("150.00")))
    assert any("subtotal + tax" in r for r in result.review_reasons)


def test_line_item_arithmetic_is_checked():
    items = good_invoice().line_items
    items[0] = LineItem(description="Wireless mouse", quantity=Decimal("3"),
                        unit_price=Decimal("25.00"), amount=Decimal("50.00"))
    result = validate(good_invoice(line_items=items))
    assert any(r.startswith("line item 1") for r in result.review_reasons)


def test_one_cent_rounding_is_tolerated():
    result = validate(good_invoice(total=Decimal("140.41")))
    assert result.needs_review is False


def test_currency_symbol_instead_of_code_is_flagged():
    result = validate(good_invoice(currency="$"))
    assert any("ISO code" in r for r in result.review_reasons)


def test_due_date_before_invoice_date_is_flagged():
    result = validate(good_invoice(due_date=date(2026, 3, 1)))
    assert "due_date is before invoice_date" in result.review_reasons


def test_empty_extraction_lists_every_missing_field():
    result = validate(InvoiceFields())
    assert result.needs_review is True
    assert len(result.review_reasons) == 8  # 7 required fields + line_items


def test_json_keeps_amounts_exact():
    """Amounts must serialize as strings like "140.40", never as floats."""
    data = validate(good_invoice()).model_dump(mode="json")
    assert data["fields"]["total"] == "140.40"
    assert data["fields"]["invoice_date"] == "2026-03-15"
