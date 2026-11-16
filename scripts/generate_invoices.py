"""Generate synthetic invoices with ground-truth labels.

Each invoice is produced in three variants:
  <id>.pdf        PDF with a real text layer
  <id>_clean.png  the PDF rendered to an image (150 DPI)
  <id>_noisy.jpg  the image with scan-like noise (rotation, blur, noise, JPEG)
and a label file:
  <id>.json       the ground truth (what a perfect extractor should return)

Layouts A, B, C go to data/dev (used for building and tuning).
Layouts D, E go to data/heldout (never used for tuning; evaluated once at the end).

Usage:
    python scripts/generate_invoices.py --out data --per-layout 20 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEV_LAYOUTS = ["A", "B", "C"]
HELDOUT_LAYOUTS = ["D", "E"]

CURRENCY = {"A": "USD", "B": "EUR", "C": "GBP", "D": "AUD", "E": "EGP"}
TAX_RATES = {
    "A": ["0.05", "0.08"],
    "B": ["0.19", "0.21"],
    "C": ["0.20"],
    "D": ["0.10"],
    "E": ["0.14"],
}
# Multiplies base prices so amounts look realistic for each currency.
PRICE_SCALE = {"USD": 1, "EUR": 1, "GBP": 1, "AUD": 1.5, "EGP": 50}

MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

VENDOR_FIRST = ["Blue", "Silver", "Cedar", "Harbor", "Summit", "Granite", "Maple",
                "Orbit", "Copper", "Lumen", "Atlas", "Willow", "Falcon", "Pioneer",
                "Crescent", "Meridian"]
VENDOR_SECOND = ["stone", "field", "ridge", "bay", "works", "point", "line",
                 "grove", "peak", "gate"]
VENDOR_SUFFIX = ["Supplies Ltd", "Trading Co.", "Logistics", "Office Solutions",
                 "Packaging LLC", "Electronics", "Services", "Group"]
CUSTOMERS = ["Riverside Retail", "Nile Home Goods", "Delta Sports Store",
             "Oasis Beauty Shop", "Sunrise Pet Supplies", "Lotus Kitchenware"]
STREETS = ["Market", "Station", "Garden", "Mill", "Church", "Park", "Bridge", "Hill"]
CITIES = ["Springfield", "Riverton", "Lakeside", "Fairview", "Kingsport", "Westbury"]

# (description, min base price, max base price, max quantity)
ITEMS = [
    ("Printer paper A4, box of 5", 15, 40, 10),
    ("USB-C cable 1m", 4, 15, 20),
    ("Wireless mouse", 10, 35, 10),
    ("Shipping boxes (pack of 20)", 12, 30, 15),
    ("Barcode labels roll", 6, 20, 25),
    ("LED desk lamp", 18, 60, 6),
    ("Packing tape 48mm", 2, 8, 30),
    ("Monthly hosting fee", 20, 120, 1),
    ("Consulting hour", 40, 150, 8),
    ("Toner cartridge black", 35, 90, 4),
    ("Office chair", 80, 250, 4),
    ("Thermal receipt paper", 3, 12, 40),
    ("Product photo session", 100, 400, 2),
    ("Delivery charge", 5, 25, 1),
]

CENT = Decimal("0.01")


# ---------------------------------------------------------------------------
# Ground truth: build one invoice as plain data
# ---------------------------------------------------------------------------
def money(x) -> Decimal:
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


def make_invoice(layout: str, rng: random.Random) -> dict:
    currency = CURRENCY[layout]
    scale = PRICE_SCALE[currency]

    vendor = (f"{rng.choice(VENDOR_FIRST)}{rng.choice(VENDOR_SECOND)} "
              f"{rng.choice(VENDOR_SUFFIX)}")

    n = rng.randint(1, 99999)
    inv_date = date(2025, 1, 1) + timedelta(days=rng.randint(0, 668))
    number = {
        "A": f"INV-{n:05d}",
        "B": f"{inv_date.year}-{n % 10000:04d}",
        "C": f"BL{n:06d}",
        "D": f"DOC/{inv_date.year}/{n % 10000:04d}",
        "E": f"R{n:07d}",
    }[layout]

    # About 1 in 4 invoices has no due date: the correct answer is then null.
    due = None
    if rng.random() >= 0.25:
        due = inv_date + timedelta(days=rng.choice([14, 30, 45, 60]))

    items = []
    for desc, lo, hi, max_qty in rng.sample(ITEMS, rng.randint(1, 5)):
        qty = rng.randint(1, max_qty)
        unit = money(rng.uniform(lo, hi) * scale)
        items.append({
            "description": desc,
            "quantity": qty,
            "unit_price": unit,
            "amount": money(unit * qty),
        })

    subtotal = sum((it["amount"] for it in items), Decimal("0.00"))
    rate = Decimal(rng.choice(TAX_RATES[layout]))
    tax = money(subtotal * rate)
    total = subtotal + tax

    # The ground truth must satisfy the same rules the service will check.
    assert sum(it["amount"] for it in items) == subtotal
    assert subtotal + tax == total

    return {
        "vendor_name": vendor,
        "invoice_number": number,
        "invoice_date": inv_date,
        "due_date": due,
        "currency": currency,
        "subtotal": subtotal,
        "tax": tax,
        "tax_rate": rate,  # used for drawing only, not part of the label
        "total": total,
        "line_items": items,
        "customer": rng.choice(CUSTOMERS),
        "address": f"{rng.randint(1, 250)} {rng.choice(STREETS)} Street, "
                   f"{rng.choice(CITIES)}",
    }


def to_label(inv: dict) -> dict:
    """Ground truth in a normalized form: ISO dates, amounts as strings."""
    return {
        "vendor_name": inv["vendor_name"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": inv["invoice_date"].isoformat(),
        "due_date": inv["due_date"].isoformat() if inv["due_date"] else None,
        "currency": inv["currency"],
        "subtotal": str(inv["subtotal"]),
        "tax": str(inv["tax"]),
        "total": str(inv["total"]),
        "line_items": [
            {
                "description": it["description"],
                "quantity": str(it["quantity"]),
                "unit_price": str(it["unit_price"]),
                "amount": str(it["amount"]),
            }
            for it in inv["line_items"]
        ],
    }


# ---------------------------------------------------------------------------
# Formatting helpers (each layout prints numbers and dates differently)
# ---------------------------------------------------------------------------
def fmt_en(d: Decimal) -> str:          # 1,234.50
    return f"{d:,.2f}"


def fmt_eu(d: Decimal) -> str:          # 1.234,50
    return fmt_en(d).replace(",", "#").replace(".", ",").replace("#", ".")


def pct(rate: Decimal) -> str:          # 0.19 -> "19%"
    return f"{int(rate * 100)}%"


def date_iso(d): return d.isoformat()                                   # 2026-03-15
def date_b(d): return f"{d.day:02d} {MONTHS_SHORT[d.month - 1]} {d.year}"  # 15 Mar 2026
def date_c(d): return f"{d.day:02d}/{d.month:02d}/{d.year}"             # 15/03/2026
def date_d(d): return f"{MONTHS_LONG[d.month - 1]} {d.day}, {d.year}"   # March 15, 2026
def date_e(d): return f"{d.day:02d}.{d.month:02d}.{d.year}"             # 15.03.2026


def draw_table(c, data, col_widths, x, y_top, style):
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle(style))
    _, h = t.wrapOn(c, sum(col_widths), 600)
    t.drawOn(c, x, y_top - h)
    return y_top - h


# ---------------------------------------------------------------------------
# Layouts. Each draws one invoice and returns the strings it printed for each
# field, so we can check later that the label really appears in the PDF.
# ---------------------------------------------------------------------------
def layout_a(c, inv):
    """Classic: vendor top-left, meta top-right, grid table, totals bottom-right."""
    W, H = A4
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, H - 60, inv["vendor_name"])
    c.setFont("Helvetica", 10)
    c.drawString(50, H - 76, inv["address"])

    c.setFont("Helvetica-Bold", 22)
    c.drawRightString(W - 50, H - 60, "INVOICE")
    meta = [("Invoice No:", inv["invoice_number"]),
            ("Invoice Date:", date_iso(inv["invoice_date"]))]
    if inv["due_date"]:
        meta.append(("Due Date:", date_iso(inv["due_date"])))
    meta.append(("Currency:", inv["currency"]))
    y = H - 90
    for label, value in meta:
        c.setFont("Helvetica", 10)
        c.drawString(W - 230, y, label)
        c.drawRightString(W - 50, y, value)
        y -= 15

    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, H - 130, "Bill To:")
    c.setFont("Helvetica", 10)
    c.drawString(50, H - 145, inv["customer"])

    data = [["Description", "Qty", "Unit Price", "Amount"]]
    for it in inv["line_items"]:
        data.append([it["description"], str(it["quantity"]),
                     fmt_en(it["unit_price"]), fmt_en(it["amount"])])
    y = draw_table(c, data, [250, 50, 90, 105], 50, H - 200, [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ])

    y -= 30
    rows = [("Subtotal", fmt_en(inv["subtotal"])),
            (f"Tax ({pct(inv['tax_rate'])})", fmt_en(inv["tax"])),
            ("Total", fmt_en(inv["total"]))]
    for label, value in rows:
        c.setFont("Helvetica-Bold" if label == "Total" else "Helvetica", 11)
        c.drawString(W - 230, y, label)
        c.drawRightString(W - 50, y, value)
        y -= 18

    return {
        "vendor_name": inv["vendor_name"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": date_iso(inv["invoice_date"]),
        "due_date": date_iso(inv["due_date"]) if inv["due_date"] else None,
        "currency": inv["currency"],
        "subtotal": fmt_en(inv["subtotal"]),
        "tax": fmt_en(inv["tax"]),
        "total": fmt_en(inv["total"]),
        "items": [(it["description"], fmt_en(it["amount"])) for it in inv["line_items"]],
    }


def layout_b(c, inv):
    """Minimal: centered vendor, no table lines, European number format, € symbol."""
    W, H = A4
    c.setFont("Helvetica", 15)
    c.drawCentredString(W / 2, H - 60, inv["vendor_name"])
    c.setFont("Helvetica", 9)
    c.drawCentredString(W / 2, H - 74, inv["address"])

    y = H - 120
    c.setFont("Helvetica", 10)
    meta = [f"Invoice # {inv['invoice_number']}",
            f"Issued {date_b(inv['invoice_date'])}"]
    if inv["due_date"]:
        meta.append(f"Due {date_b(inv['due_date'])}")
    for line in meta:
        c.drawString(60, y, line)
        y -= 14
    c.drawRightString(W - 60, H - 120, f"Customer: {inv['customer']}")

    eur = lambda d: f"{fmt_eu(d)} €"  # noqa: E731
    data = [["Item", "Qty", "Price", "Line total"]]
    for it in inv["line_items"]:
        data.append([it["description"], str(it["quantity"]),
                     eur(it["unit_price"]), eur(it["amount"])])
    y = draw_table(c, data, [235, 45, 95, 100], 60, y - 25, [
        ("LINEBELOW", (0, 0), (-1, 0), 0.3, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ])

    y -= 30
    for label, value in [("Net", eur(inv["subtotal"])),
                         (f"VAT {pct(inv['tax_rate'])}", eur(inv["tax"])),
                         ("Total", eur(inv["total"]))]:
        c.setFont("Helvetica", 10)
        c.drawString(W - 240, y, label)
        c.drawRightString(W - 60, y, value)
        y -= 15

    return {
        "vendor_name": inv["vendor_name"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": date_b(inv["invoice_date"]),
        "due_date": date_b(inv["due_date"]) if inv["due_date"] else None,
        "currency": "€",
        "subtotal": eur(inv["subtotal"]),
        "tax": eur(inv["tax"]),
        "total": eur(inv["total"]),
        "items": [(it["description"], eur(it["amount"])) for it in inv["line_items"]],
    }


def layout_c(c, inv):
    """Banner: colored header band, DD/MM/YYYY dates, £ amounts."""
    W, H = A4
    c.setFillColor(colors.HexColor("#1f4e79"))
    c.rect(0, H - 100, W, 100, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(40, H - 55, inv["vendor_name"])
    c.setFont("Helvetica", 10)
    c.drawString(40, H - 75, inv["address"])
    c.setFillColor(colors.black)

    gbp = lambda d: f"£{fmt_en(d)}"  # noqa: E731
    y = H - 135
    meta = [("Bill No.", inv["invoice_number"]),
            ("Bill Date", date_c(inv["invoice_date"]))]
    if inv["due_date"]:
        meta.append(("Payment Due", date_c(inv["due_date"])))
    for label, value in meta:
        c.setFont("Helvetica-Bold", 10)
        c.drawString(40, y, label)
        c.setFont("Helvetica", 10)
        c.drawString(140, y, value)
        y -= 15
    c.setFont("Helvetica", 10)
    c.drawRightString(W - 40, H - 135, f"Client: {inv['customer']}")

    data = [["Description", "Quantity", "Rate", "Amount"]]
    for it in inv["line_items"]:
        data.append([it["description"], str(it["quantity"]),
                     gbp(it["unit_price"]), gbp(it["amount"])])
    y = draw_table(c, data, [250, 65, 90, 110], 40, y - 25, [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2f3")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#8eaadb")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ])

    y -= 30
    for label, value in [("Net", gbp(inv["subtotal"])),
                         (f"VAT ({pct(inv['tax_rate'])})", gbp(inv["tax"])),
                         ("Amount Payable", gbp(inv["total"]))]:
        c.setFont("Helvetica-Bold" if label == "Amount Payable" else "Helvetica", 11)
        c.drawString(W - 250, y, label)
        c.drawRightString(W - 40, y, value)
        y -= 18

    return {
        "vendor_name": inv["vendor_name"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": date_c(inv["invoice_date"]),
        "due_date": date_c(inv["due_date"]) if inv["due_date"] else None,
        "currency": "£",
        "subtotal": gbp(inv["subtotal"]),
        "tax": gbp(inv["tax"]),
        "total": gbp(inv["total"]),
        "items": [(it["description"], gbp(it["amount"])) for it in inv["line_items"]],
    }


def layout_d(c, inv):
    """Key-value (HELD-OUT): no table, totals box at the top, currency code after numbers."""
    W, H = A4
    cur = inv["currency"]
    amt = lambda d: f"{fmt_en(d)} {cur}"  # noqa: E731

    # Totals box at the top right.
    c.rect(W - 260, H - 130, 210, 75, stroke=1, fill=0)
    c.setFont("Helvetica", 10)
    y = H - 75
    for label, value in [("Sum before tax:", amt(inv["subtotal"])),
                         (f"GST ({pct(inv['tax_rate'])}):", amt(inv["tax"])),
                         ("Total due:", amt(inv["total"]))]:
        c.drawString(W - 250, y, label)
        c.drawRightString(W - 60, y, value)
        y -= 20

    y = H - 70
    lines = [("Supplier:", inv["vendor_name"]),
             ("Supplier address:", inv["address"]),
             ("Document Number:", inv["invoice_number"]),
             ("Date of Issue:", date_d(inv["invoice_date"]))]
    if inv["due_date"]:
        lines.append(("Pay By:", date_d(inv["due_date"])))
    lines.append(("Recipient:", inv["customer"]))
    for label, value in lines:
        c.setFont("Helvetica-Bold", 10)
        c.drawString(50, y, label)
        c.setFont("Helvetica", 10)
        c.drawString(160, y, value)
        y -= 16

    y -= 30
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "Items:")
    y -= 18
    c.setFont("Helvetica", 10)
    for it in inv["line_items"]:
        c.drawString(60, y, f"- {it['description']}: {it['quantity']} x "
                            f"{fmt_en(it['unit_price'])} = {amt(it['amount'])}")
        y -= 15

    return {
        "vendor_name": inv["vendor_name"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": date_d(inv["invoice_date"]),
        "due_date": date_d(inv["due_date"]) if inv["due_date"] else None,
        "currency": cur,
        "subtotal": amt(inv["subtotal"]),
        "tax": amt(inv["tax"]),
        "total": amt(inv["total"]),
        "items": [(it["description"], amt(it["amount"])) for it in inv["line_items"]],
    }


def receipt_height(inv) -> float:
    return (95 + 26 * len(inv["line_items"]) + 15) * mm / 2.6 + 160


def layout_e(c, inv):
    """Receipt-style (HELD-OUT): narrow page, compact lines, 'Amount Due', EGP prefix."""
    W, H = 80 * mm, receipt_height(inv)
    cur = inv["currency"]
    amt = lambda d: f"{cur} {fmt_en(d)}"  # noqa: E731
    x0, x1 = 10, W - 10
    y = H - 25

    c.setFont("Helvetica-Bold", 10)
    c.drawCentredString(W / 2, y, inv["vendor_name"])
    y -= 12
    c.setFont("Helvetica", 7)
    c.drawCentredString(W / 2, y, inv["address"])
    y -= 14
    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(W / 2, y, "TAX INVOICE")
    y -= 16

    c.setFont("Helvetica", 8)
    rows = [("Reference", inv["invoice_number"]),
            ("Date", date_e(inv["invoice_date"]))]
    if inv["due_date"]:
        rows.append(("Due", date_e(inv["due_date"])))
    for label, value in rows:
        c.drawString(x0, y, label)
        c.drawRightString(x1, y, value)
        y -= 11

    def dashed(yy):
        c.setDash(2, 2)
        c.line(x0, yy, x1, yy)
        c.setDash()

    y -= 2
    dashed(y)
    y -= 12
    for it in inv["line_items"]:
        c.drawString(x0, y, it["description"])
        y -= 10
        c.drawString(x0 + 8, y, f"{it['quantity']} x {fmt_en(it['unit_price'])}")
        c.drawRightString(x1, y, fmt_en(it["amount"]))
        y -= 13
    dashed(y + 4)
    y -= 10

    for label, value in [("Items total", amt(inv["subtotal"])),
                         (f"VAT {pct(inv['tax_rate'])}", amt(inv["tax"]))]:
        c.drawString(x0, y, label)
        c.drawRightString(x1, y, value)
        y -= 11
    c.setFont("Helvetica-Bold", 9)
    c.drawString(x0, y, "AMOUNT DUE")
    c.drawRightString(x1, y, amt(inv["total"]))

    return {
        "vendor_name": inv["vendor_name"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": date_e(inv["invoice_date"]),
        "due_date": date_e(inv["due_date"]) if inv["due_date"] else None,
        "currency": cur,
        "subtotal": amt(inv["subtotal"]),
        "tax": amt(inv["tax"]),
        "total": amt(inv["total"]),
        "items": [(it["description"], fmt_en(it["amount"])) for it in inv["line_items"]],
    }


LAYOUTS = {"A": layout_a, "B": layout_b, "C": layout_c, "D": layout_d, "E": layout_e}


def write_pdf(path: Path, layout: str, inv: dict) -> dict:
    size = (80 * mm, receipt_height(inv)) if layout == "E" else A4
    # invariant=1 removes the timestamp and random ID from the PDF,
    # so the same seed produces byte-identical files.
    c = canvas.Canvas(str(path), pagesize=size, invariant=1)
    shown = LAYOUTS[layout](c, inv)
    c.showPage()
    c.save()
    return shown


# ---------------------------------------------------------------------------
# Images: clean render and scan-like noisy copy
# ---------------------------------------------------------------------------
def render_clean(pdf_path: Path, png_path: Path, dpi: int = 150) -> str:
    """Render the PDF to PNG and return its text layer (for the label check)."""
    import pymupdf  # imported here so --pdf-only works without it

    with pymupdf.open(str(pdf_path)) as doc:
        page = doc[0]
        text = page.get_text()
        page.get_pixmap(dpi=dpi).save(str(png_path))
    return text


def make_noisy(png_path: Path, jpg_path: Path, rng: random.Random) -> None:
    img = Image.open(png_path).convert("L")
    # Lower resolution, like a cheap scan or a phone photo.
    scale = rng.uniform(0.7, 0.9)
    img = img.resize((int(img.width * scale), int(img.height * scale)))
    img = img.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=255,
                     resample=Image.Resampling.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.2)))

    np_rng = np.random.default_rng(rng.randrange(2**32))
    arr = np.asarray(img, dtype=np.float32)
    arr = arr * rng.uniform(0.80, 0.95) + rng.uniform(10, 25)   # grey paper, less contrast
    arr += np_rng.normal(0, rng.uniform(6, 16), arr.shape)       # sensor noise
    specks = np_rng.random(arr.shape) < 0.0008                   # dust specks
    arr[specks] = np_rng.uniform(0, 80, specks.sum())
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(jpg_path, quality=rng.randint(35, 65))


def check_text(text: str, shown: dict) -> list[str]:
    """Return the printed values that are missing from the PDF text layer."""
    missing = []
    for key in ["vendor_name", "invoice_number", "invoice_date", "due_date",
                "currency", "subtotal", "tax", "total"]:
        if shown[key] is not None and shown[key] not in text:
            missing.append(f"{key}={shown[key]!r}")
    for desc, amount in shown["items"]:
        for value in (desc, amount):
            if value not in text:
                missing.append(f"item={value!r}")
    return missing


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data")
    p.add_argument("--per-layout", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pdf-only", action="store_true",
                   help="skip images and the text-layer check (quick runs)")
    args = p.parse_args()

    out = Path(args.out)
    manifest = []
    problems = []

    for layout in DEV_LAYOUTS + HELDOUT_LAYOUTS:
        split = "dev" if layout in DEV_LAYOUTS else "heldout"
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)

        for i in range(1, args.per_layout + 1):
            inv_id = f"{layout}-{i:03d}"
            # A string seed is hashed with SHA-512 by random.Random, so this is
            # the same on every machine and every run.
            rng = random.Random(f"{args.seed}-{inv_id}")
            inv = make_invoice(layout, rng)

            pdf = folder / f"{inv_id}.pdf"
            png = folder / f"{inv_id}_clean.png"
            jpg = folder / f"{inv_id}_noisy.jpg"
            label_path = folder / f"{inv_id}.json"

            shown = write_pdf(pdf, layout, inv)
            if not args.pdf_only:
                text = render_clean(pdf, png)
                missing = check_text(text, shown)
                if missing:
                    problems.append(f"{inv_id}: missing {missing}")
                make_noisy(png, jpg, rng)

            label = {"id": inv_id, "layout": layout, "split": split,
                     "fields": to_label(inv)}
            label_path.write_text(json.dumps(label, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
            manifest.append({
                "id": inv_id, "split": split, "layout": layout,
                "pdf": pdf.as_posix(), "clean": png.as_posix(),
                "noisy": jpg.as_posix(), "label": label_path.as_posix(),
                "has_due_date": inv["due_date"] is not None,
                "n_items": len(inv["line_items"]),
            })

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    dev = sum(m["split"] == "dev" for m in manifest)
    held = sum(m["split"] == "heldout" for m in manifest)
    no_due = sum(not m["has_due_date"] for m in manifest)
    print(f"invoices: {len(manifest)} (dev={dev}, heldout={held})")
    print(f"without due date: {no_due}")
    print(f"manifest: {(out / 'manifest.csv').as_posix()}")
    if args.pdf_only:
        print("text-layer check: skipped (--pdf-only)")
    elif problems:
        print(f"text-layer check: FAILED for {len(problems)} invoices")
        for line in problems:
            print("  ", line)
        return 1
    else:
        print("text-layer check: every labelled value was found in its PDF")
    return 0


if __name__ == "__main__":
    sys.exit(main())
