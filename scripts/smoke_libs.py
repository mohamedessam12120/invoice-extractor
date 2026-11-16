"""Smoke test: verify the PDF and image library APIs we rely on
before writing the invoice generator. Output goes to data/_smoke (gitignored)."""
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT = Path("data/_smoke")
OUT.mkdir(parents=True, exist_ok=True)
pdf_path = OUT / "smoke.pdf"
png_path = OUT / "smoke.png"
noisy_path = OUT / "smoke_noisy.jpg"

# 1. reportlab: write a PDF with a real text layer
c = canvas.Canvas(str(pdf_path), pagesize=A4)
c.setFont("Helvetica", 12)
c.drawString(72, 750, "Invoice No: INV-0001")
c.drawString(72, 730, "Total: 1,234.50 USD")
c.showPage()
c.save()
print("reportlab: wrote", pdf_path)

# 2. pymupdf: read the text layer back, then render the page to an image
with pymupdf.open(str(pdf_path)) as doc:
    page = doc[0]
    text = page.get_text()
    print("pymupdf text layer:", repr(text.strip()))
    pix = page.get_pixmap(dpi=150)
    pix.save(str(png_path))
    print("pymupdf: rendered", png_path, f"{pix.width}x{pix.height}")

# 3. pillow + numpy: rotate, blur, add noise, save as low-quality JPEG
img = Image.open(png_path).convert("L")
img = img.rotate(1.5, expand=True, fillcolor=255)
img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
arr = np.asarray(img, dtype=np.int16)
rng = np.random.default_rng(0)
arr = np.clip(arr + rng.normal(0, 12, arr.shape), 0, 255).astype(np.uint8)
Image.fromarray(arr).save(noisy_path, quality=60)
with Image.open(noisy_path) as check:
    print("pillow/numpy: wrote", noisy_path, check.size)