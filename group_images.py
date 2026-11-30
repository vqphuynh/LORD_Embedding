import os
from collections import defaultdict
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from pdfrw import PdfReader
from pdfrw.buildxobj import pagexobj
from pdfrw.toreportlab import makerl

INPUT_DIR = "outputs/images"
OUTPUT_DIR = "outputs/images_combined"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ORDER = [
    ("scatter", "m0"),
    ("density", "m0"),
    ("scatter", "m35"),
    ("density", "m35"),
]

# -------------------------------------------------------
# Group files by dataname
# -------------------------------------------------------
groups = defaultdict(dict)

for fname in os.listdir(INPUT_DIR):
    if fname.endswith(".pdf"):
        dataname, plotkind, mvalue = fname[:-4].split("_")
        groups[dataname][(plotkind, mvalue)] = os.path.join(INPUT_DIR, fname)

# -------------------------------------------------------
# Create combined PDFs with right-side m labels
# -------------------------------------------------------
for dataname, files in groups.items():

    if not all(k in files for k in ORDER):
        print(f"Skipping {dataname}: missing plots")
        continue

    output_path = os.path.join(OUTPUT_DIR, f"{dataname}_combined.pdf")
    c = canvas.Canvas(output_path, pagesize=A4)

    page_w, page_h = A4
    slot_h = page_h / 4

    right_margin = 1.2 * cm   # space reserved for text

    for idx, (plotkind, mvalue) in enumerate(ORDER):
        pdf_path = files[(plotkind, mvalue)]

        src = PdfReader(pdf_path)
        page = src.pages[0]

        xobj = pagexobj(page)
        bbox = xobj.BBox
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]

        form = makerl(c, xobj)

        # scale to fit width minus label margin
        scale = min((page_w - right_margin) / width, slot_h / height)

        x = 0
        y = page_h - (idx + 1) * slot_h

        # Draw plot
        c.saveState()
        c.translate(x, y)
        c.scale(scale, scale)
        c.doForm(form)
        c.restoreState()

        # Draw m-label on the right
        m_text = f"m = {mvalue[1:]}"  # "m0" -> "m = 0"
        text_x = page_w - right_margin / 2
        text_y = y + slot_h / 2

        c.saveState()
        c.setFont("Helvetica", 12)
        c.drawCentredString(text_x, text_y, m_text)
        c.restoreState()

    c.showPage()
    c.save()

    print(f"Created: {output_path}")
