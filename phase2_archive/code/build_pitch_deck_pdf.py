"""Assemble the rendered 12-slide deck into the required submission PDF."""

from pathlib import Path

from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


ROOT = Path(__file__).parent
SLIDES = ROOT / "tmp" / "slides" / "rendered"
OUTPUT = ROOT / "output" / "pdf" / "phase2_pitch_deck.pdf"
PAGE = (1280, 720)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    deck = canvas.Canvas(str(OUTPUT), pagesize=PAGE)
    deck.setTitle("IndabaX Botswana 2026 Phase 2 Pitch")
    deck.setAuthor("IndabaX Botswana Hackathon Team")
    for number in range(1, 13):
        image = SLIDES / f"slide-{number}.png"
        if not image.exists():
            raise FileNotFoundError(image)
        deck.drawImage(
            ImageReader(str(image)),
            0,
            0,
            width=PAGE[0],
            height=PAGE[1],
            preserveAspectRatio=True,
            mask="auto",
        )
        deck.showPage()
    deck.save()
    print(OUTPUT)


if __name__ == "__main__":
    main()
