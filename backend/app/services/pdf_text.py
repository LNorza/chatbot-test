from dataclasses import dataclass
import re
import unicodedata

from pypdf import PdfReader


# Caracteres de control ASCII que no son salto de línea ni tabulación.
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
# Caracteres Unicode invisibles comunes en PDFs mal exportados.
INVISIBLE_CHARS_RE = re.compile(r"[​‌‍﻿]")


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


def clean_text(text: str) -> str:
    """Normaliza y limpia el texto extraído de un PDF.

    El texto crudo de pypdf puede contener saltos de página (\f), caracteres
    de control, ceros de ancho (zero-width) y espaciado irregular. Esta función
    los elimina para producir texto plano apto para embeddings.
    """
    # Normalización Unicode: convierte variantes de caracteres a su forma canónica.
    text = unicodedata.normalize("NFKC", text)

    # Unificar todos los estilos de salto de línea a \n.
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")

    # Eliminar caracteres invisibles y de control.
    text = INVISIBLE_CHARS_RE.sub("", text)
    text = CONTROL_CHARS_RE.sub("", text)

    # Comprimir cada línea a un solo espacio y descartar líneas vacías.
    lines = []
    for line in text.split("\n"):
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        if normalized:
            lines.append(normalized)

    # Unir líneas en un solo párrafo y colapsar espacios dobles residuales.
    text = " ".join(lines)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def extract_pdf_pages(pdf_path) -> list[ExtractedPage]:
    """Extrae el texto de cada página del PDF, descartando páginas vacías.

    Retorna una lista de ExtractedPage con el texto ya limpio. Si todas las
    páginas están vacías (PDF escaneado sin OCR), retorna lista vacía.
    """
    reader = PdfReader(str(pdf_path))
    pages: list[ExtractedPage] = []

    for index, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(ExtractedPage(page_number=index, text=text))

    return pages
