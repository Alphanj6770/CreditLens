"""Tesseract wrapper. All boxes are [x0, y0, x1, y1] in page points, top-left origin."""
import csv
import io
import os
import shutil
import subprocess
from functools import lru_cache

import pymupdf
from PIL import Image


class OcrError(RuntimeError):
    """Infrastructure failure. Must never be reported as missing evidence."""


@lru_cache
def binary() -> str:
    for c in (os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"),
              r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        if c and os.path.exists(c):
            return c
    raise OcrError("Tesseract not found; install it or set TESSERACT_CMD")


@lru_cache
def version() -> str:
    out = subprocess.run([binary(), "--version"], capture_output=True, text=True)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def render(pdf: bytes, scale: float, page: int = 0) -> Image.Image:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        pix = doc[page].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def read(img: Image.Image, scale: float, psm: int = 6, origin=(0.0, 0.0), timeout=60) -> list[dict]:
    """OCR an image rendered at `scale` px/pt whose top-left sits at `origin` points."""
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=1)
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    try:
        r = subprocess.run(
            [binary(), "stdin", "stdout", "-l", "eng", "--psm", str(psm),
             "--dpi", str(int(72 * scale)), "tsv"],
            input=buf.getvalue(), capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        raise OcrError("Tesseract timed out") from e
    if r.returncode:
        raise OcrError(f"Tesseract exited with {r.returncode}")
    words = []
    for row in csv.DictReader(io.StringIO(r.stdout.decode("utf-8", "replace")),
                              delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (row.get("text") or "").strip()
        if row["level"] != "5" or not text:
            continue
        x, y, w, h = (int(row[k]) / scale for k in ("left", "top", "width", "height"))
        ox, oy = origin
        words.append({"text": text, "conf": float(row["conf"]),
                      "box": [round(v, 2) for v in (ox + x, oy + y, ox + x + w, oy + y + h)]})
    return words


def crop(img: Image.Image, scale: float, box) -> tuple[Image.Image, tuple]:
    """Crop a point-space box out of a rendered image, clipped to the page."""
    x0, y0 = max(0, int(box[0] * scale)), max(0, int(box[1] * scale))
    x1, y1 = min(img.width, int(box[2] * scale)), min(img.height, int(box[3] * scale))
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("empty crop")
    return img.crop((x0, y0, x1, y1)), (x0 / scale, y0 / scale)


def native_words(pdf: bytes, page: int = 0) -> list[dict]:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return [{"text": w[4], "conf": 100.0, "box": [round(v, 2) for v in w[:4]]}
                for w in doc[page].get_text("words")]
