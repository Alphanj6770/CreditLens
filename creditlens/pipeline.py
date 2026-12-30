"""Document bytes -> observations. Pure function run in an isolated worker."""
import io

import pymupdf
from PIL import Image

from . import labels, ocr
from .policy import POLICIES

MAX_BYTES, MAX_PAGES, MAX_PIXELS, MAX_POINTS = 5_000_000, 1, 12_000_000, 2000
SCALE = 2.0
VERSION = "pipeline-1"


class BadDocument(ValueError):
    """Permanent: retrying will not help."""


def load(doc: bytes) -> Image.Image:
    if len(doc) > MAX_BYTES:
        raise BadDocument("FILE_TOO_LARGE")
    if doc.startswith(b"%PDF-"):
        try:
            with pymupdf.open(stream=doc, filetype="pdf") as d:
                if d.needs_pass:
                    raise BadDocument("ENCRYPTED_PDF")
                if not 1 <= d.page_count <= MAX_PAGES:
                    raise BadDocument("TOO_MANY_PAGES")
                if max(d[0].rect.width, d[0].rect.height) > MAX_POINTS:
                    raise BadDocument("PAGE_TOO_LARGE")
            return ocr.render(doc, SCALE)
        except BadDocument:
            raise
        except Exception as e:
            raise BadDocument("CORRUPT_PDF") from e
    if doc.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        try:
            img = Image.open(io.BytesIO(doc), formats=("PNG", "JPEG"))
            if img.width * img.height > MAX_PIXELS:
                raise BadDocument("IMAGE_TOO_LARGE")
            return img.convert("RGB")
        except BadDocument:
            raise
        except Exception as e:
            raise BadDocument("CORRUPT_IMAGE") from e
    raise BadDocument("UNSUPPORTED_TYPE")


def extract(doc: bytes, policy_id: str) -> dict:
    policy = POLICIES[policy_id]
    img = load(doc)
    obs, where = labels.extract(ocr.read(img, SCALE), policy)
    calls = labels.retry(img, SCALE, obs, where, policy)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return {"observations": obs, "page_png": buf.getvalue(),
            "page_size": [img.width / SCALE, img.height / SCALE],
            "meta": {"pipeline": VERSION, "ocr": ocr.version(), "retry_calls": calls}}
