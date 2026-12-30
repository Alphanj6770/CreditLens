"""Strict normalisation. Anything ambiguous raises ParseError; nothing is guessed."""
import re
from datetime import date, datetime

PARSER_VERSION = "parse-1"


class ParseError(ValueError):
    pass


_WESTERN = r"\d{1,3}(?:,\d{3})+"
_INDIAN = r"\d{1,2}(?:,\d{2})*,\d{3}"
_MONEY = re.compile(
    rf"^(?P<sign>[+-])?\s*(?:₹|INR|Rs\.?)?\s*(?P<sign2>[+-])?"
    rf"(?P<int>{_WESTERN}|{_INDIAN}|\d+)(?:\.(?P<frac>\d{{2}}))?$",
    re.I,
)


def money(raw: str) -> int:
    """Parse rupees to integer paise. Accepts 1,23,456.78 and 123,456.78."""
    m = _MONEY.match(raw.strip().replace("\u2212", "-"))
    if not m or (m["sign"] and m["sign2"]):
        raise ParseError(f"not an amount: {raw!r}")
    paise = int(m["int"].replace(",", "")) * 100 + int(m["frac"] or 0)
    return -paise if "-" in (m["sign"], m["sign2"]) else paise


def day(raw: str, dayfirst: bool | None = True) -> str:
    """Return an ISO date. dayfirst=None means the locale is unknown."""
    s = re.sub(r"\s+", " ", raw.strip())
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d-%b-%Y", "%d %B %Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$", s)
    if not m:
        raise ParseError(f"not a date: {raw!r}")
    a, b, y = map(int, m.groups())
    if dayfirst is None:
        if a <= 12 and b <= 12 and a != b:
            raise ParseError(f"ambiguous day/month: {raw!r}")
        dayfirst = b <= 12
    try:
        return (date(y, b, a) if dayfirst else date(y, a, b)).isoformat()
    except ValueError as e:
        raise ParseError(str(e)) from None


def reference(raw: str) -> str:
    """Identifiers stay strings so leading zeroes survive."""
    s = raw.strip()
    if not re.fullmatch(r"[A-Z]{0,4}-?\d{4,}", s):
        raise ParseError(f"not a reference: {raw!r}")
    return s


def name(raw: str) -> str:
    s = re.sub(r"[^\w]+", " ", raw.casefold()).strip()
    if not re.search(r"\w{2}", s):
        raise ParseError(f"not a name: {raw!r}")
    return s


PARSERS = {"money": money, "day": day, "reference": reference, "name": name}


def rupees(paise: int) -> str:
    return f"{'-' if paise < 0 else ''}{abs(paise) // 100:,}.{abs(paise) % 100:02d}"
