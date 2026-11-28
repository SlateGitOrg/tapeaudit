"""North American VIN validation (17 characters, check digit in position 9)."""

from __future__ import annotations

ALPHABET = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"  # no I, O or Q
_TRANSLIT = {
    **{str(d): d for d in range(10)},
    **dict(zip("ABCDEFGH", range(1, 9), strict=True)),
    **dict(zip("JKLMN", range(1, 6), strict=True)),
    "P": 7,
    "R": 9,
    **dict(zip("STUVWXYZ", range(2, 10), strict=True)),
}
_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)


def check_digit(vin: str) -> str:
    """Return the check digit ('0'-'9' or 'X') the VIN's other characters imply."""
    total = sum(_TRANSLIT[c] * w for c, w in zip(vin.upper(), _WEIGHTS, strict=True))
    remainder = total % 11
    return "X" if remainder == 10 else str(remainder)


def problem(vin: str) -> str | None:
    """Return why the VIN is invalid, or None when it is valid."""
    vin = vin.strip().upper()
    if len(vin) != 17:
        return "length is not 17"
    bad = sorted({c for c in vin if c in "IOQ"})
    if bad:
        return f"contains {','.join(bad)}"
    unknown = sorted({c for c in vin if c not in _TRANSLIT})
    if unknown:
        return f"contains invalid character {','.join(unknown)}"
    if vin[8] != check_digit(vin):
        return f"check digit {vin[8]} does not match {check_digit(vin)}"
    return None


def is_valid(vin: str) -> bool:
    return problem(vin) is None
