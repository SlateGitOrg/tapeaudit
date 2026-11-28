import re

import pytest

from tapeaudit.generate import Pool, generate_pool

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace before asserting on CLI output."""
    return " ".join(_ANSI.sub("", text).split())


@pytest.fixture(scope="session")
def pool() -> Pool:
    return generate_pool(seed=3)
