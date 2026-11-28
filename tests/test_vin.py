import pytest

from tapeaudit import vin


def test_known_vin_is_valid_with_x_check_digit():
    assert vin.check_digit("1M8GDM9AXKP042788") == "X"
    assert vin.is_valid("1M8GDM9AXKP042788")


def test_changing_position_ten_invalidates():
    changed = "1M8GDM9AX" + "L" + "P042788"
    assert not vin.is_valid(changed)
    assert vin.problem(changed).startswith("check digit")


@pytest.mark.parametrize("bad", "IOQ")
def test_forbidden_letters_rejected_anywhere(bad):
    for pos in (0, 5, 12):
        candidate = "1M8GDM9AXKP042788"[:pos] + bad + "1M8GDM9AXKP042788"[pos + 1 :]
        assert not vin.is_valid(candidate)
        assert bad in vin.problem(candidate)


@pytest.mark.parametrize("text", ["", "1M8GDM9AXKP04278", "1M8GDM9AXKP0427888"])
def test_wrong_length_rejected(text):
    assert vin.problem(text) == "length is not 17"


def test_lowercase_and_padding_are_normalised():
    assert vin.is_valid(" 1m8gdm9axkp042788 ")


def test_numeric_check_digit_vin():
    # 11111111111111111 is the classic example whose check digit is 1
    assert vin.check_digit("11111111111111111") == "1"
    assert vin.is_valid("11111111111111111")
