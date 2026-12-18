from itertools import product

from simpleasr.benchmark import edit_distance, normalized_text


def test_normalized_text() -> None:
    assert normalized_text(" Ａ、こんにちは！\n") == "Aこんにちは"


def test_edit_distance_matches_dynamic_programming() -> None:
    def dp(a: str, b: str) -> int:
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            row = [i]
            for j, y in enumerate(b, 1):
                row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
            prev = row
        return prev[-1]

    words = ["".join(w) for n in range(4) for w in product("あa", repeat=n)]
    for a, b in product(words, repeat=2):
        assert edit_distance(a, b) == dp(a, b)
