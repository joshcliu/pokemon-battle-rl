"""The open-sheet reader must accept a Pokémon that legally holds no item."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
preview = pytest.importorskip("mb_public_preview_search")

MOVES = ("acrobatics", "bravebird", "tailwind", "protect")


def view(items):
    team = {
        f"p2: Mon{i}": SimpleNamespace(
            species=f"mon{i}", ability="galewings", item=item, moves=list(MOVES)
        )
        for i, item in enumerate(items)
    }
    return SimpleNamespace(opponent_team=team)


@pytest.mark.parametrize("empty", [None, ""])
def test_empty_item_reads_as_no_item(empty):
    sets = preview.public_sets(view([empty] + ["sitrusberry"] * 5))
    assert [s[2] for s in sets].count(preview.NO_ITEM) == 1


def test_held_items_unchanged():
    items = ["sitrusberry", "focussash", "leftovers", "choicescarf", "lifeorb", "assaultvest"]
    assert sorted(s[2] for s in preview.public_sets(view(items))) == sorted(items)


def test_generated_sheet_omits_missing_item():
    public = preview.public_sets(view([None] + ["sitrusberry"] * 5))
    public = [("talonflame", "galewings", item, moves) for _, _, item, moves in public]
    headers = [s.splitlines()[0] for s in preview.inferred_sheet(public, 0).strip().split("\n\n")]
    assert headers.count("talonflame") == 1
    assert sum(" @ " in h for h in headers) == 5
