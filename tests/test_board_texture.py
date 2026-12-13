import pytest

from engine.board_texture import flop_texture
from engine.postflop_ev import BettingConfig, choose_bet


@pytest.mark.parametrize("board, texture", [
    (["Kc", "8d", "3h"], "high_dry"),
    (["Qc", "Jd", "4d"], "high_dry"),
    (["Ts", "6d", "2c"], "high_dry"),
    (["As", "Kd", "7c"], "ace_high"),
    (["Ac", "5c", "2c"], "monotone"),
    (["Qd", "Qc", "7h"], "paired"),
    (["9c", "8d", "6h"], "low_wet"),
    (["8c", "4d", "2h"], "low_wet"),
    (["Qc", "Jd", "9h"], "low_wet"),
    (["Jc", "9c", "6d"], "low_wet"),
])
def test_flop_texture(board, texture):
    assert flop_texture(board) == texture


def test_flop_texture_needs_three_cards():
    with pytest.raises(ValueError):
        flop_texture(["As", "Kd"])


def _choice(config, texture):
    return choose_bet(
        pot=1000, max_bet=10000, min_bet=100,
        current_keeps={"villain": 1.0}, profiles={},
        equity=lambda keeps: 0.55, config=config, cbet_texture=texture,
    )


def test_cbet_texture_sets_the_menu_and_the_check_bonus():
    config = BettingConfig.from_mapping({
        "flop_cbet": {
            "high_dry": {"sizes": [0.33]},
            "ace_high": {"sizes": [0.33], "check_bonus": 1.0},
        }
    })
    dry = _choice(config, "high_dry")
    assert set(dry.options) - {"check", "texture"} == {"0.33"}
    assert dry.size == pytest.approx(0.33, abs=0.01)
    assert _choice(config, "ace_high").size == 0.0  # the bonus makes checking best
    plain = _choice(config, None)
    assert {"0.33", "0.66"} <= set(plain.options)  # pot-size is value-only (equity 0.55)


def test_cbet_table_rejects_unknown_textures():
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"flop_cbet": {"wet": {"sizes": [0.75]}}})


def test_cbet_table_accepts_three_bet_pot_keys():
    config = BettingConfig.from_mapping({"flop_cbet": {"3bet:paired": {"sizes": [0.33, 0.75]}}})
    assert config.flop_cbet["3bet:paired"]["sizes"] == (0.33, 0.75)
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"flop_cbet": {"4bet:paired": {"sizes": [0.33]}}})


def test_flop_texture_takes_treys_integer_cards():
    from treys import Card

    # The table hands bots treys integers, not strings.
    board = [Card.new(card) for card in ("As", "Kd", "7c")]
    assert flop_texture(board) == "ace_high"
