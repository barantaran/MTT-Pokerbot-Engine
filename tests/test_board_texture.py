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


def test_check_bonus_fades_against_stations():
    config = BettingConfig.from_mapping({
        "flop_cbet": {"ace_high": {"sizes": [0.33], "check_bonus": 1.0}},
        "cbet_bonus_fade": 0.2,
    })
    unknown = choose_bet(
        pot=1000, max_bet=10000, min_bet=100,
        current_keeps={"villain": 1.0}, profiles={},
        equity=lambda keeps: 0.55, config=config, cbet_texture="ace_high",
    )
    assert unknown.size == 0.0  # full bonus: checks
    station = {"villain": {"continue_vs_bet": 0.95, "faced_bets": 400}}
    vs_station = choose_bet(
        pot=1000, max_bet=10000, min_bet=100,
        current_keeps={"villain": 1.0}, profiles=station,
        equity=lambda keeps: 0.55, config=config, cbet_texture="ace_high",
    )
    assert vs_station.check_ev == pytest.approx(0.55 * 1000 * config.check_realization)
    few_hands = {"villain": {"continue_vs_bet": 0.95, "faced_bets": 5}}
    from engine.postflop_ev import check_bonus_scale
    assert 0.0 < check_bonus_scale(["villain"], few_hands, config) < 1.0


def test_full_menu_returns_against_a_clear_station():
    config = BettingConfig.from_mapping({
        "sizes": [0.33, 0.66],
        "flop_cbet": {"high_dry": {"sizes": [0.33]}},
        "cbet_bonus_fade": 0.2,
    })
    station = {"villain": {"continue_vs_bet": 0.95, "faced_bets": 400}}
    choice = choose_bet(
        pot=1000, max_bet=10000, min_bet=100,
        current_keeps={"villain": 1.0}, profiles=station,
        equity=lambda keeps: 0.7, config=config, cbet_texture="high_dry",
    )
    assert "0.66" in choice.options
