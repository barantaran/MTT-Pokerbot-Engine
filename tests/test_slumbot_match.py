from engine.slumbot_match import parse_streets


def test_parse_streets_splits_moves_and_bet_sizes():
    assert parse_streets("b200c/kb300f") == [["b200", "c"], ["k", "b300", "f"]]
    assert parse_streets("b20000c///") == [["b20000", "c"], [], [], []]
    assert parse_streets("f") == [["f"]]
