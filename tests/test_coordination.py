from src.coordination import choose_action

def test_high_reliability_continues():
    assert choose_action(.91).action == "continue"

def test_medium_reliability_validates():
    assert choose_action(.65).action == "monitor_and_validate"

def test_low_reliability_reassigns():
    assert choose_action(.32).action == "consider_reassignment"
