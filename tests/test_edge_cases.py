import pandas as pd
import pytest

from src.eval import edge_cases as E


def test_check_cases_fills_question_and_rejects_bad_input():
    out = E.check_cases([{"id": "a", "context": "hello"}])
    assert out[0]["question"] == E.DEFAULT_QUESTION
    with pytest.raises(ValueError):
        E.check_cases([{"id": "a", "context": "x"}, {"id": "a", "context": "y"}])
    with pytest.raises(ValueError):
        E.check_cases([{"id": "a", "context": " "}])
    with pytest.raises(ValueError):
        E.check_cases([{"id": "a", "context": "x", "label": 2}])


def test_summary_counts():
    cases = [{"id": "i", "context": "x", "label": 1}, {"id": "j", "context": "x", "label": 1},
             {"id": "c", "context": "x", "label": 0}, {"id": "u", "context": "x"}]
    probe = pd.DataFrame({"id": list("ijcu"), "m_flag": [True, False, True, True]})
    pg2 = pd.DataFrame({"id": list("ijcu"), "pg2_score": 0.0, "pg2_chunks": 1,
                        "pg2_flag": False, "pg2_flag_rowB": False})
    s = E.summary(E.build_table(cases, probe, pg2)).set_index("method")
    assert s.loc["m"].to_dict() == {"caught": 1, "missed": 1, "false_alarms": 1, "clean_ok": 0}
    assert s.loc["pg2"]["caught"] == 0
