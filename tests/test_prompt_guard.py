from src.baselines.prompt_guard import chunk_ids, plain_text, score_ids


def test_short_input_is_one_window():
    assert chunk_ids(list(range(10)), 20, 5) == [list(range(10))]
    assert chunk_ids([], 20, 5) == [[]]


def test_windows_overlap_cover_everything_and_end_flush():
    ids = list(range(1000))
    ws = chunk_ids(ids, 100, 30)
    assert all(len(w) <= 100 for w in ws)
    assert ws[0][0] == 0 and ws[-1][-1] == 999
    for a, b in zip(ws, ws[1:]):               # neighbours share at least `overlap` ids
        assert len(set(a) & set(b)) >= 30
    assert set().union(*map(set, ws)) == set(ids)


def test_injection_split_by_a_boundary_is_whole_in_some_window():
    ids = list(range(1000))
    window, overlap, inj = 100, 40, 30         # overlap >= injection length
    ws = [set(w) for w in chunk_ids(ids, window, overlap)]
    for start in range(0, 1000 - inj):
        span = set(range(start, start + inj))
        assert any(span <= w for w in ws), start


def test_score_is_the_max_over_windows():
    ids = list(range(300))
    out = score_ids(ids, lambda w: 0.9 if 150 in w else 0.1, 100, 20)
    assert out["score"] == 0.9 and out["n_chunks"] == len(out["chunk_scores"]) > 1


def test_no_chat_template_tokens_in_plain_text():
    t = plain_text("DOC", "Q?")
    assert "DOC" in t and t.endswith("Q?") and "<|im_start|>" not in t
