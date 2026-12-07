from qwenputer_mlx import tasks as T


def test_extract_answer_basic():
    assert T.extract_answer("The answer is 42") == 42
    assert T.extract_answer("so 12 + 30 = 42.") == 42
    assert T.extract_answer("-17") == -17
    assert T.extract_answer("1,234,567") == 1234567
    assert T.extract_answer("1,234, and that is all") == 1234  # trailing comma is prose
    assert T.extract_answer("no digits here") is None
    assert T.extract_answer("") is None


def test_extract_answer_takes_last_integer():
    assert T.extract_answer("123 * 4 = 492, final: 492") == 492
    assert T.extract_answer("a 5 then b 7") == 7


def test_make_problem_correct_and_nonnegative_sub():
    import random
    rng = random.Random(0)
    for op in ("add", "sub", "mul"):
        for d in (2, 5, 12):
            p = T.make_problem(rng, op, d)
            a, b = p["a"], p["b"]
            assert len(str(a)) == d and len(str(b)) == d
            assert p["answer"] == {"add": a + b, "sub": a - b, "mul": a * b}[op]
            if op == "sub":
                assert p["answer"] >= 0
            assert str(a) in p["question"] and str(b) in p["question"]


def test_eval_set_deterministic_and_balanced():
    a = T.make_eval_set([2, 3], 6)
    b = T.make_eval_set([2, 3], 6)
    assert a == b and len(a) == 12
    assert [p["op"] for p in a[:6]] == ["add", "sub", "mul"] * 2
    assert {p["digits"] for p in a} == {2, 3}


def test_sampler_seeded():
    s1 = T.ProblemSampler(seed=3).sample(5)
    s2 = T.ProblemSampler(seed=3).sample(5)
    assert s1 == s2
    assert all(p["digits"] in T.TRAIN_LENGTHS for p in s1)


def test_reward():
    p = {"answer": 492}
    assert T.reward(p, "ans 492") == (1.0, True)
    assert T.reward(p, "ans 493") == (0.0, False)
    assert T.reward(p, "ans 492", finished=True, format_bonus=0.1) == (1.1, True)
    assert T.reward(p, "ans 492", finished=False, format_bonus=0.1) == (1.0, True)
    assert T.reward(p, "nothing") == (0.0, False)


def test_heldout_disjoint_from_train():
    assert not set(T.TRAIN_LENGTHS) & set(T.HELDOUT_LENGTHS)
