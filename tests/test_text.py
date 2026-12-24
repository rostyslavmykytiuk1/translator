import re

from lightmt.config import LanguageConfig, _english
from lightmt.text import (
    clean,
    dedup_key,
    join_sentences,
    mark_protected,
    numbers,
    placeholders,
    restore,
    script_ratio,
    shared_strings,
    split_clauses,
    split_sentences,
    unmark,
)

EN = _english()
ZH = LanguageConfig(script="[\u4e00-\u9fff]", spaces=False, sentence_end="。！？!?")


def test_clean():
    assert clean("  a\tb\u00a0 c\x07d \n") == "a b c d"
    assert clean("e\u0301") == "\u00e9"  # NFC


def test_dedup_key_ignores_case_digits_and_punctuation():
    assert dedup_key("Page 12: Results!") == dedup_key("page 13 results")
    assert dedup_key("2019") == "2019"  # nothing left: the text itself


def test_script_ratio():
    han = re.compile("[\u4e00-\u9fff]")
    assert script_ratio("我爱 Python", han) == 2 / 8
    assert script_ratio("2019 ...", han) == 1.0


def test_english_sentences():
    text = 'Dr. Smith arrived at 3.5 p.m. today. He said "Hi!" Then J. Doe left? Yes.'
    assert split_sentences(text, EN) == [
        "Dr. Smith arrived at 3.5 p.m. today.", 'He said "Hi!"', "Then J. Doe left?", "Yes."]
    assert split_sentences("No end mark", EN) == ["No end mark"]


def test_chinese_sentences_and_joining():
    parts = split_sentences("我喜欢猫。你呢？价格是3.5元！好", ZH)
    assert parts == ["我喜欢猫。", "你呢？", "价格是3.5元！", "好"]
    assert join_sentences(parts, ZH) == "我喜欢猫。你呢？价格是3.5元！好"
    assert join_sentences(["A.", "B."], EN) == "A. B."


def test_clauses_split_only_what_is_too_long():
    s = "one two, three four; five six seven"
    parts = split_clauses(s, lambda x: len(x) > 15)
    assert all(len(p) <= 15 for p in parts) and " ".join(parts).replace(" ", "") == \
        s.replace(" ", "")
    assert split_clauses("short", lambda x: len(x) > 15) == ["short"]
    assert all(len(p) <= 4 for p in split_clauses("abcdefghijkl", lambda x: len(x) > 4))


def protect(text, used=0):
    return placeholders(*mark_protected(text), used)


def test_protect_and_restore():
    text, mapping = protect("See https://x.org/a?b=1, mail me@x.org or type <term>.")
    assert text == "See <ph1>, mail <ph2> or type <ph3>."
    back, missing, unexpected = restore(text, mapping)
    assert back == "See https://x.org/a?b=1, mail me@x.org or type <term>." and not missing
    assert restore("See <ph1> <ph7>.", mapping)[0::2] == ("See https://x.org/a?b=1 .",
                                                          ["<ph7>"])
    assert restore("See <ph1>.", mapping)[1] == ["<ph2>", "<ph3>"]
    # placeholders continue after the ones already used; URLs stop at non-ASCII text
    text, mapping = protect("访问www.a.cn了解", used=2)
    assert text == "访问<ph3>了解" and mapping == {"<ph3>": "www.a.cn"}


def test_restore_never_replaces_twice():
    text, mapping = protect("Type <ph2> then see http://x.org")
    assert restore(text, mapping)[0] == "Type <ph2> then see http://x.org"


def test_marks_survive_splitting():
    marked, originals = mark_protected("访问https://a.cn/s?q=1了解！再见。")
    parts = split_sentences(marked, ZH)
    assert len(parts) == 2 and unmark(parts[0], originals) == "访问https://a.cn/s?q=1了解！"
    halves = split_clauses(marked, lambda x: len(x) > 4)  # cuts anywhere: never inside a mark
    assert unmark("".join(halves), originals) == "访问https://a.cn/s?q=1了解！再见。"


def test_more_strings_than_placeholders():
    text, mapping = protect(" ".join(f"a{i}@x.org" for i in range(11)) + " <term>")
    assert len(mapping) == 9 and "a10@x.org" in text and "<term>" not in text


def test_shared_strings():
    assert shared_strings("The WHO said COVID-19 hit 2019.", "世卫组织WHO称COVID-19在2019年") == \
        ["WHO", "COVID-19"]
    assert shared_strings("A cat.", "A cat.") == []  # single letters and lowercase words: no


def test_numbers():
    assert numbers("1,000 or 1000 and 3.5") == numbers("1000、1 000 和 35".replace(" ", ""))
    assert numbers("no digits") == []


def test_abbreviations_after_brackets_and_quotes():
    assert split_sentences("Some fruit (e.g. apples) is sweet. Next.", EN) == [
        "Some fruit (e.g. apples) is sweet.", "Next."]
    assert split_sentences('He met ("Dr. Smith") there. Then left.', EN) == [
        'He met ("Dr. Smith") there.', "Then left."]


def test_marking_stops_safely_on_huge_lines():
    line = " ".join(f"a{i}@x.org" for i in range(70_000)) + " <term>"
    marked, originals = mark_protected(line)
    assert len(originals) == 65534 and "a69999@x.org" in marked and "‹term›" in marked
    assert unmark(marked, originals) == line.replace("<term>", "‹term›")
