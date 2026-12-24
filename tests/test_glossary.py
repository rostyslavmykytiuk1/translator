import pytest

from lightmt.config import LanguageConfig, _english
from lightmt.glossary import Entry, Glossary, load_glossary, term_found

EN = _english()
ZH = LanguageConfig(script="[\u4e00-\u9fff]", spaces=False, sentence_end="。！？")


def test_load_glossary(tmp_path):
    f = tmp_path / "g.tsv"
    f.write_text("# comment\ncredit card\t信用卡\n\nAcme Ltd.\t艾克米公司\texact\n")
    assert load_glossary(f) == [Entry("credit card", "信用卡"),
                                Entry("Acme Ltd.", "艾克米公司", exact=True)]
    f.write_text("only one column\n")
    with pytest.raises(ValueError, match="line 1"):
        load_glossary(f)
    f.write_text("a\tb\tsometimes\n")
    with pytest.raises(ValueError, match="exact"):
        load_glossary(f)


def test_longest_match_first_any_case_whole_words():
    g = Glossary([Entry("card", "卡"), Entry("credit card", "信用卡"), Entry("cat", "猫")])
    text, matches = g.apply("My Credit  Card and a concatenation.", "en", EN)
    assert text == "My Credit  Card and a concatenation."
    assert [m.target for m in matches] == ["信用卡"]  # "cat" inside a word does not count


def test_languages_without_spaces_match_substrings():
    g = Glossary([Entry("credit card", "信用卡")])
    _, matches = g.apply("我的信用卡丢了", "zh", ZH)
    assert [m.target for m in matches] == ["credit card"]


def test_exact_entries_become_placeholders():
    g = Glossary([Entry("Acme Ltd.", "艾克米公司", exact=True), Entry("card", "卡")])
    text, matches = g.apply("Acme Ltd. sent a card to Acme Ltd.", "en", EN, used=1)
    assert text == "<ph2> sent a card to <ph3>"
    assert [(m.target, m.exact, m.placeholder) for m in matches] == [
        ("艾克米公司", True, "<ph2>"), ("卡", False, ""), ("艾克米公司", True, "<ph3>")]


def test_term_found_allows_word_forms_only_where_configured():
    assert term_found("credit card", "She lost both credit cards.", EN)
    assert not term_found("credit card", "She lost her card.", EN)
    no_forms = LanguageConfig(script="[a-z]", word_forms=False)
    assert not term_found("card", "two cards", no_forms)
    assert term_found("card", "one Card.", no_forms)
    assert term_found("信用卡", "我的信用卡", ZH)


def test_terms_with_capitals_match_only_as_written():
    g = Glossary([Entry("US", "美国", exact=True), Entry("credit card", "信用卡")])
    text, matches = g.apply("Tell us about the US and my Credit Card.", "en", EN)
    assert text == "Tell us about the <ph1> and my Credit Card."
    assert [m.target for m in matches] == ["美国", "信用卡"]


def test_glossary_file_with_byte_order_mark(tmp_path):
    f = tmp_path / "g.tsv"
    f.write_bytes("\ufeff# made in a spreadsheet\ninvoice\t发票\n".encode())
    assert load_glossary(f) == [Entry("invoice", "发票")]


def test_terms_ending_in_punctuation_are_found():
    assert term_found("Acme Inc.", "We met Acme Inc. today", EN)


def test_capitalized_headwords_match_any_case():
    g = Glossary([Entry("Invoice", "发票")])
    assert [m.target for m in g.apply("Send the invoice.", "en", EN)[1]] == ["发票"]


def test_case_rules_per_word_and_for_exact_entries():
    g = Glossary([Entry("Go", "去", exact=True), Entry("New York", "纽约"),
                  Entry("invoice", "发票", exact=True)])
    assert g.apply("I go home.", "en", EN) == ("I go home.", [])
    assert [m.target for m in g.apply("we love new york", "en", EN)[1]] == ["纽约"]
    text, matches = g.apply("Invoice due, invoice paid.", "en", EN)
    assert text == "<ph1> due, <ph2> paid." and len(matches) == 2


def test_exact_entries_with_long_capitals():
    g = Glossary([Entry("ßa", "x", exact=True)])
    assert g.apply("ßa und Sa", "en", EN)[0] == "<ph1> und Sa"
    assert g.apply("SSa", "en", EN)[0] == "<ph1>"


def test_turkish_dotless_i_and_entries_without_letters():
    g = Glossary([Entry("ırmak", "河", exact=True), Entry("+++", "加")])
    assert g.apply("Irmak and ırmak", "en", EN)[0] == "<ph1> and <ph2>"
    assert [m.target for m in g.apply("a +++ b", "en", EN)[1]] == ["加"]
