import json

import pytest

from lightmt.translate import Translator, _Segment, main


def test_lines_and_blank_lines_are_kept(exported):
    t = Translator(exported)
    out = t.translate("The cat sees a dog. Red fish eats.\n\n   \nOld moon.", to="zh")
    lines = out.split("\n")
    assert len(lines) == 4 and lines[1] == "" and lines[2] == "   "
    assert lines[0] and lines[3]
    assert t.translate("", to="en") == ""


def test_both_directions_and_wrong_target(exported):
    t = Translator(exported)
    assert t.translate("猫看狗。", to="en")
    with pytest.raises(ValueError, match="not to 'fr'"):
        t.translate("x", to="fr")


def test_warnings(exported):
    t = Translator(exported)
    r = t.translate_with_report("猫看狗。", to="zh")
    assert r.warnings and "already looks like 'zh'" in r.warnings[0]
    seg = _Segment(["<2zh>"], {"<ph1>": "https://a.org"}, [], "see https://a.org 12", "zh")
    text, warnings = t._finish(seg, (t.sp.encode("看 <ph1>", out_type=str), True), "zh")
    assert "https://a.org" in text
    assert any("length limit" in w for w in warnings) and any("numbers" in w for w in warnings)
    text, warnings = t._finish(seg, (t.sp.encode("看", out_type=str), False), "zh")
    assert any("lost in translation" in w for w in warnings)


def test_long_sentences_are_split(exported):
    t = Translator(exported)
    t.max_tokens = 8
    out = t.translate_with_report("cat dog bird fish, tree house river stone, cloud rain sun "
                                  "moon star book.", to="zh")
    assert out.text


def test_command_line(exported, tmp_path, capsys):
    src = tmp_path / "in.txt"
    src.write_text("Cat sees dog.\n\nBig fish.\n")
    main(["--model", str(exported), "--to", "zh", "--input", str(src),
          "--output", str(tmp_path / "out.txt")])
    out = (tmp_path / "out.txt").read_text()
    assert out.count("\n") == 3 and out.split("\n")[1] == ""
    settings = json.loads((exported / "settings.json").read_text())
    assert settings["lang"] == "zh" and settings["tags"] == {"en": "<2en>", "zh": "<2zh>"}


def echo(t):
    """Make the translator copy its input, to test everything around the model."""
    t._run = lambda segments, beam: [(s.pieces[1:], False) for s in segments]
    return t


def test_urls_are_protected_before_sentences_are_split(exported):
    t = echo(Translator(exported))
    url = "https://example.com/search?q=test&id=5"
    out = t.translate_with_report(f"详情请访问{url}了解更多。第二句！", to="en")
    assert out.text == f"详情请访问{url}了解更多。 第二句！"  # joined as English: a space
    long = "see " + ", ".join(f"item{i}" for i in range(80)) + " at https://example.com/a,b"
    t.max_tokens = 20
    assert "https://example.com/a,b" in t.translate(long, to="zh")


def test_input_language_warning_counts_only_letters_of_one_script(exported):
    import re

    t = Translator(exported)
    assert t._looks_like("猫看狗", "zh") and not t._looks_like("The cat.", "zh")
    t._scripts["zh"] = re.compile("[A-Za-zÀ-ÖØ-öø-ÿ]")  # a Latin script that includes English
    assert not t._looks_like("Hello world", "zh") and not t._looks_like("Hello world", "en")


def test_every_url_of_a_long_line_survives(exported):
    t = echo(Translator(exported))
    line = "".join(f"第{i}句见https://a.cn/{i}?b={i}。" for i in range(11))
    out = t.translate_with_report(line, to="en")
    assert all(f"https://a.cn/{i}?b={i}" in out.text for i in range(11))
    assert not [w for w in out.warnings if "lost" in w]


def test_invented_placeholders_are_removed_with_a_warning(exported):
    t = Translator(exported)
    t._run = lambda segments, beam: [(s.pieces[1:] + ["<ph7>"], False) for s in segments]
    out = t.translate_with_report("猫看狗。", to="en")
    assert "<ph7>" not in out.text and any("did not have" in w for w in out.warnings)
