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
    seg = _Segment(["<2zh>"], {"<ph1>": "https://a.org"}, [], "see https://a.org 12")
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
