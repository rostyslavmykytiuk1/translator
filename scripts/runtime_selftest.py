"""Runtime self-test: translation works with only the runtime packages (no PyTorch)."""

import importlib.util

from lightmt.translate import Translator

if __name__ == "__main__":
    assert importlib.util.find_spec("torch") is None, "the runtime should not need PyTorch"
    t = Translator("selftest-model")
    out = t.translate("The cat sees a dog.\n\nBig fish.", to="zh")
    assert out.count("\n") == 2 and out.split("\n")[0], out
    assert t.translate("猫看狗。", to="en")
    print("runtime self-test passed: translation ran without network and without PyTorch")
