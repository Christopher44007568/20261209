#!/usr/bin/env python3
from __future__ import annotations

import tempfile
from array import array
from pathlib import Path

from stringdict import StringDictionary


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="stringdict-demo-") as temporary:
        snapshot = Path(temporary) / "tokens.sd"
        dictionary = StringDictionary(expected_tokens=1024, path=snapshot)

        corpus = "hello\nworld\nhello\n中文\nworld\n".encode("utf-8")
        view = dictionary.encode_bytes(corpus)
        print("encoded IDs:", list(view))
        print("decoded:", [dictionary.decode(identifier) for identifier in view])

        dictionary.delete("hello")
        print("after delete hello:", dictionary.record_info(1))
        print("re-add hello ID/version:", dictionary.add("hello"), dictionary.record_info(1).version)
        dictionary.save()
        dictionary.close()

        restored = StringDictionary.load(snapshot)
        try:
            ids = array("I", [0]) * 5
            count, _ = restored.encode_into(corpus, ids, create=False, workers=2)
            print("restarted encode:", list(ids[:count]))
            print("restarted hello:", restored.decode(restored.get_id("hello")))
            print("memory:", restored.memory_stats())
        finally:
            restored.close()


if __name__ == "__main__":
    main()
