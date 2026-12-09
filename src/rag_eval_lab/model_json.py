"""Parse the JSON a model replies with.

JSON may spell a character as a UTF-16 escape, and `json.loads` turns a
surrogate pair such as `\\ud83d\\ude00` into one character. A model can also
emit half a pair, e.g. a lone `\\udcac`, and `json.loads` accepts that too, but
the resulting string can't be encoded as UTF-8: sending it on to another model
(the judge) or writing it to a results file fails. Lone surrogates are
replaced with U+FFFD, the Unicode replacement character.
"""

import json
import re
from typing import Any

LONE_SURROGATE = re.compile("[\ud800-\udfff]")
REPLACEMENT_CHARACTER = "�"


def loads(text: str) -> Any:
    """`json.loads`, with every lone surrogate in a string replaced by U+FFFD.

    Raises json.JSONDecodeError like `json.loads`.
    """
    return _clean(json.loads(text))


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return LONE_SURROGATE.sub(REPLACEMENT_CHARACTER, value)
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, dict):
        return {_clean(key): _clean(item) for key, item in value.items()}
    return value
