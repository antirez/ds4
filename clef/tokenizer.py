# SPDX-License-Identifier: Apache-2.0
"""Use Clef-2's own token boundaries, without importing checkpoint code."""
import json

import tiktoken
from tiktoken.load import load_tiktoken_bpe


class Tokenizer:
    def __init__(self, root):
        config = json.loads((root / "tokenizer_config.json").read_bytes())
        ranks = load_tiktoken_bpe(str(root / "tiktoken.model"))
        specials = {entry["content"]: int(key) for key, entry in config["added_tokens_decoder"].items()}
        if len(ranks) != 248044 or specials.get("<|im_start|>") != 248045:
            raise ValueError("expected the original Clef-2 tokenizer")
        self.encoding = tiktoken.Encoding(
            name="clef-2", pat_str=config["pretokenize_regex"],
            mergeable_ranks=ranks, special_tokens=specials,
        )

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode_ordinary(text)
