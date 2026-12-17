# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Board: chat with a build through FlagMega's chat CLI (flagmega.serving.chat_cli), unmodified.

    python chat.py --artifact BUILD/decode-s0,BUILD/decode-s1,BUILD/decode-s2 \
        --prefill-artifact BUILD/prefill320-s0,BUILD/prefill320-s1,BUILD/prefill320-s2 \
        --checkpoint TOKENIZER_DIR -p "用三句话介绍一下长城。" -n 128

The chat CLI loads its tokenizer with transformers, which the board image lacks; this script swaps in a
tokenizers + jinja2 tokenizer that renders the checkpoint's chat template the way transformers does. TOKENIZER_DIR
holds tokenizer.json, tokenizer_config.json, chat_template.jinja and config.json of the HF checkpoint. The
prefill set given must be the one holding the program libraries (build.py: the first --prefill-sizes size)."""
import json
import sys
from datetime import datetime
from pathlib import Path


class Tokenizer:
    """The part of a transformers tokenizer the chat CLI uses."""

    def __init__(self, checkpoint):
        import jinja2
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer as Fast
        checkpoint = Path(checkpoint)
        self._tokenizer = Fast.from_file(str(checkpoint / "tokenizer.json"))
        config = json.loads((checkpoint / "tokenizer_config.json").read_text())
        template = checkpoint / "chat_template.jinja"
        self.chat_template = template.read_text() if template.exists() else config.get("chat_template")

        def special(name):
            value = config.get(name)
            return value.get("content") if isinstance(value, dict) else value

        # transformers skips every added token on skip_special_tokens=True, including <think> and </think>.
        self._added = {int(i) for i in config.get("added_tokens_decoder", {})}
        self._special = {name: special(name) for name in ("bos_token", "eos_token", "pad_token", "unk_token")}
        eos = self._special["eos_token"]
        self.eos_token_id = self._tokenizer.token_to_id(eos) if eos else None

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                              sort_keys=sort_keys)

        # The environment transformers renders chat templates in.
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self._template = env.from_string(self.chat_template) if self.chat_template else None

    def encode(self, text, add_special_tokens=False):
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        ids = [i for i in ids if i not in self._added] if skip_special_tokens else list(ids)
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        text = self._template.render(messages=messages, add_generation_prompt=add_generation_prompt, tools=None,
                                     documents=None, **self._special, **kwargs)
        return self.encode(text) if tokenize else text


def load_tokenizer(checkpoint, backend):
    """chat.load_tokenizer's checks and end-of-sequence ids, with the tokenizer above. The HF checkpoint has no
    generation_config.json and its config.json names only <|endoftext|>, so the tokenizer's own end token
    (<|im_end|>, which closes a chat turn) is added."""
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    config = config.get("text_config", config)
    if config.get("vocab_size") != backend.vocab_size:
        raise ValueError("Tokenizer checkpoint and artifact vocabulary sizes differ")
    if config.get("num_hidden_layers") != backend.model.state_config.num_layers:
        raise ValueError("Text serving requires the complete model, not a layer-only artifact")
    tokenizer = Tokenizer(checkpoint)
    generation = checkpoint / "generation_config.json"
    generation = json.loads(generation.read_text()) if generation.exists() else {}
    eos = generation.get("eos_token_id", config.get("eos_token_id", tokenizer.eos_token_id))
    eos = () if eos is None else ((eos,) if isinstance(eos, int) else tuple(eos))
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
        eos += (tokenizer.eos_token_id,)
    return tokenizer, eos


def main(argv=None):
    from flagmega.serving import chat_cli
    chat_cli.load_tokenizer = load_tokenizer
    return chat_cli.main(argv)


if __name__ == "__main__":
    sys.exit(main())
