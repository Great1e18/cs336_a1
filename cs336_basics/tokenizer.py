from collections.abc import Iterable, Iterator
from itertools import pairwise
from typing import TypeAlias

import regex as re

PRETOKEN_PATTERN = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
MERGES_HEADER = "# cs336-bpe-merges-v2\n"

BytePair: TypeAlias = tuple[bytes, bytes]


def compile_special_tokens(tokens: Iterable[str]) -> re.Pattern | None:
    ordered = sorted(set(tokens), key=lambda token: (-len(token), token))
    if "" in ordered:
        raise ValueError("special tokens must be non-empty")
    return re.compile("|".join(map(re.escape, ordered))) if ordered else None


def merge_pair(parts: list[bytes], pair: BytePair) -> list[bytes]:
    """从左到右合并互不重叠的匹配。"""
    merged = []
    combined = pair[0] + pair[1]
    i = 0
    while i < len(parts):
        if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
            merged.append(combined)
            i += 2
        else:
            merged.append(parts[i])
            i += 1
    return merged


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[BytePair],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.bytes_to_id = {token: token_id for token_id, token in vocab.items()}
        self.merges = {pair: rank for rank, pair in enumerate(merges)}
        self.special_regex = compile_special_tokens(special_tokens or ())
        self._special_lookahead = max(map(len, special_tokens or ()), default=1) - 1

    def _encode_pretoken(self, word: str) -> Iterator[int]:
        parts = [bytes([byte]) for byte in word.encode("utf-8")]
        while len(parts) >= 2:
            candidates = (pair for pair in pairwise(parts) if pair in self.merges)
            best_pair = min(candidates, key=self.merges.__getitem__, default=None)
            if best_pair is None:
                break
            parts = merge_pair(parts, best_pair)
        yield from map(self.bytes_to_id.__getitem__, parts)

    def _encode_segment(self, text: str) -> Iterator[int]:
        for match in PRETOKEN_PATTERN.finditer(text):
            yield from self._encode_pretoken(match.group())

    def encode_text_segment(self, text: str) -> list[int]:
        """编码不包含特殊 token 的普通文本。"""
        return list(self._encode_segment(text))

    def encode(self, text: str) -> list[int]:
        tokens = []
        start = 0
        if self.special_regex is not None:
            for match in self.special_regex.finditer(text):
                tokens.extend(self._encode_segment(text[start : match.start()]))
                tokens.append(self.bytes_to_id[match.group().encode("utf-8")])
                start = match.end()
        tokens.extend(self._encode_segment(text[start:]))
        return tokens

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8", errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """流式编码文本，保留跨文本块的预分词和特殊 token 边界。"""
        pending = ""
        for chunk in iterable:
            pending += chunk
            # 尾部可能出现更长的特殊 token，等后续字符到达再判断。
            safe_end = max(0, len(pending) - self._special_lookahead)
            start = 0
            if self.special_regex is not None:
                for match in self.special_regex.finditer(pending):
                    if match.start() >= safe_end:
                        break
                    yield from self._encode_segment(pending[start : match.start()])
                    yield self.bytes_to_id[match.group().encode("utf-8")]
                    start = match.end()

            # 末尾的预分词仍可能增长，或重组为 "'ll" 一类缩写。
            previous = current = None
            for match in PRETOKEN_PATTERN.finditer(pending, start, max(start, safe_end)):
                if previous is not None:
                    yield from self._encode_pretoken(previous.group())
                previous, current = current, match
            first_pending = previous if previous is not None else current
            if first_pending is not None:
                start = first_pending.start()
            pending = pending[start:]

        if pending:
            yield from self.encode(pending)
