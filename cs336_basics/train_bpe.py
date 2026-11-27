import heapq
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

if __package__:
    from .tokenizer import MERGES_HEADER, PRETOKEN_PATTERN, BytePair, compile_special_tokens, merge_pair
else:
    from tokenizer import MERGES_HEADER, PRETOKEN_PATTERN, BytePair, compile_special_tokens, merge_pair


@dataclass(frozen=True, slots=True)
class _MergeCandidate:
    count: int
    pair: BytePair

    def __lt__(self, other: "_MergeCandidate") -> bool:
        # heapq 是小顶堆，反向比较以优先取频次和字典序最大的 pair。
        return (self.count, self.pair) > (other.count, other.pair)


def train_bpe(
    input_path: str | Path, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[BytePair]]:
    vocab = {i: bytes([i]) for i in range(256)}
    special_tokens = list(dict.fromkeys(special_tokens))
    num_merges = vocab_size - len(vocab) - len(special_tokens)
    if num_merges < 0:
        raise ValueError("vocab_size must leave room for all bytes and special tokens")

    special_pattern = compile_special_tokens(special_tokens)
    text = Path(input_path).read_text(encoding="utf-8")
    segments = special_pattern.split(text) if special_pattern is not None else (text,)
    word_counts = Counter(match.group() for segment in segments for match in PRETOKEN_PATTERN.finditer(segment))
    frequencies = list(word_counts.values())
    words = [[vocab[byte] for byte in word.encode("utf-8")] for word in word_counts]
    del text, segments, word_counts

    stats: Counter[BytePair] = Counter()
    indices: dict[BytePair, set[int]] = defaultdict(set)
    for index, (word, frequency) in enumerate(zip(words, frequencies, strict=True)):
        for pair in pairwise(word):
            stats[pair] += frequency
            indices[pair].add(index)

    queue = [_MergeCandidate(count, pair) for pair, count in stats.items()]
    heapq.heapify(queue)

    merges = []
    while queue and len(merges) < num_merges:
        candidate = heapq.heappop(queue)
        best_pair = candidate.pair
        if candidate.count != stats[best_pair]:
            continue

        merges.append(best_pair)
        vocab[len(vocab)] = b"".join(best_pair)
        affected = indices[best_pair].copy()
        changed = set()
        for index in affected:
            old_word = words[index]
            new_word = words[index] = merge_pair(old_word, best_pair)
            new_counts = Counter(pairwise(new_word))
            delta = new_counts.copy()
            delta.subtract(pairwise(old_word))

            # 比较整词的计数，只有某个 pair 彻底消失时才删除该词的索引。
            for pair, count_change in delta.items():
                if count_change == 0:
                    continue
                if pair in new_counts:
                    indices[pair].add(index)
                else:
                    indices[pair].remove(index)
                stats[pair] += frequencies[index] * count_change
                changed.add(pair)

        for pair in changed:
            count = stats[pair]
            if count == 0:
                del stats[pair]
                del indices[pair]
            else:
                heapq.heappush(queue, _MergeCandidate(count, pair))

        # 清理因频次变化失效的堆项，限制额外内存占用。
        if len(queue) > max(1024, 2 * len(stats)):
            queue = [_MergeCandidate(count, pair) for pair, count in stats.items()]
            heapq.heapify(queue)

    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    return vocab, merges


def save_tokenizer_file(vocab: dict[int, bytes], merges: list[BytePair], out_dir: str | Path) -> None:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_vocab = {token_id: token.decode("latin-1") for token_id, token in vocab.items()}
    with (directory / "vocab.json").open("w", encoding="utf-8") as file:
        json.dump(json_vocab, file, indent=4)

    # JSON 转义可无损保存换行、回车和旧版分隔符。
    with (directory / "merges.txt").open("w", encoding="utf-8") as file:
        file.write(MERGES_HEADER)
        for pair in merges:
            file.write(json.dumps([token.decode("latin-1") for token in pair]) + "\n")


def main() -> None:
    input_path = "data/TinyStoriesV2-GPT4-train.txt"
    vocab_size = 10000
    special_tokens = ["<|endoftext|>"]
    print(f"开始训练 BPE 分词器 (目标词表大小: {vocab_size})...")
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    save_tokenizer_file(vocab, merges, "data/TinyStoriesV2-GPT4-train")


if __name__ == "__main__":
    main()
