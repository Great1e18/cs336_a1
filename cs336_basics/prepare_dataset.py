import json
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .tokenizer import MERGES_HEADER, BPETokenizer
else:
    from tokenizer import MERGES_HEADER, BPETokenizer


def load_trained_tokenizer(
    vocab_path: str | Path, merges_path: str | Path, special_tokens: list[str] | None = None
) -> BPETokenizer:
    with Path(vocab_path).open(encoding="utf-8") as file:
        vocab = {int(token_id): token.encode("latin-1") for token_id, token in json.load(file).items()}

    with Path(merges_path).open(encoding="utf-8") as file:
        first_line = next(file, "")
        if first_line == MERGES_HEADER:
            pairs = (json.loads(line) for line in file)
        else:
            legacy_lines = chain((first_line,), file)
            pairs = (line.rstrip("\n").split("||", 1) for line in legacy_lines if "||" in line)
        merges = [(a.encode("latin-1"), b.encode("latin-1")) for a, b in pairs]
    return BPETokenizer(vocab, merges, special_tokens)


def process_dataset(
    input_txt_path: str | Path,
    output_bin_path: str | Path,
    tokenizer: BPETokenizer,
    chunk_size_mb: int = 1,
) -> None:
    """流式编码语料，并在完整写入后更新 uint16 数据集。"""
    chunk_size = 1024 * 1024 * chunk_size_mb
    if chunk_size <= 0:
        raise ValueError("chunk_size_mb must be positive")
    if any(not 0 <= token_id <= np.iinfo(np.uint16).max for token_id in tokenizer.vocab):
        raise ValueError("token IDs must fit in uint16")

    output_path = Path(output_bin_path)
    total_tokens = 0
    with Path(input_txt_path).open(encoding="utf-8") as source, TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        with temporary_path.open("wb") as output:
            chunks = iter(lambda: source.read(chunk_size), "")
            token_stream = tokenizer.encode_iterable(chunks)
            while token_batch := list(islice(token_stream, 100_000)):
                output.write(np.asarray(token_batch, dtype=np.uint16).tobytes())
                total_tokens += len(token_batch)
        temporary_path.replace(output_path)
    print(f"处理完成！总 Token: {total_tokens}")


def main() -> None:
    tokenizer_dir = Path("data/TinyStoriesV2-GPT4-train")
    tokenizer = load_trained_tokenizer(tokenizer_dir / "vocab.json", tokenizer_dir / "merges.txt", ["<|endoftext|>"])
    process_dataset(tokenizer_dir.with_suffix(".txt"), tokenizer_dir.with_suffix(".bin"), tokenizer)


if __name__ == "__main__":
    main()
