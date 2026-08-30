import os
import json
import numpy as np
from tokenizer import BPETokenizer
def load_trained_tokenizer(vocab_path:str, merges_path:str, special_tokens:list[str]|None=None):
    print(f"正在从 {os.path.dirname(vocab_path)} 加载分词器...")
    #读入并初始化vocab
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_raw = json.load(f) #vocab_raw:dict[int, str]
    vocab = {}
    for k,v in vocab_raw.items():
        new_key = int(k)
        new_value = v.encode("latin-1")
        vocab[new_key] = new_value #vocab:dict[int, bytes]
    #读入并初始化merges
    merges = []
    with open(merges_path, "r", encoding="utf-8") as f:
        for line in f: #默认是f里面的一行
            line = line.rstrip("\n") #先去掉结尾的"\n"
            parts = line.split("||", 1)  # 按 tab 切
            if len(parts)!=2: continue
            p1 = parts[0].encode("latin-1")
            p2 = parts[1].encode("latin-1")
            merges.append((p1,p2)) #merges:list[tuple[bytes,bytes]]
    print(f"成功加载词表，当前词表规模: {len(vocab)}")
    return BPETokenizer(vocab, merges, special_tokens)
def process_dataset(input_txt_path:str, output_bin_path:str, tokenizer:BPETokenizer, chunk_size_mb:int=1): #其中chunk_size_mb是以MB为单位的块大小
    def file_chunk_generator(file_path, size): #按照size大小读入并返回
        with open(file_path, "r", encoding="utf-8") as f:
            chunk = f.read(size)
            while chunk:
                yield chunk #yield可以多次返回
                chunk = f.read(size)
    chunk_size = 1024 * 1024 * chunk_size_mb
    if os.path.exists(output_bin_path):
        os.remove(output_bin_path) #如果本来已经有了，那就把原来的文件删除掉，再生成一个新的
    chunks = file_chunk_generator(input_txt_path, chunk_size) #创建文本块生成器
    token_stream = tokenizer.encode_iterable(chunks)
    #建立一个小缓存(buffer)，每积攒 10 万个 Token 写入一次硬盘
    print(f"使用 encode_iterable 开始流式预处理...")
    total_token = 0
    write_batch_size = 100000
    token_buffer = []
    cnt=1
    with open(output_bin_path, "ab") as f_out: #"ab":以二进制追加模式打开
        for token_id in token_stream:
            token_buffer.append(token_id)
            if len(token_buffer)>=write_batch_size:
                print(cnt)
                cnt+=1
                np_ids = np.array(token_buffer, dtype=np.uint16) #把token ID都转为int16
                f_out.write(np_ids.tobytes())
                total_token += len(token_buffer)
                token_buffer = []
        if token_buffer:
            np_ids = np.array(token_buffer, dtype=np.uint16) #看好了，是把token_buffer存进去
            f_out.write(np_ids.tobytes())
            total_token += len(token_buffer)
            token_buffer = []
    print(f"处理完成！总 Token: {total_token}")
def main():
    BASE_DIR = "data/TinyStoriesV2-GPT4-train"
    input_file = "data/TinyStoriesV2-GPT4-train.txt" 
    output_file = "data/TinyStoriesV2-GPT4-train.bin" 
    vocab_json = os.path.join(BASE_DIR, "vocab.json")
    merges_txt = os.path.join(BASE_DIR, "merges.txt")
    special_tokens = ["<|endoftext|>"]
    tokenizer = load_trained_tokenizer(vocab_json, merges_txt, special_tokens)
    process_dataset(input_file, output_file, tokenizer)
if __name__ == "__main__":
    main()
    
