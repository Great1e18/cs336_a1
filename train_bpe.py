import os
import regex as re
from collections import defaultdict, Counter
import json
import heapq
def train_bpe(input_path:str|os.PathLike,vocab_size:int,special_tokens:list[str]):
    vocab={i:bytes([i]) for i in range(256)} #初始化词表
    num_merges=vocab_size-256-len(special_tokens) #计算要新加入多少tokens
    with open(input_path,"r",encoding="utf-8") as f:
        text=f.read() #把训练文集读进来,记得加括号f.read()
    if special_tokens:
        ##把special_tokens从文集里面删除
        # 在正则中，| 表示“或”，这行代码将多个特殊 token 用 | 连接，形成一个匹配任一 token 的正则模式。
        special_regex = "|".join(re.escape(t) for t in special_tokens)
        # 使用 re.split 进行分割。关键是使用捕获组 `(...)`，这样特殊 Token 本身也会被保留在结果列表中。
        parts = re.split(f"({special_regex})", text)
        # 过滤掉从 parts 中提取出的特殊 Token 本身，只保留用于 BPE 训练的普通文本片段。
        # text = "Hello World World<|endoftext|>Hello happy happy<|endoftext|>!"
        # train_segments =  ['Hello World World', 'Hello happy happy', '!']
        train_segments = [p for p in parts if p not in special_tokens]
    else:
        train_segments=[text] #把训练文集放到一个list里面
    ##做预分词
    gpt2_pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    #这个gpt2_pat是一种预分词机制，先存下来，后面用
    # 优化后的预分词与计数代码
    raw_counts = Counter()
    word_cache = {}  # 缓存已经拆分过的单词，极大减少重复计算

    for segment in train_segments:
        words = gpt2_pat.findall(segment)
        for word in words:
            if word not in word_cache:
                # 1. 直接 encode 成 UTF-8 bytes
                b_word = word.encode("utf-8")
                # 2. 利用切片 b_word[i:i+1] 直接拿到单字节 bytes，省去 bytes([b]) 的构造开销
                # 3. 存入缓存
                word_cache[word] = tuple(b_word[i:i+1] for i in range(len(b_word)))
            
            # 直接使用缓存好的 tuple key 进行计数
            raw_counts[word_cache[word]] += 1
            #注意for b in word.encode("utf-8")中：比如word是“你好”，那word.encode("utf-8")是b'\xe4\xbd\xa0\xe5\xa5\xbd'
            #而b每次取出一个字节，所以会有6个b
    words_list=[]
    count_list=[]
    for word_tuple,freq in raw_counts.items():
        words_list.append(list(word_tuple)) ###注意这里要把word_tuple从tuple转变为list，这样下面才能修改！！！
        count_list.append(freq) #这里word_tuple和freq一一对应 ##这玩意下面用哪里了？？
    stats=defaultdict(int) #defaultdict是dict的加强版，如写stats['a'] += 1时如果a还没有创建，那就会先创建一个，再加
    #结构：{(byte_a, byte_b): frequency} 记录每个pair的出现次数
    indices=defaultdict(set) #set是不重复，无序的数组
    #存储pair指向words_list里面存这个pair的下标组成的集合。应用于更新字典的时候
    for idx,word in enumerate(words_list):
        freq=count_list[idx]
        for i in range(len(word)-1):
            pair=(word[i],word[i+1])
            stats[pair]+=freq
            indices[pair].add(idx) #标注第idx个词里面有这个pair
    # 优先队列 (小顶堆，频率取负数)
    pq = []
    for pair, freq in stats.items():
        heapq.heappush(pq, (-freq, pair))

    merges = []

    for _ in range(num_merges):
        best_pair = None
        
        while pq:
            neg_freq, pair = heapq.heappop(pq)
            current_freq = -neg_freq
            if pair in stats and current_freq == stats[pair]:
                best_pair = pair
                break
                
        if best_pair is None or stats.get(best_pair, 0) == 0:
            break
            
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        
        relevant_indices = list(indices[best_pair])
        
        # 清除 best_pair 的全局记录
        del stats[best_pair]
        del indices[best_pair]
        
        for idx in relevant_indices:
            word = words_list[idx]
            freq = count_list[idx]
            i = 0
            while i <= len(word) - 2:
                if word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                    # 1. 扣除旧 pair 的影响并维护索引
                    if i > 0:
                        pre_pair = (word[i-1], word[i])
                        stats[pre_pair] -= freq
                        indices[pre_pair].discard(idx)
                        if stats[pre_pair] <= 0:
                            del stats[pre_pair]
                        else:
                            heapq.heappush(pq, (-stats[pre_pair], pre_pair))
                            
                    if i < len(word) - 2:
                        next_pair = (word[i+1], word[i+2])
                        stats[next_pair] -= freq
                        indices[next_pair].discard(idx)
                        if stats[next_pair] <= 0:
                            del stats[next_pair]
                        else:
                            heapq.heappush(pq, (-stats[next_pair], next_pair))
                            
                    # 2. 替换为新 Token
                    word[i] = new_token
                    del word[i+1]
                    
                    # 3. 增加新产生的 pair 并维护索引
                    if i > 0:
                        new_pre = (word[i-1], word[i])
                        stats[new_pre] += freq
                        indices[new_pre].add(idx)
                        heapq.heappush(pq, (-stats[new_pre], new_pre))
                        
                    if i < len(word) - 1:
                        new_next = (word[i], word[i+1])
                        stats[new_next] += freq
                        indices[new_next].add(idx)
                        heapq.heappush(pq, (-stats[new_next], new_next))
                else:
                    i += 1
    #合并了num_merges轮之后要记录
    for pair in merges: #循环里面做了merges.append(best_pair)
        new_id=len(vocab)
        vocab[new_id]=pair[0]+pair[1]
    #最后把special_token加进词表
    for s_t in special_tokens:
        vocab[len(vocab)]=s_t.encode("utf-8")
    return vocab,merges
def save_tokenizer_file(vocab,merges,out_dir):
    os.makedirs(out_dir, exist_ok=True)
    json_vocab={}
    for k,v in vocab.items():
        ##注意用latin-1来转换字节
        json_vocab[k]=v.decode("latin-1") #如果直接用utf-8来decode，那会出现很多乱码
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(json_vocab, f, indent=4)
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        for p1, p2 in merges:
            ##注意用latin-1来转换字节
            s1 = bytes(p1).decode("latin-1")
            s2 = bytes(p2).decode("latin-1")
            f.write(f"{s1}||{s2}\n")
def main():
    input_path="data/TinyStoriesV2-GPT4-train.txt"
    vocab_size=10000
    special_tokens = ["<|endoftext|>"]
    print(f"开始训练 BPE 分词器 (目标词表大小: {vocab_size})...")
    print("这可能需要几分钟，具体取决于你的 CPU 速度和倒排索引的效率。")
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    out_dir="data/TinyStoriesV2-GPT4-train"
    save_tokenizer_file(vocab,merges,out_dir)
if __name__=="__main__":
    main()


            


        

