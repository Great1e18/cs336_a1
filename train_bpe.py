import os
import regex as re
from collections import defaultdict, Counter
import json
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
    raw_counts=Counter() #Counter是一个可计数的字典，需要from collections import Counter
    for segment in train_segments:
        words=gpt2_pat.findall(segment)
        for word in words: #只在预分词好的基础上去划分token
            ###注意这个tuple的()要把整个bytes([b]) for b in word.encode("utf-8")都括起来
            raw_counts[tuple(bytes([b]) for b in word.encode("utf-8"))]+=1 #注意字典的key需要是不可变的，所以用tuple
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
    merges=[]
    for _ in range(num_merges):
        if not stats: #所有对都已合并
            break 
        #取出出现次数最多的pair定义为best_pair，若出现次数相同则取字典序较小的
        best_pair=None
        max_pair=-1
        for pair,freq in stats.items():
            if freq>max_pair or (freq==max_pair and pair<best_pair):
                best_pair=pair
                max_pair=freq
        if stats[best_pair]==0:
            break
        merges.append(best_pair)
        new_token=best_pair[0]+best_pair[1]
        relevant_indices=indices[best_pair]
        for idx in relevant_indices:
            word=words_list[idx]
            freq=count_list[idx]
            i=0 #作为下标的记录，用于扫描pair
            while i<=len(word)-2: #这个while要在word里面找到pair
                if word[i]==best_pair[0] and word[i+1]==best_pair[1]:
                    #先把影响到的以前的pair删除
                    if i>0:
                        pre_pair=(word[i-1],word[i])
                        stats[pre_pair]-=freq
                        if stats[pre_pair]==0:
                            del stats[pre_pair]
                    if i<len(word)-2:
                        next_pair=(word[i+1],word[i+2])
                        stats[next_pair]-=freq
                        if stats[next_pair]==0:
                            del stats[next_pair]
                    #修改单词结构
                    word[i]=new_token
                    del word[i+1]
                    #再把新的pair加入进去
                    if i>0:
                        new_pre=(word[i-1],word[i])
                        stats[new_pre]+=freq
                        indices[new_pre].add(idx)
                    if i<len(word)-1:
                        new_next=(word[i],word[i+1])
                        stats[new_next]+=freq
                        indices[new_next].add(idx)
                else: i+=1
        if best_pair in stats: del stats[best_pair]
        if best_pair in indices: del indices[best_pair]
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
    input_path="data/tinystories_sample_5M.txt"
    vocab_size=10000
    special_tokens = ["<|endoftext|>"]
    print(f"开始训练 BPE 分词器 (目标词表大小: {vocab_size})...")
    print("这可能需要几分钟，具体取决于你的 CPU 速度和倒排索引的效率。")
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    out_dir="data/tinystories_sample_5M_train"
    save_tokenizer_file(vocab,merges,out_dir)
if __name__=="__main__":
    main()


            


        

