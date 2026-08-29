import regex as re
from collections.abc import Iterable
class BPETokenizer:
    def __init__(self,vocab:dict[int,bytes],merges:list[tuple[bytes,bytes]],special_tokens:list[str]|None=None):
        self.vocab=vocab
        self.bytes_to_id={b:id for id,b in vocab.items()} #用于encode时给byte找ID
        self.merges={pair:i for i,pair in enumerate(merges)}
        if special_tokens:
            sorted_special = sorted(special_tokens, key=len, reverse=True) #reverse=True:长度从长到短排序
            special_str = "|".join(re.escape(t) for t in sorted_special) #使用 re.escape 确保标记中的特殊字符（如 | 或 [ ）被当作普通字符处理
            self.special_regex = re.compile(special_str) #special_str是一个把special_token用"|"连接起来的字符串
        else:
            self.special_regex = None
        self.gpt2_pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    def encode_text_segment(self,text:str)->list[int]: #这个函数是处理没有special_token的文段的
        #先做预分词。例如："Hello world!" -> ["Hello", " world", "!"]
        pre_token=self.gpt2_pat.findall(text)
        #把每一个词都切开，然后合并
        result=[] #这是最终的id_list
        for p_t in pre_token: 
            bytes_list=[bytes([b]) for b in p_t.encode("utf-8")] #这是一个分词p_t的bytes_list
            while len(bytes_list)>=2:
                #先找到最先应该更新的pair：min_pair
                min_pair=None
                min_rank=float('inf')
                for i in range(len(bytes_list)-1):
                    pair=(bytes_list[i],bytes_list[i+1])
                    if pair in self.merges:
                        rank=self.merges[pair]
                        if rank<min_rank:
                            min_rank=rank
                            min_pair=pair
                if min_pair==None:
                    break
                #在bytes_list里面合并，结果为new_bytes_list
                new_bytes_list=[]
                now_i=0
                while now_i<len(bytes_list):
                    if now_i<len(bytes_list)-1 and (bytes_list[now_i],bytes_list[now_i+1])==min_pair:
                        new_bytes_list.append(min_pair[0]+min_pair[1])
                        now_i+=2 #注意自己起的变量名是now_i，别写成i了
                    else:
                        new_bytes_list.append(bytes_list[now_i])
                        now_i+=1
                bytes_list=new_bytes_list
            for part in bytes_list:
                result.append(self.bytes_to_id[part])
        return result
    def encode(self,text:str)->list[int]:
        if self.special_regex is None:
            return self.encode_text_segment(text)
        tokens = []
        last_pos = 0
        for m in self.special_regex.finditer(text): #使用 finditer 遍历文本中所有符合特殊标记模式的匹配项，提供了m.group(),m.start(),m.end()
            pre_text = text[last_pos:m.start()]
            if pre_text:
                tokens.extend(self.encode_text_segment(pre_text)) #list.extend是直接把列表按顺序拼起来
            special_token = m.group()
            tokens.append(self.bytes_to_id[special_token.encode("latin-1")]) #list.append是向列表中加入一个元素
            ##self.bytes_to_id 是字典（dict），必须使用中括号 [] 获取键值
            last_pos = m.end()
        remaining_text = text[last_pos:] #处理最后剩余的text 
        if remaining_text:
            tokens.extend(self.encode_text_segment(remaining_text))
        return tokens
    def decode(self,ids:list[int])->str:
        byte_segments=[self.vocab[i] for i in ids]
        full_byte=b"".join(byte_segments) #把这些byte的片段合并起来
        text=full_byte.decode("utf-8",errors="replace")
        return text
    def encode_iterable(self, iterable:Iterable[str]) -> Iterable[str]:
        """
        参数:
            iterable: 一个生成器，逐个产出文本块
        返回:
            另一个生成器，逐个产出编码后的 ID
        """
        for chunk in iterable:
            yield from self.encode(chunk) #对每一块文本进行编码，并通过 yield 吐出结果
            #用yield是整体返回一个list[int]，用yield from是每次吐一个int
    