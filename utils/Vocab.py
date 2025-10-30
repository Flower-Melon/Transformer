import collections

class Vocab:  #@save
    """文本词表"""
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []
        # 按出现频率排序
        counter = count_corpus(tokens)
        self._token_freqs = sorted(counter.items(), key=lambda x: x[1],
                                   reverse=True)
        # 未知词元的索引为0
        self.idx_to_token = ['<unk>'] + reserved_tokens
        self.token_to_idx = {token: idx
                             for idx, token in enumerate(self.idx_to_token)}
        for token, freq in self._token_freqs:
            if freq < min_freq:
                break
            if token not in self.token_to_idx:
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) - 1

    # 返回词表的大小
    def __len__(self):
        return len(self.idx_to_token)

    # 重载索引运算符
    def __getitem__(self, tokens):
        # 单个词元或词元列表转换为索引
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        # 如果是列表或元组，则递归返回对应的索引列表
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]

    # @property将函数方法转化为类的属性，这样就可以通过对象.属性的方式调用，可以避免访问时修改属性值
    @property
    def unk(self):  # 未知词元的索引为0
        return 0
    @property
    def token_freqs(self):
        return self._token_freqs

def count_corpus(tokens):  #@save
    """统计词元的频率"""
    # 这里的tokens是1D列表或2D列表
    if len(tokens) == 0 or isinstance(tokens[0], list):
        # 将词元列表展平成一个列表
        tokens = [token for line in tokens for token in line]
    return collections.Counter(tokens)

if __name__ == "__main__":
    """测试Vocab"""
    tokens = [['i', 'love', 'you'], ['me', 'too']]
    vocab = Vocab(tokens)
    for token, idx in vocab.token_to_idx.items():
        print(f"'{token}': {idx}")
    print(vocab['i'], vocab['love'], vocab['you'])
    print(vocab[['i', 'love', 'you']])
    print(vocab.to_tokens([1, 2, 3]))