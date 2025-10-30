import torch
from utils.DataLoader import load_data_nmt, truncate_pad
from utils.bleu import bleu
from model.models.Transformer import Transformer
from model.models.Encoder import Encoder
from model.models.Decoder import Decoder
from config import *


def predict_seq2seq(net, src_sentence, src_vocab, tgt_vocab, num_steps, device):
    net.eval()
    src_tokens = src_vocab[src_sentence.lower().split(' ')] + [src_vocab['<eos>']]
    enc_valid_len = torch.tensor([len(src_tokens)], device=device)
    src_tokens = truncate_pad(src_tokens, num_steps, src_vocab['<pad>'])
    enc_X = torch.unsqueeze(torch.tensor(src_tokens, dtype=torch.long, device=device), dim=0)
    enc_outputs = net.encoder(enc_X, enc_valid_len)
    dec_state = net.decoder.initialize_state(enc_outputs, enc_valid_len)
    dec_X = torch.unsqueeze(torch.tensor([tgt_vocab['<bos>']], dtype=torch.long, device=device), dim=0)
    output_seq = []
    for _ in range(num_steps):
        Y, dec_state = net.decoder(dec_X, dec_state)
        dec_X = Y.argmax(dim=2)
        pred = dec_X.squeeze(dim=0).type(torch.int32).item()
        if pred == tgt_vocab['<eos>']:
            break
        output_seq.append(pred)
    return ' '.join(tgt_vocab.to_tokens(output_seq))


if __name__ == '__main__':
    # 加载数据（与训练时一致：使用前 600 个样本构建词表以复现训练时的 vocab 大小）
    batch_size = 1
    data_iter, src_vocab, tgt_vocab = load_data_nmt(batch_size, num_steps, num_examples=600)

    # 构建模型并加载参数
    encoder = Encoder(len(tgt_vocab), query_size, key_size, value_size, num_heads,
                      num_hiddens, ffn_num_hiddens, norm_shape, num_layers, dropout)
    decoder = Decoder(len(tgt_vocab), query_size, key_size, value_size, num_heads,
                      num_hiddens, ffn_num_hiddens, norm_shape, num_layers, dropout)
    net = Transformer(encoder, decoder)
    # 在加载权重前先做个兼容性检查，避免 vocab size 与 checkpoint 不匹配导致的报错
    ckpt = torch.load(save_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'encoder.embedding.weight' in ckpt:
        ckpt_vocab_size = ckpt['encoder.embedding.weight'].shape[0]
        if ckpt_vocab_size != len(tgt_vocab):
            print(f"Vocabulary size mismatch: checkpoint vocab_size={ckpt_vocab_size}, current vocab_size={len(tgt_vocab)}")
            print("Possible fixes:\n 1) Build vocab the same way as training (e.g. use num_examples=600 in load_data_nmt).\n 2) Use the exact vocab saved during training.\n 3) Retrain or adapt the checkpoint to current vocab.")
            import sys
            sys.exit(1)
    # 加载到指定 device
    net.load_state_dict(torch.load(save_path, map_location=device))
    net.to(device)

    # 遍历整个数据集，逐句预测并计算平均 BLEU
    total_bleu = 0.0
    count = 0
    # load_data_nmt 返回的 data_iter 的元素为 (src_array, src_valid_len, tgt_array, tgt_valid_len)
    for X, X_valid_len, Y, Y_valid_len in data_iter:
        # 将编号序列转换回词序列（去掉 pad 和 eos）
        # X 和 Y 的形状为 (batch_size, num_steps)
        src_tokens = src_vocab.to_tokens([int(idx) for idx in X[0].tolist() if idx != src_vocab['<pad>']])
        tgt_tokens = tgt_vocab.to_tokens([int(idx) for idx in Y[0].tolist() if idx != tgt_vocab['<pad>']])
        # src_tokens/tgt_tokens 包含 <eos>，我们将其转为字符串
        src_sent = ' '.join([t for t in src_tokens if t != '<eos>'])
        tgt_sent = ' '.join([t for t in tgt_tokens if t != '<eos>'])

        pred = predict_seq2seq(net, src_sent, src_vocab, tgt_vocab, num_steps, device)
        score = bleu(pred, tgt_sent, k=2)
        total_bleu += score
        count += 1

    if count > 0:
        print(f"Evaluated {count} sentences. Average BLEU (k=2): {total_bleu / count:.4f}")
    else:
        print("No sentences evaluated.")
