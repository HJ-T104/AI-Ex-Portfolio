"""LSTM + Attention 영어-한국어 번역 실습.

설치: python -m pip install torch
실행: python translation_practice.py

핵심 수정: num_epochs = 40 -> 100
데이터 5쌍과 모델 구조는 원본 유지.
동일 학습 과정의 40회/100회 시점에서 손실과 번역 결과를 비교합니다.
학습 문장 재현 실험이며 미학습 데이터의 성능 평가가 아닙니다.
"""

def main():
    # [추가] 재현성을 위한 설정 — 모델 생성과 DataLoader 반복 전에 실행
    import random
    import torch
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    print('수정 사항: num_epochs = 40 → 100 (학습 횟수 변경)')
    print('PyTorch:', torch.__version__, '| device: CPU | seed: 42')


    # PyTorch로 텐서를 만들고 신경망을 학습
    import torch
    from torch.utils.data import Dataset, DataLoader

    # 학습용 영어–한국어 문장 쌍 5개임 실제 번역 성능을 평가하기 위한 데이터는 아님
    pairs = [
        ("i love you", "나는 너를 사랑해"),
        ("he is happy", "그는 행복하다"),
        ("she is a student", "그녀는 학생이다"),
        ("thank you", "고마워"),
        ("good morning", "좋은 아침"),
        ("i am a student", "나는 학생이다"),
        ("how are you", "어떻게 지내세요"),
        ("see you tomorrow", "내일 만나요")
    ]

    # 간단한 토크나이저
    # 공백을 기준으로 분리 예: "i love you" → ["i", "love", "you"].
    # 한국어도 공백 단위로 나누며, 형태소 분석은 미수행
    def tokenize(sentence):
        return sentence.split()

    # 단어 사전 구성
    # 영어 사전과 한국어 사전을 따로 생성 단어를 정수 ID로 변환하기 위한 표임
    # <pad>: 길이 맞춤용 빈칸, <sos>: 문장 시작, <eos>: 문장 끝
    src_vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2}
    tgt_vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2}

    # 모든 문장을 읽으며 처음 보는 단어에 현재 사전 크기를 ID로 부여
    for src, tgt in pairs:
        for w in tokenize(src):
            if w not in src_vocab:
                src_vocab[w] = len(src_vocab)
        for w in tokenize(tgt):
            if w not in tgt_vocab:
                tgt_vocab[w] = len(tgt_vocab)

    # 한국어 ID → 단어의 역방향 사전임 예측한 ID를 사람이 읽는 단어로 복원
    inv_tgt = {v:k for k,v in tgt_vocab.items()}

    # 시작·종료 토큰까지 포함하여 모든 문장을 8개 토큰으로 조정
    max_len = 8

    def encode(sentence, vocab):
        # 문장 앞뒤에 시작·종료 토큰을 추가
        tokens = ["<sos>"] + tokenize(sentence) + ["<eos>"]
        # 길면 앞의 8개만 유지하고, 짧으면 뒤에 <pad>를 채움
        # 긴 문장에서는 <eos>도 잘릴 수 있음 현재 예제 문장은 모두 길이 제한 안에 있음
        tokens = tokens[:max_len] + ["<pad>"] * (max_len - len(tokens))
        # 각 토큰을 사전 ID로 변환 결과는 길이 8의 정수 텐서임
        # <unk>가 없으므로 사전에 없는 단어가 들어오면 KeyError가 발생
        return torch.tensor([vocab[t] for t in tokens])

    # Dataset은 DataLoader가 문장 쌍을 하나씩 가져갈 수 있도록 하는 인터페이스임
    class ToyTranslationDataset(Dataset):
        def __init__(self, pairs):
            self.pairs = pairs

        # 데이터 개수를 반환 여기서는 5임
        def __len__(self):
            return len(self.pairs)

        # idx번째 문장 쌍을 가져와 영어·한국어를 각각 ID 텐서로 반환
        def __getitem__(self, idx):
            src, tgt = self.pairs[idx]
            src_encoded = encode(src, src_vocab)     # shape: (max_len,)
            tgt_encoded = encode(tgt, tgt_vocab)     # shape: (max_len,)
            return src_encoded, tgt_encoded

    dataset = ToyTranslationDataset(pairs)
    # 한 번에 최대 2개의 문장 쌍을 묶고, 매 epoch마다 순서를 섞음
    # 배치 텐서 크기: (B, 8) 데이터가 5개이므로 마지막 배치의 B는 1임
    loader = DataLoader(dataset, batch_size=2, shuffle=True)



    import torch.nn as nn
    import torch.nn.functional as F

    # Bahdanau(가산) 어텐션: 디코더의 상태를 기준으로 입력의 각 위치가 얼마나 중요한지 계산
    # 기호: B=배치 크기, T=입력 길이, H=은닉 벡터 크기
    class BahdanauAttention(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            # 인코더의 각 위치 벡터를 어텐션 계산용 공간으로 변환
            self.W1 = nn.Linear(hidden_size, hidden_size)
            # 디코더의 은닉 벡터를 같은 크기의 공간으로 변환
            self.W2 = nn.Linear(hidden_size, hidden_size)
            # 결합된 H차원 벡터를 위치별 중요도 점수 1개로 변환
            self.V  = nn.Linear(hidden_size, 1)

        def forward(self, decoder_hidden, encoder_outputs):
            # decoder_hidden: (B, H)
            # encoder_outputs: (B, T, H)
            # score: (B, T, 1)
            # W1(encoder_outputs): (B,T,H), W2(decoder_hidden): (B,H)
            # unsqueeze(1)로 (B,1,H)를 만들면 입력의 T개 위치에 방송(broadcast)하여 더할 수 있음
            # tanh를 거친 뒤 V를 적용하면 각 위치의 점수 (B,T,1)가 됨
            score = self.V(torch.tanh(
                self.W1(encoder_outputs) + self.W2(decoder_hidden).unsqueeze(1)
            ))
            # dim=1은 입력 위치 축임 각 문장의 T개 가중치 합이 1이 되도록 softmax를 적용
            # 이 예제는 패딩 마스크가 없어 <pad> 위치도 어텐션에 포함됨
            attn_weights = F.softmax(score, dim=1)         # (B, T, 1)
            # 각 입력 벡터에 가중치를 곱한 뒤 위치 축으로 합산
            # 예: 가중치가 [0.7, 0.2, 0.1]이면 context = 0.7*h1 + 0.2*h2 + 0.1*h3
            context = (attn_weights * encoder_outputs).sum(dim=1)   # (B, H)
            return context, attn_weights


    # 인코더는 영어 문장을 읽고 각 위치의 특징과 마지막 LSTM 상태를 생성
    # B=배치 크기, T=문장 길이, E=임베딩 크기, H=은닉 크기, V=한국어 사전 크기
    class Encoder(nn.Module):
        def __init__(self, vocab_size, embed_size, hidden_size):
            super().__init__()
            # 단어 ID 하나를 학습 가능한 E차원 벡터로 변환
            self.embed = nn.Embedding(vocab_size, embed_size)
            # batch_first=True이므로 입력 순서는 (배치, 시간, 특징)임
            self.lstm  = nn.LSTM(embed_size, hidden_size, batch_first=True)

        def forward(self, x):
            # x: (B, T)
            # (B,T)의 정수 ID를 (B,T,E)의 실수 벡터로 변환
            x = self.embed(x)                 # (B, T, E)
            # outputs는 모든 위치의 은닉 상태임 h와 c는 마지막 은닉 상태와 셀 상태임
            # 현재 단층·단방향 LSTM에서 h, c의 크기는 각각 (1,B,H)임
            # 입력 전체를 처리하므로 여기서 마지막 상태에는 뒤쪽 <pad> 처리도 반영됨
            outputs, (h, c) = self.lstm(x)    # outputs: (B, T, H)
            return outputs, (h, c)

    # 디코더는 토큰 하나와 어텐션 문맥을 받아 다음 한국어 토큰을 예측합니다
    class Decoder(nn.Module):
        def __init__(self, vocab_size, embed_size, hidden_size, attention):
            super().__init__()
            # 단어 ID 하나를 학습 가능한 E차원 벡터로 변환
            self.embed = nn.Embedding(vocab_size, embed_size)
            # 임베딩 E차원과 문맥 H차원을 이어 붙이므로 입력 특징 크기는 E+H임
            self.lstm  = nn.LSTM(embed_size + hidden_size, hidden_size, batch_first=True)
            self.attn  = attention
            # LSTM의 H차원 출력을 한국어 사전의 V개 점수로 변환
            self.fc    = nn.Linear(hidden_size, vocab_size)

        def forward(self, x, hidden, cell, encoder_outputs):
            # x: (B,) 단일 토큰
            # 토큰 ID (B,) → 임베딩 (B,E) → 시간 축을 추가한 (B,1,E)
            # 한 번의 호출에서 시간 단계 하나만 처리
            x = self.embed(x).unsqueeze(1)      # (B,1,E)

            # 디코더 현재 은닉 상태
            # hidden[-1]은 마지막 층의 은닉 상태임 (1,B,H)에서 (B,H)를 추출
            decoder_hidden = hidden[-1]         # (B,H)

            # 어텐션 계산
            # 직전 디코더 상태를 질의로 사용하여 입력 문장에서 참고할 정보를 수집
            # 첫 단계에서는 인코더의 마지막 은닉 상태를 사용 _는 사용하지 않는 어텐션 가중치임
            context, _ = self.attn(decoder_hidden, encoder_outputs)  # (B,H)
            # 문맥 (B,H)에 시간 축을 추가하여 임베딩과 결합
            context = context.unsqueeze(1)       # (B,1,H)

            # LSTM 입력 결합
            # dim=2는 특징 축임 (B,1,E)와 (B,1,H)를 이어 붙여 (B,1,E+H)를 생성
            lstm_input = torch.cat([x, context], dim=2)  # (B,1,E+H)

            # 이전 hidden, cell을 받아 한 단계 진행하고 갱신된 h, c를 반환
            outputs, (h, c) = self.lstm(lstm_input, (hidden, cell))  # outputs: (B,1,H)
            # squeeze(1)은 크기가 1인 시간 축만 제거: (B,1,H) → (B,H)
            # logits는 확률 변환 전의 V개 점수이며, CrossEntropyLoss에 그대로 전달
            logits = self.fc(outputs.squeeze(1))                     # (B,V)
            return logits, (h, c)

    # 인코더와 디코더를 연결한 전체 번역 모델임
    class Seq2Seq(nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

        def forward(self, src, tgt):
            # 영어 문장을 한 번 인코딩하고, 마지막 h와 c로 디코더를 초기화
            encoder_outputs, (h, c) = self.encoder(src)

            batch_size = src.size(0)
            # 여기서 T는 정답 문장의 길이임 이 예제에서는 입력·정답 모두 길이 8임
            T = tgt.size(1)

            outputs = []
            # 모든 문장의 첫 토큰 <sos>를 선택 크기는 (B,)임
            token = tgt[:, 0] 

            # <sos> 다음부터 마지막 위치까지 총 T-1번 예측
            for t in range(1, T):
                logits, (h, c) = self.decoder(token, h, c, encoder_outputs)
                # (B,V)에 시간 축을 추가한 (B,1,V)를 리스트에 저장
                outputs.append(logits.unsqueeze(1))
                # Teacher forcing: 예측 토큰 대신 현재 위치의 실제 정답을 다음 단계의 입력으로 사용
                # 예: <sos>로 "나는"을 예측한 다음, 정답 "나는"을 입력하여 "너를"을 예측
                token = tgt[:, t]     # teacher forcing

            # 시간 축으로 이어 붙여 (B,T-1,V)를 반환 각 위치에는 다음 토큰의 점수가 있음
            return torch.cat(outputs, dim=1)   # (B, T-1, V)


    # 단어 하나를 표현하는 벡터의 차원 E=32임
    embed_size = 32
    # LSTM 상태와 어텐션 문맥의 차원 H=64임
    hidden_size = 64

    # 같은 은닉 크기를 사용하여 어텐션, 인코더, 디코더를 구성하고 전체 모델로 연결
    attention = BahdanauAttention(hidden_size)
    encoder    = Encoder(len(src_vocab), embed_size, hidden_size)
    decoder    = Decoder(len(tgt_vocab), embed_size, hidden_size, attention)
    model      = Seq2Seq(encoder, decoder)

    # 정답 토큰의 점수가 높아지도록 교차 엔트로피 손실을 최소화
    # <pad> 정답은 손실에서 제외 <eos>는 학습 대상임
    # 손실에서 패딩을 제외하는 것과 어텐션에서 패딩을 가리는 것은 별개의 처리임
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab["<pad>"])
    # Adam이 모델의 모든 학습 가능한 파라미터를 학습률 0.001로 갱신
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # [추가] 정답 없이 생성하는 추론 함수; 비교 시점마다 호출
    @torch.no_grad()
    def translate(sentence):
        # 영어 문장 (8,)에 배치 축을 추가하여 (1,8)로 생성
        model.eval()
        src = encode(sentence, src_vocab).unsqueeze(0)
        # 입력 특징을 구하고 인코더의 마지막 상태로 디코더를 초기화
        encoder_outputs, (h, c) = encoder(src)

        # 첫 입력은 한국어 문장 시작 토큰 <sos> 하나임 크기는 (1,)임
        token = torch.tensor([tgt_vocab["<sos>"]])
        result = []

        # 종료 토큰이 나오지 않아도 최대 8단계까지만 생성
        for _ in range(max_len):
            # 현재 토큰과 상태로 다음 토큰 점수를 계산하고 LSTM 상태를 갱신
            logits, (h, c) = decoder(
                token, h, c, encoder_outputs
            )

            # V개 점수 중 가장 큰 점수의 토큰 ID를 선택하는 탐욕적(greedy) 생성임
            # 학습 때와 달리 이 예측 ID 자체를 다음 단계 입력으로 사용
            token = logits.argmax(dim=1)
            # 배치 크기가 1이므로 item()으로 ID 하나를 추출하여 한국어 단어로 복원
            word = inv_tgt[token.item()]

            # <eos>를 예측하면 번역을 종료하며 종료 토큰 자체는 결과에 넣지 않음
            if word == "<eos>":
                break

            # 생성한 단어를 순서대로 수집 이 예제는 <pad>/<sos>가 예측되면 그대로 추가
            result.append(word)

        # 단어들을 공백으로 이어 붙여 번역 문자열을 반환
        return " ".join(result)



    # [핵심 수정] 원본 num_epochs = 40 → 100
    num_epochs = 100
    checkpoints = {}
    history = []

    @torch.no_grad()
    def evaluate_training_pairs():
        model.eval()
        rows = [(src, tgt, translate(src)) for src, tgt in pairs]
        # 고정된 전체 학습 데이터에서 비패딩 토큰 평균 손실 계산
        src = torch.stack([encode(s, src_vocab) for s, _ in pairs])
        tgt = torch.stack([encode(t, tgt_vocab) for _, t in pairs])
        logits = model(src, tgt)  # 손실 평가에는 원본과 동일한 teacher forcing 사용
        mean_loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item()
        return {'loss': mean_loss, 'rows': rows,
                'correct': sum(t == p for _, t, p in rows)}

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for src, tgt in loader:
            optimizer.zero_grad()
            logits = model(src, tgt)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        metrics = evaluate_training_pairs()
        history.append(metrics['loss'])
        if epoch == 1 or epoch % 10 == 0:
            print(f'Epoch {epoch:3d} | 원본 방식 배치손실 합={total_loss:.6f} | 학습 후 토큰평균 손실={metrics["loss"]:.6f}')
        if epoch in (40, 100):
            checkpoints[epoch] = metrics
            print(f'  >>> 비교 시점: {epoch}회, 학습 문장 완전일치 {metrics["correct"]}/{len(pairs)}')


    # [추가] 수정 전후 수행 결과를 콘솔에서 명확히 확인
    print("\n" + "=" * 72)
    print("수행 결과: 동일한 학습 과정의 40회 / 100회 비교")
    print("=" * 72)
    for epoch, metrics in checkpoints.items():
        print(f"{epoch:3d}회 | 토큰평균 손실: {metrics['loss']:.6f} | "
              f"학습 문장 완전일치: {metrics['correct']}/{len(pairs)} "
              f"({metrics['correct'] / len(pairs):.0%})")

    for before_row, after_row in zip(checkpoints[40]['rows'], checkpoints[100]['rows']):
        print(f"\n입력       : {before_row[0]}")
        print(f"정답       : {before_row[1]}")
        print(f"40회 예측  : {before_row[2]}")
        print(f"100회 예측 : {after_row[2]}")

    before, after = checkpoints[40], checkpoints[100]
    print("\n[결과 해석]")
    print(f"학습 토큰평균 손실: {before['loss']:.6f} → {after['loss']:.6f}")
    print(f"학습 문장 완전일치: {before['correct']}/{len(pairs)} → {after['correct']}/{len(pairs)}")
    print("완전일치율이 같아도 정답 토큰의 예측 확률에 따라 손실이 달라질 수 있습니다.")
    print("손실은 teacher forcing, 번역 문장은 greedy decoding으로 측정했습니다.")
    print("별도 테스트 데이터가 없으므로 일반 번역 성능 향상으로 해석하지 않습니다.")

    # [추가] 발표 및 제출 증빙용 결과를 스크립트 옆 폴더에 자동 저장
    import csv
    import json
    from pathlib import Path
    output_dir = Path(__file__).resolve().parent / "translation_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "loss_history.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "training_token_mean_loss"])
        writer.writerows(enumerate(history, start=1))
    with (output_dir / "translation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["영어 입력", "정답", "40회 예측", "100회 예측"])
        for a, b in zip(checkpoints[40]['rows'], checkpoints[100]['rows']):
            writer.writerow([a[0], a[1], a[2], b[2]])
    summary = {
        "modification": {"parameter": "num_epochs", "before": 40, "after": 100},
        "torch_version": str(torch.__version__), "seed": 42, "device": "cpu",
        "evaluation_scope": "training data only; no held-out test set",
        "results": checkpoints,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장 위치: {output_dir}")


if __name__ == "__main__":
    main()
