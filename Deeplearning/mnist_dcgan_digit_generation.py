# -*- coding: utf-8 -*-
"""MNIST DCGAN training, exported from 6_5_comments.ipynb.

Run: python 6_5_comments.py
Dependencies: torch, torchvision, matplotlib
The first run downloads MNIST into ./data.
"""


def main():
    # 1. 데이터 준비: MNIST는 28×28 흑백 손글씨 이미지임
    # 이 실습에서는 숫자 정답을 맞히지 않고 새로운 이미지를 생성
    # 텐서 차원 (B,C,H,W)는 배치 크기, 채널 수, 높이, 너비임

    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    transform = transforms.Compose([
        # PIL 이미지를 (1,28,28) 실수 텐서로 변환하고 픽셀을 0~1 범위로 변환
        transforms.ToTensor(),     # (H, W, C) → (C, H, W), 값 범위 [0,1]
        # (픽셀-0.5)/0.5를 계산하여 -1~1로 바꿉니다. G의 Tanh 출력과 범위를 맞춤
        transforms.Normalize((0.5,), (0.5,))    # [0,1] → [-1,1]로 정규화
    ])

    # 학습용 이미지 60,000장을 준비. 이미 다운로드한 파일은 재사용
    dataset = datasets.MNIST(
        root='data',
        train=True,
        transform=transform,
        download=True
    )

    # 이미지를 최대 64장씩 배치 생성. 마지막 배치은 작을 수 있잇음
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    # 2. 생성자 G: 무작위 잡음을 28×28 이미지로 변환
    # ConvTranspose2d는 학습 가능한 필터로 공간 크기를 확장

    import torch.nn as nn

    class Generator(nn.Module):
        def __init__(self, latent_dim=64):
            # nn.Module 초기화로 하위 계층과 매개변수를 PyTorch가 관리하도록 설정
            super().__init__()
            # Sequential은 아래 계층을 위에서 아래 순서로 적용
            self.model = nn.Sequential(
                # 입력: (B, latent_dim, 1, 1)
                nn.ConvTranspose2d(latent_dim, 128, kernel_size=7, stride=1, padding=0),  # → (B,128,7,7)
                # 학습 시 채널별로 배치와 공간 축의 통계를 사용해 정규화
                nn.BatchNorm2d(128),
                # 음수는 0으로, 양수는 그대로 통과시켜 비선형성을 추가
                nn.ReLU(),

                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),          # → (B,64,14,14)
                # 학습 시 채널별로 배치와 공간 축의 통계를 사용해 정규화
                nn.BatchNorm2d(64),
                # 음수는 0으로, 양수는 그대로 통과시켜 비선형성을 추가
                nn.ReLU(),

                nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),            # → (B,1,28,28)
                # 최종 픽셀 값을 -1~1로 변환
                nn.Tanh()
            )

        # 모델(입력)을 호출하면 이 함수가 실행됨
        def forward(self, z):
            return self.model(z)

    generator = Generator()

    # 3. 판별자 D: 이미지마다 진짜라고 판단하는 값 하나를 출력
    # 1에 가까우면 진짜, 0에 가까우면 가짜라는 판단
    # Sigmoid와 BCE를 사용하는 DCGAN 예제이며 WGAN의 critic과는 다름

    class Discriminator(nn.Module):
        def __init__(self):
            # nn.Module 초기화로 하위 계층과 매개변수를 PyTorch가 관리하도록 설정
            super().__init__()
            # Sequential은 아래 계층을 위에서 아래 순서로 적용
            self.model = nn.Sequential(
                # 입력: (B,1,28,28)
                nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),     # → (B,64,14,14)
                # 음수 영역에도 기울기를 0.2만큼 남겨 학습 신호를 전달하도록 설정
                nn.LeakyReLU(0.2),

                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),   # → (B,128,7,7)
                # 학습 시 채널별로 배치와 공간 축의 통계를 사용해 정규화
                nn.BatchNorm2d(128),
                # 음수 영역에도 기울기를 0.2만큼 남겨 학습 신호를 전달하도록 설정
                nn.LeakyReLU(0.2),

                # 이미지별 특징 (128,7,7)을 길이 6272인 벡터로 펼침
                nn.Flatten(),                                             # → (B,128*7*7)
                # 6272개 특징을 이미지당 점수 하나로 합침. 출력은 (B,1)입니다.
                nn.Linear(128 * 7 * 7, 1),
                # 출력을 0~1로 바꿈. BCELoss가 받는 입력 범위임
                # 즉, 1에 가까우면 진짜, 0에 가까우면 가짜라는 판단 값
                nn.Sigmoid()
            )

        # 모델(입력)을 호출하면 이 함수가 실행됨
        def forward(self, x):
            return self.model(x)

    discriminator = Discriminator()

    # 4. 손실과 최적화: D와 G는 서로 다른 목표로 학습함
    # D는 진짜에 1, 가짜에 0을 출력하도록 학습
    # G는 자신이 만든 이미지에 D가 1을 출력하도록 학습


    # 이진 교차 엔트로피: 예측이 목표 0 또는 1에서 벗어날수록 벌점을 줌
    criterion = nn.BCELoss()

    # G 전용 Adam 설정. generator.parameters()에 포함된 매개변수만 갱신
    optimizer_G = torch.optim.Adam(
        generator.parameters(),
        # 학습률 설정
        lr=0.0002,
        # 기울기와 기울기 제곱의 이동평균 계수. DCGAN에서 자주 쓰는 설정임
        betas=(0.5, 0.999)
    )

    # D 전용 Adam 설정. G와 별도의 매개변수와 최적화(optimization) 상태를 관리
    optimizer_D = torch.optim.Adam(
        discriminator.parameters(),
        # 학습률 설정
        lr=0.0002,
        # 기울기와 기울기 제곱의 이동평균 계수. DCGAN에서 자주 쓰는 설정임
        betas=(0.5, 0.999)
    )

    # 잠재 벡터의 길이(크기)
    # Generator의 기본값 64와 일치해야 함
    latent_dim = 64

    # 5. 각 배치에서 D 학습 후 G 학습을 번갈아 수행
    # GAN의 손실은 계속 감소하지 않을 수 있음
    # 생성된 이미지를 함께 살펴보면서 학습을 평가하는 것이 좋음

    num_epochs = 5
    # 사용 가능한 CUDA GPU가 있으면 GPU, 없으면 CPU를 사용
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 계산하려면 모델과 입력 텐서를 같은 장치에 두어야 함
    generator.to(device)
    discriminator.to(device)

    for epoch in range(num_epochs):
        # 데이터는 (이미지, 숫자 정답)임
        # _는 숫자 정답을 사용하지 않는다는 표시임
        for real_imgs, _ in loader:
            real_imgs = real_imgs.to(device)      # (B,1,28,28)
            # 마지막 배치가 작을 수 있으므로 실제 이미지 수를 매번 읽어옴
            batch_size = real_imgs.size(0)

            # 1. 판별자 학습 단계
            # 기울기는 누적되므로 D의 이전 기울기를 초기화
            optimizer_D.zero_grad()

            # 진짜 이미지에 대한 판별 결과와 손실
            # 진짜 목표는 1, 가짜 목표는 0임
            # D 출력과 같은 (B,1) 모양임
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            d_real = discriminator(real_imgs)
            # 실제 이미지에 대한 D의 출력이 1에 가까워지도록 함
            loss_real = criterion(d_real, real_labels)

            # 생성된 가짜 이미지에 대한 판별 결과와 손실
            # 표준정규분포 N(0,1)에서 랜덤한 잠재벡터를 생성
            # 입력 모양은 (B,latent_dim,1,1)임
            z = torch.randn(batch_size, latent_dim, 1, 1).to(device)
            fake_imgs = generator(z)
            # detach로 G까지의 미분 경로를 끊음
            # 이 단계에서는 D만 학습함
            d_fake = discriminator(fake_imgs.detach())
            loss_fake = criterion(d_fake, fake_labels)

            # 실제 이미지와 가짜 이미지에 대한 두 손실을 합침
            loss_D = loss_real + loss_fake
            # 역전파로 D 매개변수에 대한 손실의 기울기를 계산
            loss_D.backward()
            # 계산한 기울기를 이용해 D의 매개변수를 갱신
            optimizer_D.step()

            # 2. 생성자 학습 단계
            # 이제 G를 학습하기 위해 G의 이전 기울기를 초기화
            optimizer_G.zero_grad()

            # 이번에는 detach하지 않아야 D를 통해 G까지 기울기가 연결됨
            # 갱신된 D로 같은 가짜 이미지를 다시 평가함
            # D의 기울기도 계산되지만 D를 갱신하지 않으며 다음 D 단계에서 지움
            d_fake = discriminator(fake_imgs)
            # 가짜 이미지의 목표를 1임
            # D를 속이는 방향으로 G를 학습
            loss_G = criterion(d_fake, real_labels)   # 생성자는 가짜를 진짜처럼 보이게 만들고자 함
            # D를 거쳐 G까지 역전파하여 G를 어떻게 바꿀지 계산함
            loss_G.backward()
            # G의 매개변수만 갱신
            # 여기서는 D의 step을 호출하지 않음
            optimizer_G.step()

        # epoch 마지막 배치의 손실을 출력. 표시되는 손실은 해당 epoch 마지막 배치의 값이며 전체 평균이 아님
        print(f"Epoch {epoch+1}: D={loss_D.item():.4f}, G={loss_G.item():.4f}")

    # 6. 새로운 잡음으로 이미지 16장을 생성해 확인
    # 5 epoch만으로 선명한 숫자가 보장되지는 않음. 더 많은 epoch 학습 필요

    import matplotlib.pyplot as plt

    # 다시 학습할 때는 generator.train()을 호출해야 함
    generator.eval()
    with torch.no_grad():
        # 표준정규분포 N(0,1)에서 잠재벡터를 생성
        # 모양은 (B,latent_dim,1,1)임
        z = torch.randn(16, latent_dim, 1, 1).to(device)
        # Matplotlib에서 표시할 수 있도록 결과를 CPU로 옮김
        samples = generator(z).cpu()

    plt.figure(figsize=(6, 4))
    for i in range(16):
        # 4행 4열 중 i+1번째 칸임
        # 번호는 1부터 시작함
        plt.subplot(4, 4, i + 1)
        # squeeze로 채널 차원을 없애 (28,28)로 표시
        # 현재 명암은 이미지마다 자동 조정
        plt.imshow(samples[i].squeeze(), cmap='gray')
        plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
