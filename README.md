# Reality View 축소 재현 — 카메라 4대 영상을 위에서 본 장면으로

> 차량 카메라 4대의 영상으로 주변을 위에서 내려다본(BEV) 지도를 만들고, 물체를 높이가 다른 블록으로 표현하는 Tesla Reality View 축소 재현
> 개인 · 2026.11 – 2026.12 · 데이터·모델: [Hugging Face (kcy15)](https://huggingface.co/kcy15)

<!-- 시연 영상(CARLA Town10HD 60초)과 결과 비교 이미지를 여기에 넣는다 -->

## 왜 만들었나

카메라 영상을 위에서 본 화면으로 바꾸는 가장 쉬운 방법은 IPM(역원근 변환)입니다. 하지만 IPM은 모든 픽셀이 땅 위에 있다고 가정해서, 차량이나 사람처럼 솟은 물체는 카메라 반대쪽으로 길게 늘어집니다.
그래서 **신경망이 카메라 4대를 함께 보고 BEV 지도를 직접 그리도록** 학습하고, 그 결과를 블록으로 세워 Reality View 같은 화면을 만들었습니다.

## 접근

```mermaid
flowchart LR
    A[의미 분할 카메라 4대<br/>앞·뒤·왼쪽·오른쪽] --> B[공유 인코더]
    B --> C[잠재 벡터 z<br/>평균 μ · 분산 σ²]
    C --> D[디코더]
    D --> E[BEV 분할 지도<br/>6개 클래스 · 256×160]
    E --> F[클래스별 높이의 블록으로 렌더링]
```

- **모델**: VAE 계산 방식(μ·σ, 재매개변수화, KL)을 쓰되 입력(카메라 4대)과 출력(BEV)이 다른 **VED(Variational Encoder-Decoder)**. 구조는 Lu 외(IEEE RA-L 2019)를 바탕으로 했고, KL 항에 β를 곱해 규제 세기를 조절했습니다.
- **공정한 비교**: 같은 뼈대에서 분산만 뺀 **결정적 모델**, **IPM** 기준과 비교했고, 모델마다 시드 3개로 학습했습니다.
- **데이터 (PART 2)**: 공개 데이터셋 **Cam2BEV**(1_FRLR, 카메라 4대)만 사용. 입력 10개, 출력 6개 클래스로 다시 묶었습니다.
- **데이터 (PART 3)**: **CARLA 0.9.15 Town10HD**에 Cam2BEV와 같은 위치·각도로 카메라 4대를 달고, 차 위 50 m에서 내려다보는 카메라를 정답으로 써서 1만 장·5만 장을 직접 수집했습니다. 시연 녹화 60초(600장)는 학습에 쓰지 않았습니다.

## 결과

### PART 2 · Cam2BEV

| 실험 | 결과 |
|---|---|
| VED vs 결정적 모델 | 정확도와 엔트로피 성능이 같음 → "변분 구조가 더 정확하다"는 가설 기각 |
| β = 0.1 / 1 / 4 | mIoU 변화 0.01 이내, KL 694 → 148, 잠재 차원 붕괴 없음 (활성 64개 유지) |
| 불확실성으로 오류 찾기 | 상호정보량 기반 오류 픽셀 탐지 AUROC 0.51 → 0.63 → 0.74 (β와 함께 상승) |
| 가려진 영역 | 보이는 영역보다 엔트로피 2배, 오류율 2.7배 |

### PART 3 · CARLA 확장

| 실험 | 결과 |
|---|---|
| Cam2BEV 모델을 CARLA에 그대로 적용 | mIoU 0.615 → **0.205** (장면 분포 차이: CARLA 도로가 훨씬 넓음) |
| 데이터 1만 → 5만 장 (미세 조정) | mIoU 0.731 → 0.775 |
| **ipm_ved** (IPM + U-Net skip 연결 + VED 잠재 벡터) | 1만 장만으로 5만 장 모델보다 mIoU **+0.16** |

데이터를 5배 늘리는 것보다, IPM으로 입력을 BEV 위치에 먼저 옮겨 **U-Net의 skip 연결로 기하 정보를 넘겨 준 구조 변경**이 더 효과가 컸습니다.

## 한계

- 시연 품질을 목표로 **한 맵(Town10HD)에 집중 학습**해, 다른 맵으로의 일반화는 검증하지 않았습니다.
- 5만 장 모델에서 도로 위에 기둥이 가끔 생깁니다. 신호등·가로등 기둥을 학습 정답에서 뺀 영향으로 추정합니다.
- 입력은 RGB가 아니라 의미 분할 영상입니다 (Cam2BEV 설계). RGB 입력은 향후 과제로 남겼습니다.

## 기술

`Python` `PyTorch` `VAE / VED` `U-Net` `Cam2BEV` `CARLA 0.9.15` `Google Colab` `Hugging Face`

## 참고 문헌

- Reiher et al., *A Sim2Real Deep Learning Approach for the Transformation of Images from Multiple Vehicle-Mounted Cameras to a Semantically Segmented Image in Bird's Eye View*, ITSC 2020
- Lu et al., *Monocular Semantic Occupancy Grid Mapping with Convolutional Variational Encoder-Decoder Networks*, IEEE RA-L 2019
- Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014
- Higgins et al., *β-VAE*, ICLR 2017
- Ronneberger et al., *U-Net*, MICCAI 2015
- Dosovitskiy et al., *CARLA: An Open Urban Driving Simulator*, CoRL 2017
