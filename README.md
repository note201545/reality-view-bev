# Reality View 축소 재현 — 카메라 4대로 그리는 위에서 본 주행 화면

> 차량 카메라 4대의 영상만으로 주변을 위에서 내려다본(BEV) 지도를 추론하고, 물체를 블록으로 세워 Tesla FSD Reality View 같은 화면을 만든 프로젝트
> 개인 · 2026.11 – 2026.12 · 데이터 [kcy15/reality-view-carla](https://huggingface.co/datasets/kcy15/reality-view-carla) · 모델 [kcy15/reality-view-models](https://huggingface.co/kcy15/reality-view-models)

<p align="center">
  <img src="docs/images/demo_ipm_ved_50k.gif" width="820" alt="CARLA 주행 화면과 모델이 그린 Reality View 블록 화면">
  <br><sub>학습에 쓰지 않은 CARLA 주행 · 위: 실제 화면과 모델이 그린 Reality View · 아래: 앞 카메라 입력, 예측 BEV, 정답 BEV · <a href="docs/videos/rv_ipm_ved_50k.mp4">전체 영상</a></sub>
</p>

## 시연 영상

학습에 쓰지 않은 CARLA Town10HD 60초 주행을 세 모델로 처리한 영상입니다.

| 영상 | 모델 |
|---|---|
| [rv_cam2bev_only.mp4](docs/videos/rv_cam2bev_only.mp4) | Cam2BEV로만 학습한 VED — 도로가 얼룩지고 앞차가 깜빡임 |
| [rv_ipm_ved_10k.mp4](docs/videos/rv_ipm_ved_10k.mp4) | CARLA 1만 장 ipm_ved + 시간 누적 |
| [rv_ipm_ved_50k.mp4](docs/videos/rv_ipm_ved_50k.mp4) | CARLA 5만 장 ipm_ved + 시간 누적 |

> 링크를 누르면 파일 페이지가 열립니다. 재생이 안 되면 **View raw** 또는 다운로드로 보세요.

## 왜 만들었나

카메라 영상을 위에서 본 화면으로 바꾸는 가장 쉬운 방법은 IPM(역원근 변환)입니다. 하지만 IPM은 모든 픽셀이 땅 위에 있다고 가정해서, 차량·건물처럼 높이가 있는 물체를 바깥쪽으로 길게 늘어뜨립니다.
그래서 **신경망이 카메라 4대를 함께 보고 BEV 지도를 직접 추론**하게 했습니다. 사진 같은 화면은 컴퓨팅 자원이 너무 많이 들어, 자원과 타협해 **블록**으로 표현했습니다. 블록은 확신이 낮은 곳을 그럴듯하게 꾸미지 않고 흐리게 남길 수 있다는 장점도 있습니다.

## 접근

<p align="center"><img src="docs/images/input-sample.png" width="900" alt="입력: 카메라 4대 분할 영상, IPM, BEV 정답"></p>
<p align="center"><sub>입력은 카메라 4대의 의미 분할 영상(앞·뒤·왼쪽·오른쪽), 출력은 6개 클래스의 BEV 지도(256×160)</sub></p>

```mermaid
flowchart LR
    A[분할 카메라 4대] --> B[공유 인코더<br/>카메라별 256차원]
    B --> C[잠재 벡터 z 64차원<br/>평균 μ · 분산 σ²]
    C --> D[디코더]
    D --> E[BEV 클래스 확률<br/>256×160]
    E --> F[블록 렌더러<br/>차량 1.5m · 나무 4m · 건물 6m]
```

| 단계 | 내용 |
|---|---|
| 기준 모델 | 카메라 4장이 인코더를 공유하고, 64차원 z로 압축한 뒤 BEV로 펼치는 **결정적 모델** |
| 수정 ① VED | 병목을 확률분포로 바꾼 **변분 인코더-디코더**. 재매개변수화, KL × β, KL 워밍업 3에폭, 드문 차량을 위한 클래스 가중치 |
| 수정 ②③ | β(0.1 / 1 / 4)와 잠재 차원(16 / 64 / 256)을 **한 번에 하나씩만** 바꿔 비교, 핵심 비교는 시드 3개 |
| 수정 ④ ipm_ved | IPM으로 입력을 BEV 위치에 먼저 옮겨 **U-Net skip 연결**을 쓰고, 가장 깊은 층(5×8)에 VED 잠재 벡터를 합침 |
| 블록 렌더러 | 확률 0.5를 넘는 칸만 클래스별 높이로 세우고, 확신이 낮은 곳은 안개로 흐리게 표시 (학습 없음) |
| 시간 누적 | 직전 지도를 내 차가 움직인 만큼 옮겨 현재 0.6 · 이전 0.4로 섞어 깜빡임 감소 |

## 결과 ① Cam2BEV 공개 데이터 (테스트 3,731장)

<p align="center"><img src="docs/images/render-compare.jpg" width="820" alt="정답, IPM, 결정적 모델, VED의 블록 화면 비교"></p>

- 학습 모델이 IPM보다 정확: **mIoU 0.47 → 0.62**. 차이는 높이가 있는 물체에서 컸습니다 (건물 0.44 → 0.78, 나무 0.10 → 0.26, 차량 0.05 → 0.16).
- VED는 결정적 모델과 정확도가 같음: 0.615 vs 0.621, 차이 0.006은 시드 편차(0.007) 수준 → "VED가 더 낫다"는 가설 **기각**
- 잠재 차원 16에서는 차량을 잃고(차량 IoU 0.095), 64면 충분

<p align="center"><img src="docs/images/pred-crossroad.png" width="900" alt="도심 사거리 예측 비교: 정답, IPM, 결정적 모델, VED"></p>

## 결과 ② 불확실성

<p align="center"><img src="docs/images/uncertainty.png" width="900" alt="VED 평균 예측, 엔트로피, 상호정보량, 오류, 가려진 영역"></p>

- 예측 엔트로피로 틀린 픽셀을 **AUROC 약 0.9**로 골라냄. 가려진 영역은 엔트로피 2배, 오류율 2.7배
- VED에만 있는 상호정보량(MI)은 β를 키우면 **0.51 → 0.63 → 0.74**로 강해지고, 차량 둘레에 고리처럼 나타나 실제 오류와 겹침
- β = 4에서도 활성 차원 64개 유지(KL 694 → 148), 잠재 변수 붕괴 없음

## 결과 ③ CARLA 확장

Cam2BEV 모델을 CARLA에 그대로 쓰면 **mIoU 0.615 → 0.205**로 급락했습니다. CARLA 도로가 훨씬 넓은데 모델이 익숙한 폭으로 도로를 줄이고 나머지를 인도로 채웠기 때문입니다.
그래서 시연할 도로에서 데이터를 직접 모아 학습했습니다 (정밀 지도가 있는 지역에서만 도는 자율주행처럼 '익숙한 도로' 가정).

<p align="center"><img src="docs/images/carla-demo-frame89.jpg" width="820" alt="같은 주행을 세 모델로 비교한 화면"></p>
<p align="center"><sub>같은 주행을 세 모델로 비교 · 오른쪽 위 Cam2BEV로만 학습, 아래 CARLA 1만·5만 장 ipm_ved</sub></p>


| 모델 | mIoU |
|---|:---:|
| Cam2BEV로만 학습 | 0.207 |
| CARLA 데이터로 미세 조정 (결정적 / VED) | 0.01 안쪽으로 같음 |
| ipm_ved 1만 장 → 5만 장 (+ 시간 누적) | 0.731 → **0.775** |

- **데이터 5배보다 구조 변경이 더 효과적**: 1만 장 ipm_ved가 5만 장 미세 조정 모델보다 mIoU 0.16 높음
- 데이터 효과는 20 m 이상 먼 거리(0.695 → 0.745)와 차량에서 가장 큼

### 데이터 수집 (Ubuntu 노트북의 CARLA 0.9.15)

| 항목 | 값 |
|---|---|
| 맵 · 차량 | Town10HD, Tesla Model 3, 주변 차량 70대 |
| 카메라 | 시야각 120° 4대, Cam2BEV와 같은 배치 (482×206 → 192×120) |
| 정답 | 차 위 50 m 하향 분할 카메라, 앞뒤 71 m × 좌우 44 m → 256×160 |
| 규모 | 1만 장(237 에피소드), 5만 장(1,174 에피소드), 시연 60초 600세트는 학습 제외 |
| 학습 | Google Colab T4 — 1만 장 약 49분, 5만 장 약 4시간 |

## 바로잡은 문제

- 선형 탐침 R²가 −3,420으로 나온 원인: 구간별로 따로 계산한 평가 방법 → 전체 기준으로 수정
- 지도 가운데 내 차 자리가 차량 IoU를 1.5배 부풀림 → 평가에서 제외하고 다시 채점
- 차체 가운데 기준으로 단 카메라가 뒤 화면의 34%를 가림 → 뒷바퀴 축 기준으로 변경

## 한계와 향후 과제

- 대각선·넓은 교차로처럼 드문 구조는 못 맞힘 (대신 엔트로피가 높아져 모른다는 것은 드러남)
- 입력이 분할 영상이라 인식 단계는 다루지 않음 → RGB 입력
- CARLA 결과는 한 맵 · 시드 하나 → 다른 맵으로의 일반화
- 5만 장 모델에 가끔 도로 위 기둥이 섬 (기둥류를 정답에서 뺀 영향으로 추정)

## 폴더 구조와 실행

```
├── notebooks/     Google Colab 노트북 (단계별)
├── carla/         CARLA 시연 녹화 · 학습 데이터 수집 스크립트 (로컬 Ubuntu)
├── environment.yml
└── docs/          README 이미지 · 시연 영상
```

| 노트북 | 내용 |
|---|---|
| `RV_01_data_check` | Cam2BEV 데이터 내려받기와 확인 |
| `RV_02_preprocess` | 전처리, IPM 기준 점수, 데이터 로더 (`rv_common.py`) |
| `RV_03_train` | 결정적 모델 · VED 학습 (β, 잠재 차원 비교) |
| `RV_05_carla` | CARLA 녹화 주행에 Cam2BEV 모델 적용 |
| `RV_06_carla_train` | CARLA 수집 데이터로 미세 조정 · ipm_ved 학습, 시연 영상 |
| `RV_07_restore` | (번외) 블록 화면 → 사진 같은 화면 |

노트북은 Colab에서 Google Drive(`MyDrive/reality_view`)를 연결해 실행합니다. 데이터와 학습한 가중치는 Hugging Face에서 받을 수 있습니다.

CARLA 데이터는 CARLA를 Colab에서 돌리기 어려워 로컬 Ubuntu 노트북에서 모았습니다.

```bash
conda env create -f environment.yml
# CARLA 0.9.15 서버 (백그라운드)
./CarlaUE4.sh -prefernvidia -quality-level=Low -RenderOffScreen -nosound

python carla/stage5_record.py --test          # 카메라 배치 점검
python carla/stage5_record.py --seconds 60    # 시연용 60초 녹화 (학습 제외)
python carla/stage6_collect.py --test         # 2분 시험 수집 → 예상 시간 출력
bash carla/run_overnight.sh 50000             # 본 수집 (서버가 죽으면 재시작 후 이어서)
```

## 기술

`Python` `PyTorch` `VAE / VED` `U-Net` `Cam2BEV` `CARLA 0.9.15` `Ubuntu 22.04` `Google Colab` `Hugging Face`

## 참고 문헌

- Reiher et al., *A Sim2Real Deep Learning Approach for the Transformation of Images from Multiple Vehicle-Mounted Cameras to a Semantically Segmented Image in Bird's Eye View*, ITSC 2020
- Lu et al., *Monocular Semantic Occupancy Grid Mapping with Convolutional Variational Encoder-Decoder Networks*, IEEE RA-L 2019
- Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014
- Higgins et al., *β-VAE*, ICLR 2017
- Ronneberger et al., *U-Net*, MICCAI 2015
- Dosovitskiy et al., *CARLA: An Open Urban Driving Simulator*, CoRL 2017
