---
### 기민님 실험 결과
- 베이스라인 validation < 0.3 \
  성능이 매우 낮아서 함정이다. (U-Net보다 나쁜듯) \
  기본 20에폭이고 학습하는 데 30분 정도 걸린다.
- **심각한 클래스 불균형** (paper - 7000개, unknown - 128개, battery - 50개)
- focal loss (gamma=1)는 효과가 별로 없다. → 배경이 다 똑같지 않기 때문. 크로스 엔트로피가 나을 듯.
- **DeeplabV3** (**batch < 5**, backbone=resnet101)로 실험 중. \
  6시간 동안 12에폭 돌다가 cpu 초과..!
- Augmentation(좌우반전, 밝기조절)만 했는데 오버피팅 훨씬 개선됨.
- 비닐 안에 종이상자만 담겨 있는 이미지도 있다. 배경이 풀숲, 낙엽인 것도 있다.

---
### 주영님 medical (binary) segmentation 대회

- Cutmix, class imbalance \
[https://hoya012.github.io/blog/segmentation_tutorial_pytorch/](https://hoya012.github.io/blog/segmentation_tutorial_pytorch/) \
[https://github.com/Britefury/cutmix-semisup-seg](https://github.com/Britefury/cutmix-semisup-seg)

- medical 특성상 binary이기 때문에 U-net이 좋고 deepnet은 별로다. \
인코더로 가벼운 모델인 EfficientNet_b1,2를 선호.
- SegLoss \
  [https://github.com/JunMa11/SegLoss](https://github.com/JunMa11/SegLoss) \
  [https://arxiv.org/pdf/2006.14822.pdf](https://arxiv.org/pdf/2006.14822.pdf) \
  [https://www.kaggle.com/bigironsphere/loss-function-library-keras-pytorch](https://www.kaggle.com/bigironsphere/loss-function-library-keras-pytorch)
- lr scheduler : CosineAnnealing 

---
### 논문왕 준철님

- 인코더-디코더 구조로 된 모델이 배경 찾는 데 좋은 성능을 낸다.  ex) COCO 데이터

- SOTA 논문: b7 모델 쓰는데 우리 데이터는 안 돌아갈 듯.
  1) Strong data augmentation
  2) Pre-training  →  장점: 빠른 학습. 적은 데이터  \
    ex) EfficientNet_b7 with noise-student + randomAugmentation
  3) Self-training  →  pseudo-labeling의 어려움을 해결하고자 도입 \
     Teacher model을 (COCO, augmented pascal, imageNet)로 학습시켜서 pseudo-labeling. \
     **어떤 모델이든 strong augmentation + self-training  →  seg, det 태스크 전부 성능 향상** 

- Vision transformer도 segmentation으로 나온 게 있다. \
트랜스포머는 픽셀 단위로 attention을 하기 때문에 시도해볼 만 하다. (이미지 수가 적은 것과 관련이 없다.)
- fast AI  [https://github.com/fastai/fastai](https://github.com/fastai/fastai)

---
### 추후 실험해보기

- 민정님의 실험 부탁 \
  SOTA 논문  [https://arxiv.org/pdf/2005.10821v1.pdf](https://arxiv.org/pdf/2005.10821v1.pdf) \
  백본 resnet50  [https://github.com/Song-Jingyu/PointPainting](https://github.com/Song-Jingyu/PointPainting)
- k-fold, TTA  →  엄청 오래 걸릴 듯.
- CutMix
- batch size = 1   →   cpu 초과 이슈 & 적은 데이터
- 이미지 4분할 학습 → 인퍼런스할 때도 4등분해서 예측한 뒤 합쳐야 함.
- Loss 수정: Cross Entropy + SegLoss (또는 mIOU 관련 loss)

---
### 경진대회 타임라인

- 1주차 \
 (화) EDA (강의에 나온 게 거의 전부일 듯) \
(화~일) 각자 싱글 모델 실험 \
  무슨 모델부터 써볼지 모르겠다면  →  [https://github.com/qubvel/segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch)
- 2주차 \
(월) 데이터 전처리 먼저 통일  →  한 사람이 파이프라인 정리하기 \
(수) 앙상블 시작 \
    이상적인 목표: 성능이 비슷하게 좋은 싱글 모델 6개 앙상블 \
    트랜스포머 같은 다른 모델은 성능이 조금 낮아도 됨 \
    모델마다 더 잘 예측하는 클래스를 분석해서 앙상블 해야 효율적일 듯.