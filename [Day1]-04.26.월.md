## 13조 Ensemble

우리 팀 밸런스 최고✨

### 조원 소개

- 김기민_T1012 (29살) : V100 간택남 \
초등~고등학교까지 컴퓨터(자바.C++) 공부. (정보 올림피아드 출전경험) \
토목 전공 후 토목 회사 다니다가 꼰대 많아서 탈주. 토목 회사 안 가려면 AI 열심히 해야 함ㅋㅋㅋ \
영어가 약점이라 논문 읽기 어려움. 직접 실험해보는 게 잘 맞는 엔지니어 타입!! \
캐글 상위 랭커들이 작성한 글을 자주 염탐하며 아이디어를 얻는 편 \
핫식스 좋아요. 축구 관람 좋아했는데 무관중 되면서 노잼...

- 김준철_T1035 (27살) : 논문 읽기가 제일 쉬웠어요 \
전기전자 전공. 졸논 쓰다가 개발에 흥미 느껴서 AI로 환승. 회로 극혐ㅋㅋㅋ \
코딩하다가 막히는 이유를 찾기가 어려워서 코딩 속도가 느림. 논문 읽기에 주력할 예정. \
'키워드+서베이'로 검색해서 인용 수가 높거나 최신 논문을 주로 읽는다. \
맥주는 하이네켄. 토트넘 팬이에요.

- 김형민_T1047 (26살) : 맥주는 스텔라 \
전자과 졸업 후 부캠으로 환승. 회로 극혐ㅋㅋㅋ \
서울 거주. 2000원짜리 컵 닭강정을 좋아함. \
맥주는 스텔라. 소주는 별로.

- 송누리_T1106 (28살) : PPT 걱정 말고 1등만 해주세요 \
수학 전공. 척척석사. 서울 거주 \
파이썬 초보라서 엔지니어 보다는 논문 서치나 결과 분석, 자료 정리가 잘 맞는 편. \
P stage를 위해 자발적으로 AI감옥에 갇힘 (8 to 22) \
맥주는 IPA. 고양이와 미라클 모닝에 진심인 편

- 이주영_T1164 (29살): 말해모해 Stage1 1등 갓주영 \
전자과 석사 졸업. 회로 & 저항 계산 극혐ㅋㅋㅋ \
MATLAB 쓰다가 파이썬으로 갈아탄 지 얼마 안 됨. \
PPT, 보고서 작성 싫어요 \
맥주는 하이네켄. 바르셀로나 팬이에요.

- 조민정_T1195 (28살) : 깃 마스터 \
유일한 컴공. 개발 극호. 논문 불호. \
보안. 하드웨어 쪽 근무 경험. (C, C++, 자바 등 웹 언어 위주) \
논문에 구현된 코드를 pytorch로 바꾸고 속도 빠르게 튜닝하는 걸 좋아함.

---

### 그라운드 룰

- 고정 피어세션 불참 시 미리 말하기. 소통은 24시간
- 유레카 하면 아무때나 피어세션 열기!!!
- 깃허브 주소 : [https://github.com/bcaitech1/p3-ims-obd-ensemble](https://github.com/bcaitech1/p3-ims-obd-ensemble)
- 실험 내역 기록하기 (중복 실험 NO!!) \
→  실험하기 전에 깃에 올리기 \
→  commit template 따르기. 각자 브랜치 만들기 \
→  몇 번 커밋에 어떤 하이퍼 파라미터로 실험했는지 이슈에 기록하기

- 코딩 컨벤션 맞추기 (컨플릭트 NO!!) \
[https://www.python.org/dev/peps/pep-0008/](https://www.python.org/dev/peps/pep-0008/)   (블랙 모듈)
- 실험 결과 저장 **(csv 파일 저장!!!) \
probability(logit) 값도 피클로 저장**해두면 앙상블할 때 시간 절약할 수 있다.
- 멘토님을 어떻게 활용할 지 고민해보기  ex) 논문 추천
- 여러분 독성 말투 안돼요^^

---

### 기민님 실험 결과

- 베이스라인 코드의 성능이 매우 낮아서 함정이다. (U-Net보다 나쁜듯) \
기본 20에폭이고 학습하는 데 30분 정도 걸린다.
- **심각한 클래스 불균형** (paper - 7000개, unknown - 128개, battery - 50개)
- focal loss (gamma=1)는 효과가 별로 없다. → 배경이 다 똑같지 않기 때문. 크로스 엔트로피가 나을 듯.
- **DeepNet_v3** (**batch < 5**, backbone=resnet101)로 실험 중. \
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