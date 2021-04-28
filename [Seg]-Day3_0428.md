## 피어세션 요약

- 하이퍼 파라미터 집착 NO!!! \
  큼직한 실험 "모델, loss, aug, 일반화" 위주로 시도해보기
- 배터리 클래스 보충 \
  외부 데이터를 다운 받았는데 annotation만 가능하면 검증에 사용할 수 있을 듯! \
  → spectral clustering으로 annotation 해보겠습니다.
- Pseudo-labeling 가능한지 문의해보기. \
  DeeplabV3Plus로 pseudo-labeling해서 티쳐모델로 사용???

- **Loss function :** CE, Dice Loss, CE+Dice,
- **모델 아키텍쳐 : DeepLabV3Plus, EMANet, UNet++** \
  민정님 - HRNet 기대 중
- Augmentation 하드하게 적용하기 \
[https://neptune.ai/blog/image-segmentation-tips-and-tricks-from-kaggle-competitions](https://neptune.ai/blog/image-segmentation-tips-and-tricks-from-kaggle-competitions) \
augmentation 순서도 영향이 있다!! resize,crop 배치하는 순서 조심하자. \
캐글 보면 거의 binary segmentation이긴 해도 전부 하드하게 줌. 
- 형민님 모델에서 최적의 augmentation 조합 찾기 \
[https://github.com/JeongMyeong/lotte-visionAI-competition/](https://github.com/JeongMyeong/lotte-visionAI-competition/)

---

## [실험 내용 및 결과 공유]

### 준철님 (EMANet - 트랜스포머 계열)

- lr = 1e-6 작게, 에폭 많이 → 천천히 학습해야 안정적. \
  다만, lr이 너무 작으면 수렴이 느리니까 1e-6보다 크게 해보기.
- Auto augmentation, random augmentation 적용해보기.
- self-training 잘 되면 detection도 노려볼 수 있음.

- [데이터셋의 특징] \
객체가 크지 않아서 대부분 background.  \
배경인데 background로 라벨링 되어 있지 않은 건 종이/비닐로 되어있다. \
**비닐을 이기는 건 없다!!! 비닐 비닐 비닐!!!!** \
위에서 바라보거나 (rotation 유용할 듯) 옆에서 바라보는 사진이 대부분. \
그늘진 부분도 있음  →  밝기에 대한 증강이나 Invert 쓰는 게 좋을 듯. \
오류 데이터도 있음. 딱 봐도 플라스틱인데 비닐로 라벨링.
- valid, LB 성능 차이나는 이유  \
valid : 장갑.신발 위주,  test : 옷.수건.신발 위주
- **건전지 - valid 2개 존재. test에는 4개 → mIOU에 영향을 크게 준다!!**  \
옷이나 배터리는 다른 객체랑 섞여있지 않는 싱글인 경우가 많음.
- Test set에는 낙엽 배경의 길바닥에 떨어져 있는 single object인 이미지가 많다. \
즉, 난이도가 낮은 편이라서 valid보다 LB가 후하게 나오는 것 같다.
- 스티로폼은 흰색 뿐이라서 grayscale aug사용시 조심해야 할듯.
- train 2617개, valid 655개 → train으로만 학습하기엔 데이터가 너무 적음. \
test 837개라서 batch=4로 나누면 1개 남아서 inference 불가능. \
(채널을 포함하지 않은채로 dataloader에서 나옴)

---

### 형민님

- 어제 실험 결과 \
**DeepLabV3Plus** (SE_ResNet101, batch=16, image_size=512) \
Adam (default),  lr scheduler는 안 썼음  \
⇒ 20에폭 쯤 멈춤  **loss = 0.29, mIOU = 0.46**  \
⇒ 15~25에폭 정도가 적당한 듯. 그 뒤로는 오버피팅.

- mIOU 오르락내리락한다. \
→ valid loss가 16,24,35 에폭에서 한 번씩 꺾일 때마다 결과 제출해봄. \
→ best mIOU 기준으로 제출하면 리더보드 잘 나옴.

- 어제 잘 때 돌려놓은 게 성능이 내려간 이유가 batch_size 때문? optimizer 때문?  \
→ weight_decay 같은 하이퍼 파라미터 조정하는 것보다 다른 큼직한 실험이 우선!!

- [기민님 실험 부탁]  \
리더보드 0.62 나온 거(hard aug)에서 CustomLoss (Dice+CE 1:1)로 바꿔보기
- [주영님 실험 부탁]  \
Auxiliary parameter 추가 (중간에 가지를 쳐서 다시 로스를 전달)

```python
aux_params = dict(pooling='avg', # one of 'avg', 'max'
                  dropout=0.5, 
                  activation='softmax', 
                  classes=12, 
             )
```

- nohup, tmux  →  서버만 안 꺼지면 프로세서로 돌려놓을 수 있다. \
  nohup 로그도 저장됨

---

### 기민님

- pretrained weight로 4에폭까지는 인코더 freeze하고 디코더 먼저 학습시키는 중.
- DeepV3+로 갈아타고 CustomLoss, CE 실험 중. \
best loss보다 best mIOU로 저장한 모델이 리더보드 상에서 더 잘 나옴. \
DeepV3는 CE가 잘 나오고 V3+는 CustomLoss가 잘 나옴.  \
모델별로 로스를 다르게 사용해야 할 듯.
- k-fold (object 개수로 균등하게 뽑아서?) → 어제 오피스아워 때 나왔던 것 같다.
- 인코더 다음 레이어에 classifier를 붙여서 쓰레기 분류를 하고 디코더 쪽에서 segmentation. \
→ 인코더 쪽에 gradient vanishing 문제를 해결한다. \
멀티라벨링 : 쓰레기가 뭐가 있는지 (인코더 집중학습) 또는 객체개수 라벨을 추가
- 라벨 스무딩 : segmentation에는 사용한 전적이 없음.... 배경 때문에 안 쓰는 건가??
- torch.optim.lr_scheduler.ReduceLROnPlateau : 더이상 loss 감소하지 않을 때 lr을 줄인다.

---

### 주영님

- UNet++로 갈아탐.
- 베이스 안쓰고 직접 짜서 실험중.
- 배터리가 valid랑 합치면 19개. seed=42로 하면 fold 별로 비슷하게 분포되어서 괜찮을 듯.
- 모델이 예측한 csv(pseudo-labeling한 셈)를 이미지로 봐서 재학습시키면 성능이 올라갈 듯.

---

### 민정님

- ASGNet [https://github.com/Reagan1311/ASGNet](https://github.com/Reagan1311/ASGNet)  \
  최신 논문, PASCAL 5등, weight도 있음
- HRNet [https://github.com/HRNet/HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) \
배치사이즈 1로 해도 train 시작하자마자 메모리 100MB 부족해서 터지고 있음 (P100) \
파라미터 수가 그렇게 많지 않아서 가벼웠던 거 같은데...??? \
이미지 사이즈 줄여서 시도해볼까 고민 중. \
인코더-디코더 구조. 백본은 hrnet. 뒷단에 OCR 붙임.

---

### 누리님

- DeepLabV3 - Resnet101  \
Resize(256,256) + augmentation 실험해봤는데 512보다 훨씬 낮게 나옴.. \
**Randomcrop(256,256)으로 해보기**

- 민정님 HRNet 실험 → V100 빌려드림.

- 형민님 hard augmentation 모델에서 하나씩 빼보면서 실험하기 \
우선, 중간중간 구멍뚫어서 배경으로 처리하는 CutOut부터 확인해보기 \
SOTA 논문에서는 flip, randomcrop은 전부 넣음. \
256으로 crop하고 제로패딩? 256으로 crop하고 resize??  \
흑백으로 aug 하는 건 스티로폼 클래스에는 조금 불리하다.