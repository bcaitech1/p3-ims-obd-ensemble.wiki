## 피어세션 요약

- **5월 2일 (일) 4시 추가 피어세션!!** \
초심으로 돌아가서 심플한 걸로 시도해 봅시다. 수달님은 분명 강의에 나오는 내용만 사용했을 것.
- 준철님 stratified k-fold 코드 깃에 올리심.
- Dataloader에서 get하지말고 df로 저장해놓고 불러오면 속도 빨라짐.
- 쓰레기 데이터가 아니라 데이터가 쓰레기라서 학습 방법에 대한 고민보다도 \
stage 1처럼 데이터를 건드려야 보다 robust한 모델이 될 것 같다.
- 배터리 아웃라이어 → 테스트셋은 일반적인 건전지만 있으므로 ground-truth를 수정해도 될 것 같다. \
train, val의 unk은 대부분 작은 픽셀인데 큰 영역에 해당하는 unk은 그냥 잘못 라벨링된 거 같음. \
→ unk만 보지말고 라벨 순서대로 덮어씌워서 최종적으로 라벨링되는 마스크를 보고 생각해보자!! \
→ unk 주변 픽셀의 클래스를 참조해서 수정하는 것 어떨지. 
- focal loss 안 좋은 이유: 특징이 없는 unk를 틀렸을 때 그 클래스에 웨이트를 더 많이 주다보니 모델이 망가지는 것 같다. \
**가벼운 백본 모델은 CEloss를 쓰는 걸로!!**
- **DeepLabV3Plus - backbone** 실험했던 것들 \
    ResNet101, SE_ResNet101, SE_ResNext101, ResNet50(= efficient_b1과 성능 비슷) \
    timm-EfficientNet_b4(noisy-sutdent) - 주영님. 형민님 (aug 다름) \
    ⇒ 백본이 무거워질수록 성능이 내려가는 느낌. \
    캐글에서 모델도 가볍게 efficient_b0 + flip만 한건데 성능이 좋았다. \
    데이터가 너무 적어서 그런지 큰 모델로는 적합이 잘 안 되는 것 같다. \
    파라미터 수가 적을수록 일반화 성능 향상 ( EfficientNet < ResNet )

- **Augmentation**  \
Normalize는 안 하는게 나을 것 같다.  flip. cutout은 대부분 꼭 들어가있는 편이다. \
cutout의 효과가 있다면 cutMix도 효과가 있을 것 같다. \
EfficientNet처럼 큰 모델은 저장을 많이 할 수 있으니까 aug를 많이 적용하는 게 좋고  \
DeepLabV3Plust처럼 덜 무거운 모델은 약하게 주는 게 좋다.
- 앙상블 →  확률값에 루트 씌워서 soft voting하면 효과가 좋다. (기민님 stage2 비결)

---

## [실험 내용 및 결과 공유]

### 준철님 (EMANet - 트랜스포머 계열)

- CosineAnnealing(T_0=10, T_multi=2)로 130에폭 실험해봄 → 0.58까지 나옴 \
오버피팅 될수록 mIoU가 점점 오른다.
- 가벼운 모델에서 큰 learning rate로 빠르게 탐색하다가 mIoU가 팍 튀는 에폭에서 끊어내는 게 어떨까?? \
train과 test의 분포가 다른거 같다. 그래서 학습하면 할수록 되려 틀리는 현상이 발생하는 것 같다. \
약간 과소 적합일 때 성능이 잘 나올지도 모른다. 최적화가 아닌 일반화를 목표로!!!
- swin transformer : end-to-end transformer. 비전을 전부 transformer로 해결 \
트랜스포머가 백본. 디코더에 다른 모델(우퍼넷.유넷 등등)로 붙여쓰는 모델 \
트랜스포머-DeepLabV3Plus를 연결할 수 있지 않을까?? \
논문 결과로는 detection, segmentation, classification에서 전부 SOTA 찍음 \
ViT처럼 인코더에서 픽셀 쪼개서 학습. \
weight를 제공하는데 백본에 대한 건지 전체 classifier까지의 weight인지 모르겠다.

---

### 형민님

- 2일차에 0.6203 찍은 모델에서 lr schduler. Adamw 등등 뭔가 추가할수록 자꾸 성능이 떨어짐.

---

### 기민님

- Sampler : 이미지 개수가 적은 순서대로 라벨 부여해서 배치별로 균등하게 나눠줌. \
→ cv = public LB = 0.58 똑같아짐. (resnet50) \
샘플러 안 쓰면 배터리.unk는 무조건 0... \
형민님은 샘플러 안 쓰고 se_resnet101로 해도 배터리 mIoU=0.5 (14에폭에서 0.4로 급상승) \
누리님은 256 사이즈로 하니까 9에폭부터 조금씩 증가해서 최종 0.65 (배터리 객체 크기가 작아서 그런가?)
- 다시 심플하게 CE, se_resnet50 으로 실험해볼 생각.

---

### 주영님

- DeeplabV3Plus(efficient_b4)  \
batch 8, accumulation step=2, drop_last=True  \
dice + CE loss. 40에폭대가 잘 나온다.  \
→ 0.6172  (형민님은 efficient 잘 안 나오는데 주영님은 잘 나옴)  \
→ b3, b6 동시에 돌리고 있는데 학습 곡선은 비슷함. 무겁다고 좋은 게 아닌 것 같다.  \
→ CE loss만 써보는 게 어떨지??
- resnest101 + 우퍼넷 실험 중  &  Pseudo-labeling 적용 중.

---

### 민정님

- HRNet 실험 중. 에폭 당 한 시간 소요.  \
pretrained model이 없어서 성능이 잘 안 나오는 것 같아 포기함...ㅠㅠ
- **[UNKNOWN threshold test]**  \
unk 빼고 학습 한 다음, softmax 취했을 때 확률값이 어떤 기준을 넘지 못하면 unk로 분류.  \
→ threshold를 결정하는 게 어려울 듯한데, 학습이 제일 빠른 UNet으로 실험해보면 어떨까.

---

### 누리님

- RandomCrop(256,256)으로 학습한 뒤, unoverlapping sliding window로  \
(512,512) 원본 이미지를 4분할 해서 따로 inference 해야한다.
- 형민님의 hard augmentation 모델에서 가벼운 백본으로 (SE_ResNet50, Wide_ResNet)  \
augmentation 하나씩 빼면서 실험해보기 (우선, cutout부터!!!)
- Fast AutoAugmentation 논문 공부해보기.  \
classification으로 되어 있어서 segmentation으로 바꿔야 함