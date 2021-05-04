## 피어세션 요약

- **k-fold, TTA, pseudo labeling 무한 반복** \
테스트에 프라이빗 데이터까지 주어져 있어서 pseudo labeling을 반복 사용하면 된다. \
pseudo labeling - 기민님이 추출한 마스크(카톡방 zip파일)로 학습시키기!! 
    - pseudo-labeling 2호기 weight \
    [https://drive.google.com/file/d/1y9vDWA8H7P2B6-xHgC8Jfmjw1YIMtztl/view](https://drive.google.com/file/d/1y9vDWA8H7P2B6-xHgC8Jfmjw1YIMtztl/view)
- **backbone : 조금 더 깊은 EfficientNet 다시 해보기 (주영님.민정님)**
- **Augmentation :** flip. cutout 꼭 넣기. TTA는 flip만. \
기민님: RandomBrightnessContrast, GridDistortion 빼는 게 좋았다. \
준철님: RandomBrightnessContrast(brightgap, contrastgap = 0.1, p=0.5)로 했을 때 성능 오름. \
⇒  Augmentation을 각자 모델에 최적화 했으니까 큰 틀에서 실험하기. (민정님)  \
   현재 SOTA : Efficient, Hard augmentation - Colorjitter(0.5,2.0)
- **앙상블 방법 고민** 
1. k-fold, pseudo labeling한 모델을 전부 모아서 TTA 하기 
2. 각자 TTA까지 한 결과를 모아서 soft voting 하기
- **k-fold 나누는 기준** \
준철님 : annotation 수가 적은 클래스부터 1/5씩 (seed=21) \
주영님 : random split (seed=42) \
기민님 : 클래스가 별로 없는 이미지부터 11개로 라벨링.
- 기민님 : Early stop 5 → 로컬 mIoU = 0.5~0.57 정도로 나옴 \
형민님 : 보통 로컬 mIoU = 0.5에 수렴해야 리더보드 잘 나옴. \
첫번째 오버피팅 구간에서 끊는게 좋을 듯!
- 다음 대회 참고: [https://hoya012.github.io/blog/Bag-of-Tricks-for-Image-Classification-with-Convolutional-Neural-Networks-Review/](https://hoya012.github.io/blog/Bag-of-Tricks-for-Image-Classification-with-Convolutional-Neural-Networks-Review/) \
이미지 분류대회 → 라벨 스무딩. 코사인어닐링 필수!!  \
학습시간이 오래 걸리니까 데이터 일부만 이용해서 어떤 모델, optimizer, loss, augmentation 등등을 빠르게 파악하는 게 좋다.

---

### 다른 조 염탐

- **[18조] 김홍엽.김효진.박성훈.오혜린.박성배.김유지** \
0.68 숨김. multi-head 앙상블. 슬랙에 아무것도 안 나옴. 철저히 숨겼다..!
- [9조] 김수호.이상건.이승현.이정환.조영민.홍채원 \
실험기록: [https://www.notion.so/P-stage3-seg-b603e4731a20405aba74a635d80d06ba](https://www.notion.so/P-stage3-seg-b603e4731a20405aba74a635d80d06ba) \
seed=21, efficient 위주로 사용 중. \
수도 라벨링은 생각보다 성능이 좋지 않습니다 라고 작성했음.
- [16조] 강민용.이정현.노원재.김채현.황정현 \
실험기록: [https://www.notion.so/Team-Project-Manager-d7c470a85c814110993a2c784010d90a](https://www.notion.so/Team-Project-Manager-d7c470a85c814110993a2c784010d90a)  \
점수 숨김.  CRF 써서 점수 크게 향상.
- [11조] 박소현 → 점수 숨김. (이아름.정지영.조성진.최재혁.배수민) \
private 깃허브 사용. 
- [3조] 이재영  → 점수 숨김. (서석민.서주원.이근재.이동빈.김원호) \
멘토님께 질문: [https://bcaitech1.slack.com/archives/C01VAU40Q6R/p1620121331010700](https://bcaitech1.slack.com/archives/C01VAU40Q6R/p1620121331010700)
- [10조] 이진성 → 0.65로 추정되는 점수 숨김. (김민수.김상현.남지인.이주남.장형주) \
실험기록: [https://www.notion.so/524a6b0d90924c208fda48e07a7a4a39](https://www.notion.so/524a6b0d90924c208fda48e07a7a4a39)