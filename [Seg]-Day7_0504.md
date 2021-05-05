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

