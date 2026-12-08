추천시스템 레포트 과제 — cMF와 BPR
데이터는 movielens_1m_eval.csv를 사용한다. split == "train"으로 학습하고 split == "test"로 평가한다. 평점이 있는 칸을 행동(implicit 데이터)으로 본다. 평가는 유저마다 학습 데이터에서 본 아이템을 제외한 전체 아이템의 Top-10 추천 목록으로 하며, 테스트 데이터의 아이템을 정답으로 하여 Recall@10과 NDCG@10(Normalized Discounted Cumulative Gain)을 구한다. NumPy와 pandas로 직접 구현한다. 하이퍼파라미터는 각 문제에 주어진 범위 안에서 정하고, 사용한 값을 함께 보고한다.
- resources/dataset/movielens_1m_eval.csv
- 아래 문제들에 대하여 시각화하면 더욱더 편리하게 볼 수 있다면 outputs에 시각화한 이미지들을 저장해주셈.
- ./.agents/skills/projects에 저장해둔 AIRecommendationDecomposition 문제의 변형판 느낌이 꽤 있으니, 적극적으로 참고바람. (다만, ./AGENTS.md의 규칙들은 지키며)

<br>

문제 1. implicit 데이터 변환
학습 데이터로 선호 p와 확신 c를 만들고, 선호가 1인 칸과 0인 칸의 수를 구하라. 학습 데이터의 평점 수로 순위를 매기는 인기 추천의 Recall@10과 NDCG@10을 구하라.
- c = 1 + αr (r은 평점, 평점이 없는 칸은 r = 0)

문제 2. cMF 학습
ALS(Alternating Least Squares)로 cMF(confidence-weighted Matrix Factorization)를 학습하고, Recall@10과 NDCG@10을 인기 추천과 비교하라.
- d: 16 ~ 64, λ: 1 ~ 100, α: 0 ~ 10, 반복: 5 ~ 20회

문제 3. α 비교
문제 2의 설정에서 α만 바꾸어 학습하고, Recall@10과 NDCG@10을 비교하라.
- α: 0 ~ 40 범위에서 4개 이상

문제 4. BPR 학습
BPR(Bayesian Personalized Ranking)을 SGD(Stochastic Gradient Descent)로 학습하라. 음성 아이템은 유저가 학습 데이터에서 보지 않은 아이템 중 균등하게 추출한다. epoch별 Recall@10과 NDCG@10을 그래프로 그려라.
- d: 16 ~ 64, η: 0.01 ~ 0.1, λ: 0.001 ~ 0.05, epoch: 10 ~ 30

문제 5. 음성 샘플링과 모델 비교
문제 4의 설정에서 음성 아이템을 학습 데이터의 평점 수에 비례하여 추출하도록 바꾸어 학습하라. 인기 추천, cMF(문제 3에서 NDCG@10이 가장 높은 α), BPR(균등 추출), BPR(인기 비례 추출)의 Recall@10과 NDCG@10을 표로 비교하라.
