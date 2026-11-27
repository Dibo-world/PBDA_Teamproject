# Revision Guide — 실행 가능한 설계 명세

> 진행 상태: 섹션 0–12는 논의 후 승인된 설계 명세다. 문서는 목표 구현을 정의하며, 신규 `Model/revision_pipeline/` 코드 구현이나 기존 legacy 코드의 IF 제거가 완료되었다는 의미는 아니다.

## 0. 전체 구조 및 디렉토리/네이밍 규칙

### 0.1 데이터 경로

원본은 데이터셋별 `raw/`에 보존하고, 처리 결과는 실행별 `processed/` 하위 경로에 저장한다.

```text
data/
└── <dataset>/
    ├── raw/
    │   └── 원본 파일
    └── processed/
        └── <run_id>/
            ├── manifest.json
            ├── invalid_events.csv
            ├── 01_raw_loaded.csv
            ├── 02_missing_removed.csv
            ├── 03_duplicates_removed.csv
            ├── 04_valid_events.csv
            ├── 05_kcore_k3.csv
            ├── inventory_history.csv
            ├── preprocessing_statistics.csv
            ├── split_80-10-10/
            │   ├── train.csv
            │   ├── validation.csv
            │   ├── test.csv
            │   └── inventory_test_snapshot.csv
            └── split_70-10-20/
                ├── train.csv
                ├── validation.csv
                ├── test.csv
                └── inventory_test_snapshot.csv
```

실험 산출물은 각 split 폴더 안에서 `retrieve/`와 `rank/`로 구분한다.

```text
split_80-10-10/
├── retrieve/
│   └── seed_42/
└── rank/
    ├── loss_infonce/seed_42/
    └── loss_bpr/seed_42/
```

### 0.2 run ID와 파일명

- `<run_id>`는 dataset, split 설정 집합, k-core 기준, UTC 실행 시각을 포함한다.
- 예: `retailrocket_80-10-10_70-10-20_k3_20261125T005226Z`
- 단계 CSV는 `01_`, `02_`처럼 실행 순서를 접두사로 표현한다.
- 파일명과 열 이름은 처리 단계, 데이터 역할, 지표를 명확히 드러내야 한다.
- split CSV에는 canonical 열만 저장한다. 설정과 cutoff는 `manifest.json`에 둔다.
- 각 실행은 입력 데이터, 코드, 설정, 라이브러리 버전, 산출물 hash를 기록한다.

### 0.3 확장 구조

데이터셋별 로더와 canonical 변환을 분리한다. 신규 데이터셋은 공통 전처리/모델 코드 대신 dataset adapter를 추가해 입력 파일과 원본 열을 canonical 스키마로 변환한다.

## 1. 데이터셋 스펙

### 1.1 1차 대상과 원본 파일

1차 데이터셋은 Retailrocket이며, 원본 파일은 `data/retailrocket/raw/`에 수정 없이 둔다.

| 원본 파일 | 핵심 열 | 용도 |
|---|---|---|
| `events.csv` | `timestamp`, `visitorid`, `itemid`, `event`, 선택적 `transactionid` | 사용자 이벤트 |
| `item_properties_part1.csv` | `timestamp`, `itemid`, `property`, `value` | 시간별 아이템 속성 및 재고 상태 |
| `item_properties_part2.csv` | `timestamp`, `itemid`, `property`, `value` | 시간별 아이템 속성 및 재고 상태 |
| `category_tree.csv` | `categoryid`, `parentid` | 카테고리 계층 원본 |

### 1.2 Canonical interaction 스키마

원본 열 이름과 파일은 보존하고, 처리 파이프라인 내부에 별도 canonical 레이어를 둔다.

| Canonical 열 | Retailrocket 원본/생성 규칙 | 타입 |
|---|---|---|
| `event_id` | 입력 행 순서로 결정론적으로 생성 | integer |
| `timestamp` | 원본 `timestamp` 유지 | UTC milliseconds, integer |
| `user_id` | 원본 `visitorid`에서 매핑 | integer |
| `item_id` | 원본 `itemid`에서 매핑 | integer |
| `event_type` | 원본 `event`에서 매핑 | string |

허용 이벤트는 `view`, `addtocart`, `transaction`이다. Dataset adapter는 원본 필수 열, 타입 변환, 허용 이벤트, 메타데이터 입력을 검증한다. 다른 데이터셋을 추가해도 downstream은 canonical 열을 사용한다.

### 1.3 재고 및 속성 원본 분류

재고는 별도 Retailrocket 원본 파일이 아니다. `item_properties_part1/2.csv`에서 `property=available` 행을 추출해 processed 산출물로 만든다.

- `raw/`에는 원본 properties CSV를 그대로 보관한다.
- 속성 이력은 `inventory_history.csv`로 추출한다.
- test query 시점별 후보 재고 매칭 결과는 split별 `inventory_test_snapshot.csv`로 저장한다.
- `categoryid`는 Rank 그래프 생성에 사용하며, 이 명세에서는 train cutoff 이전 최신 값을 쓴다.
- properties의 미래 값은 train graph, validation 선택, test query 시점 이전 재고 상태 산정에 섞지 않는다.

## 2. 기존 IF 코드 정리 계획

### 2.1 목표 상태

Isolation Forest(IF)는 현재 파이프라인에서 사용하지 않는다. 전처리, 모델, 실험 실행 경로에서 IF 구현과 설정을 전부 제거한다. 과거 결과는 역사적 설명으로만 남기며, 봇 탐지 근거로 해석하지 않는다.

**주의:** 현재 저장소에는 IF 관련 코드가 아직 남아 있다. 이 섹션은 제거 명세이며, 문서 저장만으로 코드가 제거된 것은 아니다.

### 2.2 제거 범위

| 현재 위치 | 제거 대상 |
|---|---|
| `Model/paper/model.py` | `IsolationForestPreprocessor`, IF import, anomaly score/label, 이상치 제외 분기 및 관련 산출물 |
| `Model/paper_revision/data_protocol.py` | IF import/features, `use_if`, IF 학습·예측, IF audit/statistics/manifest 필드 |
| `Model/paper_revision/model.py` | IF 전처리 별칭, `--use-if`, contamination 인자와 검증 로직 |
| `Model/paper_revision/experiments.py` | IF 조건, ablation schedule, IF 파라미터와 결과 취합 분기 |
| `Model/paper_revision/test_revision.py` | IF 분기 및 IF 산출물에 종속된 테스트 |
| 실행 문서 | IF가 현행 전처리/실험에 필요하다고 안내하는 부분 |

Scikit-learn 의존성은 IF 제거만으로 삭제하지 않는다. 다른 사용처를 확인한 후 실제 미사용일 때만 의존성을 정리한다.

### 2.3 현행 프로토콜

IF를 대체하는 이상치 제거 단계를 추가하지 않는다. 데이터는 결측/중복/유효 이벤트 처리, time split 이전 K-core, 시간 분할을 따른다. IF 전용 CSV와 manifest 필드는 생성하지 않는다.

과거 비교 결과를 문서에 남길 때는 사용한 데이터/분할/평가 규칙과 함께 기록하고, IF 라벨이 봇 식별 결과가 아니라는 제한을 명시한다.

## 3. 전처리 파이프라인

### 3.1 순서

1. 원본 파일 로드 및 원본 행 순서 기반 `event_id` 생성
2. 필수 열 결측/파싱 오류 행 제거
3. 완전 중복 interaction 제거
4. 허용 이벤트만 유지
5. 전체 유효 interaction에 K-core 적용
6. K-core 완료 데이터를 시간 순으로 split
7. 각 단계 산출물, split CSV, 재고 이력, 통계, manifest 저장

### 3.2 결측/유효성 및 중복

- 필수 interaction 열은 `timestamp`, `user_id`, `item_id`, `event_type`이다.
- 결측 식별자, 결측/파싱 불가 timestamp, 정수 ID가 아닌 user/item ID, 허용되지 않은 이벤트 행은 제거한다.
- 제거된 행은 `invalid_events.csv`에 reason과 함께 보관해 감사할 수 있게 한다.
- 중복 키는 `(timestamp, user_id, item_id, event_type)`이다.
- 중복 키가 같으면 첫 번째 입력 행만 유지한다. `event_id`는 중복 판정 키에 포함하지 않는다.

### 3.3 K-core

- Retailrocket 기준 `k=3`, user/item 양쪽에 적용한다.
- 기준은 distinct neighbor 수가 아니라 interaction event 행 수다.
- 각 반복에서 user별/ item별 event 수가 모두 3 이상인 행만 남긴다.
- 제거 행이 더 없을 때까지 반복한다.
- 이 과정은 time split 이전에 전체 유효 interaction에 적용한다.

```text
user/item별 event 행 수 계산
→ user와 item이 각각 3 이상인 행 유지
→ 행 집합이 바뀌지 않으면 종료, 아니면 반복
```

### 3.4 단계 산출물

| 순서 | 파일 | 내용 |
|---:|---|---|
| 1 | `01_raw_loaded.csv` | 원본에서 읽은 event와 생성된 `event_id` |
| 2 | `02_missing_removed.csv` | 필수열 결측/파싱 오류 제거 결과 |
| 3 | `03_duplicates_removed.csv` | 첫 행 유지 중복 제거 결과 |
| 4 | `04_valid_events.csv` | 허용 이벤트만 남긴 결과 |
| 5 | `05_kcore_k3.csv` | 반복 K-core 완료 데이터 |
| 6 | `inventory_history.csv` | properties에서 추출한 재고 변경 이력 |
| 7 | split 하위 CSV | 설정별 train/validation/test 최종 데이터 |

모든 interaction CSV는 canonical 열을 사용한다. raw 원본 파일은 별도 보존한다.

### 3.5 `preprocessing_statistics.csv` 스키마

단계당 한 행인 wide 형식이다. stage 값에는 `raw_loaded`, `missing_removed`, `duplicates_removed`, `valid_events`, `kcore_k3`, split별 partition 이름을 기록한다.

| 열 | 정의 |
|---|---|
| `dataset`, `run_id`, `split_config` | 데이터셋/실행/split 식별자 |
| `stage`, `previous_stage`, `partition` | 현재/직전 단계와 split partition |
| `interaction_total` | 해당 단계 interaction 행 수 |
| `view_count`, `addtocart_count`, `transaction_count` | 이벤트별 행 수 |
| `view_ratio`, `addtocart_ratio`, `transaction_ratio` | 각 이벤트 수 / `interaction_total` |
| `removed_interaction_count` | 직전 filtering stage에서 삭제된 행 수 |
| `removed_interaction_ratio` | 삭제 행 수 / 직전 stage interaction 수 |
| `unique_user_count`, `unique_item_count` | 해당 단계 고유 user/item 수 |
| `removed_unique_user_count`, `removed_unique_item_count` | 직전 filtering stage 대비 감소 수 |
| `removed_unique_user_ratio`, `removed_unique_item_ratio` | 감소 수 / 직전 stage 고유 수 |
| `unique_user_item_pairs` | 고유 `(user_id,item_id)` 쌍 수 |
| `density`, `sparsity` | 아래 공식에 따른 밀도/희소도 |
| `avg_interactions_per_user`, `avg_interactions_per_item` | interaction 총수 / 고유 user/item 수 |
| `median_interactions_per_user`, `median_interactions_per_item` | user/item별 interaction 수 중앙값 |
| `partition_ratio` | split partition의 event 비율; filtering 삭제율과 별도 기록 |

공식:

```text
event_type_ratio = 해당 event 행 수 / interaction_total
density = unique_user_item_pairs / (unique_user_count * unique_item_count)
sparsity = 1 - density
avg_interactions_per_user = interaction_total / unique_user_count
avg_interactions_per_item = interaction_total / unique_item_count
```

비율 값은 0~1로 저장한다. 분모가 0인 비율/밀도는 0으로 꾸며내지 않고 null로 저장한다. Split은 삭제가 아니라 partition이므로 filtering 삭제 열은 null, `partition_ratio`에 분할 비율을 기록한다.

CSV의 한 행은 다음 형태다.

```text
dataset,run_id,split_config,stage,previous_stage,partition,interaction_total,view_count,addtocart_count,transaction_count,view_ratio,addtocart_ratio,transaction_ratio,removed_interaction_count,removed_interaction_ratio,unique_user_count,unique_item_count,removed_unique_user_count,removed_unique_user_ratio,removed_unique_item_count,removed_unique_item_ratio,unique_user_item_pairs,density,sparsity,avg_interactions_per_user,avg_interactions_per_item,median_interactions_per_user,median_interactions_per_item,partition_ratio
```

## 4. 시간 분할과 split 산출물

### 4.1 설정

K-core 이후 interaction을 `(timestamp,event_id)` 오름차순으로 정렬하고 event 행 수 비율로 분할한다.

| split directory | train | validation | test |
|---|---:|---:|---:|
| `split_80-10-10/` | 80% | 10% | 10% |
| `split_70-10-20/` | 70% | 10% | 20% |

같은 timestamp 안에서도 `event_id` 순서로 행을 배정하므로 경계에서 동일 timestamp가 둘 이상의 partition에 나뉠 수 있다. 무작위 split은 사용하지 않는다. 비어 있는 partition이 생기면 정렬된 event 경계를 가장 가까운 위치로 조정하되 각 partition이 비지 않도록 한다.

### 4.2 CSV 및 manifest

각 split의 `train.csv`, `validation.csv`, `test.csv`는 다음 canonical interaction 열만 가진다.

```text
event_id,timestamp,user_id,item_id,event_type
```

`manifest.json`에는 아래 값을 split별로 저장한다.

- split 비율, row count 및 실제 비율
- train/validation/test의 경계 index와 시작 timestamp
- timestamp를 UTC ISO-8601로 변환한 값
- K-core 값과 처리 설정
- 입력 데이터 hash, 코드 hash, 환경/라이브러리 버전, 산출물 hash
- split별 파일 경로와 전처리 통계 파일 경로

## 5. Retrieve — ALS/BPR 후보군 생성

### 5.1 역할과 프로토콜

ALS와 BPR을 각각 pointwise/implicit-feedback 및 pairwise 학습 결과로 독립 점수화한다. 각 모델의 Top-K를 별도 생성한 뒤 사용자별 합집합을 만든다. Retrieve 단계에서 서로 다른 모델 점수를 섞어 후보를 추출하지 않는다. Rank 단계는 이 union을 입력으로 사용한다.

각 dataset/split/seed의 학습은 train만 사용한다. 모델/후보 K 선택은 validation에서 하고 test는 최종 설정 확정 후 한 번 평가한다. Seed 기본값은 `42,43,44`다.

### 5.2 현재 base 파라미터

현행 기준은 `Model/paper_revision/experiments.py`, `model.py`, `learning.py`의 paper_v2 설정이다.

| 파라미터 | ALS | BPR |
|---|---:|---:|
| factors | 128 | 128 |
| 반복/epoch | max 256 iterations, checkpoint 비교 | 최대 128 epochs |
| regularization | 0.02 | 0.03 |
| scale/optimizer | confidence `1 + 2.0 × interaction_weight` | Adam, learning rate 0.001 |
| batch size | 해당 없음 | 65,536 |
| 행동 가중 | view/addtocart/transaction = 1/6/12 | weighted pairwise loss |
| time decay | 적용, half-life 7일 | 동일 train interaction weights 입력 |
| negative sampling | 해당 없음 | popularity |
| device | CPU, 8 threads | `auto` 기본값: CUDA 사용 가능 시 CUDA, 아니면 CPU |

#### ALS checkpoint

- 256 iteration까지 하나의 연속 학습 trajectory로 진행한다.
- 32, 64, 128, 256 iteration에서 factors를 checkpoint로 보존한다.
- 각 checkpoint의 validation Candidate Recall@500을 비교해 최고 checkpoint를 고른다.
- 동률이면 더 이른 iteration을 선택한다.
- iteration별로 학습을 처음부터 재시작하지 않는다.
- 구현은 `scipy.sparse` confidence 행렬과 `numpy.linalg.solve`의 표준 implicit-feedback ALS 업데이트로 단일 연속 trajectory의 32/64/128/256 iteration factor를 평가한다. `--als-iterations`를 낮추는 smoke test에서는 지정된 최대 iteration도 checkpoint에 포함한다.
- Checkpoint selection 평가 모집단은 validation의 positive(addtocart/transaction) 사용자 전체다. train에 없는 사용자는 Recall 0으로 포함한다.
- ALS base iteration은 256이며, factors/regularization/alpha 등 다른 설정을 validation에서 탐색한다.

#### BPR early stopping

- 구현은 최대 128 epochs, `min_epochs=20`, `patience=10`을 사용한다.
- Validation Candidate Recall@50을 우선 최대화하고, recall 동률이면 validation loss가 낮은 epoch를 선택한다. 학습 이력에는 기존 Candidate Recall@500 진단값도 함께 보존한다.
- BPR loss는 train user-item pair의 event/time-decay weight를 평균 1로 정규화해 사용한다. Negative는 train history에 없는 item 중 기본값인 popularity 또는 `--bpr-negative-sampler uniform` 지정 시 균등 분포로 추출한다.
- `device=auto`는 실행 환경에 CUDA-enabled PyTorch가 있을 때 GPU를 사용하고, 없으면 CPU를 선택한다. GPU 사용을 강제하려면 `--device cuda`를 지정한다. CUDA를 명시했는데 사용할 수 없으면 학습 전에 오류를 낸다.
- 이번 환경 확인에서 `.venv`는 `torch 2.11.0+cu128`, CUDA 12.8, NVIDIA GeForce RTX 5070이며 `torch.cuda.is_available()`이 `True`였다. Retrieve의 BPR과 Rank의 LightGCN은 GPU를 사용할 수 있지만, NumPy/SciPy ALS와 전처리는 CPU에서 실행한다. 실제 실행 장치는 각 산출물 `model_config.json`에 기록한다.
- `requirements.txt`의 `torch>=2.1`은 CUDA build를 고정하지 않는다. 다른 환경에서 GPU를 쓸 때는 해당 Python 환경에 CUDA-enabled PyTorch가 설치되어 있는지 먼저 확인한다.

### 5.3 Candidate 생성 및 union

| 파라미터 | 기본값 | 실험값 |
|---|---:|---|
| `als_candidate_k` | 500 | 100, 250, 500, 1000 |
| `bpr_candidate_k` | 500 | 100, 250, 500, 1000 |

기본 비교는 두 모델의 K를 같은 값으로 맞춘다. 별도 ablation에서는 각 K를 독립 변경한다.

- 사용자별 `ALS Top-K ∪ BPR Top-K` 생성
- 중복 키는 `(user_id,item_id)`이며 union에는 한 행만 저장
- 학습에서 본 아이템도 반복 추천을 허용해 후보에 포함
- 모델별 원 score는 Retrieve 후보를 뽑는 데만 사용하며 ALS/BPR 간 raw score를 더하지 않는다.
- Top-K 밖이어도 union에 든 아이템은 ALS/BPR 임베딩 내적으로 양쪽 score를 모두 채운다.
- source Top-K 밖의 source rank는 null, 포함 여부 flag는 false로 기록한다.
- 동점은 item_id 오름차순으로 결정한다.
- 현재 validation artifact는 validation에서 positive event가 있는 모든 사용자를 대상으로 생성한다. Cold user는 source candidate가 없고 coverage/Recall 0으로 남긴다. 저장하는 source 후보는 비교를 위해 Top-1000이며, 기본 union은 Top-500 ∪ Top-500이다.

ALS와 BPR 후보 간 유사도는 같은 K별로 측정한다.

```text
J_u@K = |A_u^K ∩ B_u^K| / |A_u^K ∪ B_u^K|
user-wise mean J@K = warm users의 J_u@K 산술 평균
pooled J@K = sum_u |A_u^K ∩ B_u^K| / sum_u |A_u^K ∪ B_u^K|
```

- Jaccard 주 비교는 `K_als == K_bpr`인 100/250/500/1000 설정이다. K가 서로 다르면 `K_als`, `K_bpr` 조합을 별도 키로 기록한다.
- 후보집합이 하나만 비면 Jaccard는 0이다. 양쪽 모두 비어 분모가 0인 사용자는 평균에서 제외하고 `empty_both_user_count`로 기록한다.
- 평균은 warm evaluation users 기준이다. All-user cold-start 결과는 별도 coverage/Recall 지표로 보고한다.
- Jaccard는 다양성/중복의 진단값이며 후보 Recall과 함께 해석하고 단독으로 best K를 정하지 않는다.

```text
als_candidates.csv: user_id,item_id,rank,score
bpr_candidates.csv: user_id,item_id,rank,score
als_bpr_candidates_union.csv:
  user_id,item_id,in_als_topk,in_bpr_topk,als_rank,bpr_rank,als_score,bpr_score
candidate_jaccard_per_user.csv:
  user_id,k_als,k_bpr,intersection_count,union_count,jaccard
```

### 5.4 Cold-start 및 retrieval 평가

`cold_start_strategy`는 `none` 또는 `popularity`로 설정 가능하다. 주 CF 결과는 `none`; popularity는 별도 baseline 조건이다. ALS/BPR embedding이 없는 사용자의 CF candidate 수는 0이며, `retrieval_user_coverage.csv`에 해당 사용자를 포함해 기록한다.

| Scope | 평가 모집단 |
|---|---|
| `all_users` | test에서 positive(addtocart/transaction)가 하나 이상 있는 전체 사용자; 신규 user 포함 |
| `warm_users` | 위 모집단 중 train에 등장한 사용자 |

후보가 없는 사용자의 Recall은 0이다. Candidate Recall은 candidate set에 든 positive item 수 / 해당 평가 사용자의 positive item 수로 산출한다.

- ALS Candidate Recall@K와 BPR Candidate Recall@K를 별도 기록
- union Candidate Recall@실제 사용자별 `|union|` 기록
- all/warm scope별 평균 union 크기, 겹치는 후보 비율(`duplicate_rate`), ALS/BPR 단독 추가 정답 개수 기록
- K=500 union은 500~1000개일 수 있으므로 ALS@1000/BPR@1000을 크기 대조군으로 기록
- 사용자별/평균 union 크기, 중복률, ALS-BPR Jaccard, 각 모델의 단독 추가 정답 수 기록
- candidate K 선택은 validation candidate recall 및 다음 Rank validation NDCG를 고려한다. Test는 선택에 사용하지 않는다.

### 5.5 Retrieve 산출물

```text
retrieve/seed_42/
├── model_config.json
├── als_user_embeddings.csv
├── als_item_embeddings.csv
├── bpr_user_embeddings.csv
├── bpr_item_embeddings.csv
├── als_candidates.csv
├── bpr_candidates.csv
├── als_bpr_candidates_union.csv
├── candidate_jaccard_per_user.csv
├── retrieval_user_coverage.csv
├── retrieval_metrics.csv
├── als_training_history.csv
└── bpr_training_history.csv
```

`retrieval_metrics.csv`에는 K 조합별 user-wise mean/std Jaccard, pooled Jaccard, `empty_both_user_count`, union size, Candidate Recall을 저장한다. 임베딩은 entity 한 행의 wide CSV다. 사용자 파일은 `user_id,factor_000,...`, 아이템 파일은 `item_id,factor_000,...` 형식이다. config에는 전체 파라미터, dataset/split/seed, 데이터·코드 hash, 라이브러리 버전, 파일 hash를 기록한다.

`retrieval_metrics.csv`는 조건당 한 행인 tidy 형식이며 핵심 열은 `dataset,run_id,split_config,seed,metric_type,model,k_als,k_bpr,scope,candidate_recall,mean_candidate_count,std_candidate_count,mean_union_count,mean_intersection_count,duplicate_rate,als_only_relevant_item_count,bpr_only_relevant_item_count,mean_jaccard,std_jaccard,pooled_jaccard,empty_both_user_count`다. `duplicate_rate`는 `sum(|ALS ∩ BPR|) / sum(|ALS| + |BPR|)`로 정의한다.

현재 `retrieve` CLI는 validation 기준 source Top-1000, 기본 union Top-500 및 all/warm validation retrieval metric을 만든다. Test 데이터는 학습, checkpoint 선택, 후보 K 선택에 읽지 않는다. Test 후보 artifact와 final test 평가는 이후 단계에서 별도로 생성한다.

## 6. Rank — LightGCN

### 6.1 역할

LightGCN은 Retrieve union의 모든 후보를 점수화한다. 그래프/임베딩은 train 데이터만 사용해 만들며 validation은 checkpoint/fusion 선택에, test는 최종 성능 기록에만 쓴다. Inventory 정보는 그래프 feature가 아니라 별도 후처리 조건이다.

### 6.2 그래프와 노드

노드 유형은 `user`, `item`, `category`다. `category_tree` parent-child edge는 기본 그래프에서 제외한다.

| 관계 | 생성 |
|---|---|
| user-item | train의 고유 `(user_id,item_id)` pair당 edge 1개, 비가중 전파 |
| item-category | train item에 대해 해당 split train cutoff 이전 최신 categoryid 1개 연결 |

- event별 중복 edge는 만들지 않는다.
- view/addtocart/transaction 가중치 1/6/12는 loss에 반영하며 graph propagation은 비가중이다.
- item-category edge는 train에 등장한 item node에 한해서 생성한다.
- category가 없으면 item node는 유지하고 category edge를 생략한다.
- `category_link_coverage = category 연결된 train item 수 / 전체 train item 수` 및 node/edge 수를 기록한다.
- train에 없는 user/item의 GNN embedding lookup은 실패 처리 대신 해당 candidate의 `gnn_score=0`, `gnn_norm=0`으로 둔다.

### 6.3 Base 파라미터

현행 paper_v2 코드 기준이며, item-category edge 추가로 graph는 bipartite에서 이종 노드 구조로 확장된다.

| 파라미터 | Base |
|---|---:|
| embedding dimension | 64 |
| LightGCN layers | 3 |
| propagation | unweighted, normalized adjacency |
| edge dropout | 0.1, 학습 시에만 |
| optimizer / learning rate | Adam / 0.001 |
| batch size | 8,192 |
| max epochs | 200 |
| min epochs | 20 |
| patience | 30 |
| checkpoint metric | validation NDCG@50 |
| negative sampler | uniform, train에서 관측한 item 제외 |
| 행동 가중치 | view/addtocart/transaction = 1/6/12 |

Edge dropout은 validation/test에서 0이다. 학습 시 user-item edge에만 적용하고 item-category edge는 유지한다. 무방향 user-item edge를 dropout할 때 양 방향 adjacency entry를 함께 제거해 비대칭 graph를 만들지 않는다.

### 6.4 Loss 조건

동일한 graph, train/validation/test, seed, optimizer 및 나머지 파라미터에서 loss만 바꾼다.

| 실험 ID | Loss | Negative 수 | 추가 설정 |
|---|---|---:|---|
| `loss_infonce` | weighted InfoNCE | 32 | temperature 0.2 |
| `loss_bpr` | weighted pairwise BPR | 1 | pairwise loss |

두 loss 모두 validation NDCG@50을 기준으로 checkpoint를 선택한다. max 200 epochs, min 20 epochs, patience 30이다. 두 loss의 단독 성능은 먼저 비교하고 이후 동일한 Retrieve union을 이용해 결합 효과를 비교한다. Test 점수로 loss나 checkpoint를 고르지 않는다.

### 6.5 Score 정규화와 결합

ALS, BPR, LightGCN raw score를 각 사용자 union 후보 내부에서 min-max 정규화한다.

```text
norm(s) = (s - min(s)) / (max(s) - min(s))
max(s) == min(s)이면 norm(s)=0
final_score = w_als * als_norm + w_bpr * bpr_norm + w_gnn * gnn_norm
w_als + w_bpr + w_gnn = 1
```

각 user/item의 필요한 GNN embedding이 없으면 해당 GNN score와 normalized score를 모두 0으로 둔다.

비교 순서:

1. LightGCN 단독: `(w_als,w_bpr,w_gnn)=(0,0,1)`
2. ALS+BPR: `w_gnn=0`, `w_als+w_bpr=1`인 validation 최적 조합
3. ALS+BPR+LightGCN: 세 weight 합이 1인 조합을 0.1 간격으로 탐색

Base 비교는 equal-weight `(1/3,1/3,1/3)`이다. Weight 선택은 validation NDCG@50 최대화로 하고 동률이면 LightGCN 비중이 높은 조합을 택한다. 최종 순위는 `final_score` 내림차순, 동점이면 `item_id` 오름차순이다.

### 6.6 Rank 산출물

```text
rank/
├── loss_infonce/
│   ├── graph_ui_only/seed_42/
│   └── graph_ui_item_category/seed_42/
└── loss_bpr/
    ├── graph_ui_only/seed_42/
    └── graph_ui_item_category/seed_42/
```

각 loss와 graph variant 실행 폴더에 아래 CSV/설정 파일을 저장한다. `model_config.json`에는 `graph_variant`를 기록한다.

| 파일 | 열 예시 |
|---|---|
| `model_config.json` | loss, 하이퍼파라미터, seed, cutoff, hashes, versions |
| `nodes.csv` | `node_id,node_type,entity_id` |
| `edges.csv` | `source_node_id,target_node_id,edge_type` |
| `node_counts.csv` | `node_type,node_count,edge_type,edge_count,category_link_coverage` |
| `user_embeddings.csv` | `user_id,embedding_000,...` |
| `item_embeddings.csv` | `item_id,embedding_000,...` |
| `category_embeddings.csv` | `category_id,embedding_000,...` |
| `training_history.csv` | `epoch,train_loss,validation_ndcg_at_50,checkpoint_selected` |
| `candidate_scores.csv` | `user_id,item_id,als_score,bpr_score,gnn_score,als_norm,bpr_norm,gnn_norm` |
| `ranked_candidates.csv` | 위 점수 + `final_score,rank` |

노드/edge 수, category 연결률, 선택 epoch, 학습 시간, seed, 데이터·코드 hash, 환경 버전과 파일 hash를 보존한다. CSV는 dataset/run/split/loss/seed별로 분리한다.

## 7. Inventory — test 시점 재고

### 7.1 재고 이력과 query

재고 원본은 `item_properties_part1/2.csv` 중 `property=available`인 행이다. 원본은 raw에 유지하고 processed에 `inventory_history.csv`로 정규화한다.

Inventory-aware 평가 단위는 이벤트 시점 query다.

- query는 `(user_id,test_timestamp)` 단위다.
- 동일 user/timestamp의 positive `addtocart`/`transaction` item은 하나의 truth set으로 묶는다.
- `query_id`는 user ID와 test timestamp로부터 결정론적으로 생성한다.
- query 시점의 재고는 `property_timestamp <= test_timestamp` 중 가장 최신 값을 as-of join한다.
- 미래 property 상태는 query의 재고 상태에 사용하지 않는다.
- 같은 item/property timestamp가 중복이면 원본 파일 순서와 row index를 포함한 안정 정렬 후 마지막 행을 선택한다.
- train으로 학습한 사용자/item embedding과 Retrieve 후보는 고정하고, query마다 당시 재고 상태만 달리 적용한다.

### 7.2 On/off 및 gamma

현재 score 조정 구현은 available item의 score에 gamma를 곱하고 unavailable item은 유지한다. 이를 toggle 가능하게 만든다.

| 조건 | 처리 |
|---|---|
| `inventory_enabled=false` | score 변경 없음 |
| `inventory_enabled=true`, available | `inventory_score = final_score × gamma` |
| unavailable | score 유지 |
| unknown/missing/unparseable | unknown으로 보존, score 조정 없음 |

- 주 test 비교: inventory off와 on (`gamma=1.5`)
- gamma sensitivity: validation에서 `[0.5,1.0,1.5,2.0]` 결과를 모두 기록
- test gamma는 주 설정 1.5로 고정하며 test 성능을 보고 고르지 않는다.
- gamma=1은 multiplier상 neutral이며 명시적 off 실행과 별도 기록한다.
- 재고 조정 후 Top-K를 만든다.

### 7.3 공정한 평가

Inventory on/off는 같은 event-time query, truth set, candidate union, base model score 및 seed로 비교한다. Inventory 실험은 기존 user-level 전체 test 정답 집합과 별도의 query-level 프로토콜이다. 서로 다른 단위의 수치를 같은 비교 열에 섞지 않는다.

| Scope | 모집단 |
|---|---|
| `all_users` | positive test query가 있는 모든 사용자; cold-start 포함, 후보가 없으면 0점 |
| `warm_users` | 그중 train에 등장한 사용자 |

Query-level NDCG, Recall, Precision, Hit Ratio를 기록한다. K는 `[5,10,20,30,...,200]`이며 on/off의 query-level 결과는 paired 비교가 가능하도록 query별 점수도 저장한다. Retrieval의 user-level all/warm 지표는 별도 프로토콜로 계속 보존한다.

### 7.4 재고 CSV

공통 재고 이력은 run root에 한 번 저장하고, query별 산출물은 각 split에 저장한다.

```text
<run_id>/
├── inventory_history.csv
├── split_80-10-10/
│   ├── inventory_test_snapshot.csv
│   ├── inventory_query_metrics.csv
│   └── inventory_query_recommendations.csv
└── split_70-10-20/
    ├── inventory_test_snapshot.csv
    ├── inventory_query_metrics.csv
    └── inventory_query_recommendations.csv
```

`inventory_test_snapshot.csv`는 query-candidate item당 한 행이다.

```text
query_id,user_id,test_timestamp,item_id,available,availability_status,property_timestamp
```

- `available`: 1, 0, 또는 null
- `availability_status`: `available`, `unavailable`, `unknown`
- `property_timestamp`: 매칭된 원본 속성 시각; unknown이면 null

`inventory_query_metrics.csv`는 다음과 같이 조건당 한 행인 tidy 테이블로 저장한다.

```text
dataset,run_id,split_config,seed,loss,scope,inventory_enabled,gamma,k,query_count,user_count,ndcg,recall,precision,hit_ratio
```

Query별 재고 조정 score와 최종 순위는 `inventory_query_recommendations.csv`에 저장한다. 동점은 score 내림차순, item_id 오름차순으로 정렬한다.

## 8. 실험 및 평가

### 8.1 실험 순서

실험은 `base`와 `tuned` 두 phase로 진행한다.

1. `base` phase: 현재 base 파라미터로 두 split 설정(80:10:10, 70:10:20)과 seed 42/43/44를 포함해 전처리부터 최종 결과/검증까지 전체 pipeline을 한 번 orchestration한다.
2. Base phase의 결과, 설정, 입력 및 산출물 hash를 불변 기준선으로 보존한다. Base test 결과는 pipeline 완주 및 baseline 보고에만 쓰고 튜닝 설정 선택에는 사용하지 않는다.
3. Base 전체 실행이 완료된 후 별도 `tuned` run에서 아래의 제한된 one-factor-at-a-time(OFAT) 탐색을 수행한다.
4. 각 split 설정에서 `all_users` validation NDCG@50을 seed별로 계산하고, 42/43/44 평균이 높은 파라미터 설정을 선택한다. `warm_users` 결과는 함께 기록하는 보조 지표다.
5. ALS/BPR candidate K, union, LightGCN loss/category, 다섯 모델 비교 및 inventory 조건도 validation에서 고정한다.
6. 선택된 tuned 설정을 고정한 다음 각 split과 seed에서 최종 test 평가를 실행한다.

Base와 tuned는 `experiment_phase=base|tuned`로 구분한다. Test는 두 phase의 사전 정의된 결과를 보고하는 데만 사용하고, tuned 설정·K·loss·fusion·gamma 선택에 관여하지 않는다. 각 phase는 validation과 test artifact hash를 분리 보존한다.

### 8.2 실험 축

| 실험 계열 | 변경 축 | 고정 축 |
|---|---|---|
| Retrieve candidate | ALS@K, BPR@K, ALS∪BPR union | 학습 seed, split, candidate item catalog |
| Candidate ablation | K={100,250,500,1000}, source={ALS/BPR/union} | 모든 모델 base factor와 Rank 입력 |
| Candidate similarity | 매칭 K별 user-wise 및 pooled ALS/BPR Jaccard | split, seed, warm-user population |
| Cold-start ablation | `none`, `popularity` fallback | 동일 candidate catalog와 평가 query |
| Rank loss | InfoNCE, pairwise BPR | graph, seed, dim, layers, batch, optimizer |
| Graph ablation | user-item-only edge, item-category edge 추가 | user-item edge와 Rank loss |
| Model comparison | ALS, BPR, LightGCN, ALS+BPR, Hybrid | 동일 split, seed, truth 및 scope |
| Fusion ablation | LightGCN-only, ALS+BPR-only, three-model weight grid | 후보 union과 normalized model score |
| Inventory ablation | off, on gamma=1.5 | candidate union, final base score, query truth |

### 8.3 다섯 모델과 두 비교 protocol

모든 결과에서 아래 다섯 모델을 비교한다.

| Model | 정의 |
|---|---|
| `ALS` | ALS 점수로 item catalog를 정렬 |
| `BPR` | BPR 점수로 item catalog를 정렬 |
| `LightGCN` | LightGCN 점수로 item catalog를 정렬 |
| `ALS+BPR` | 사용자별 min-max normalized ALS/BPR score를 결합한 순위 |
| `Hybrid` | ALS/BPR 각 Top-K의 합집합을 retrieve하고, union 내 ALS/BPR/LightGCN normalized score를 결합하는 제안 모델 |

Candidate pool 차이가 성능에 미치는 효과와 Rank score 결합 효과를 구분하기 위해 두 결과를 별도 생성한다.

#### Protocol A — all-catalog end-to-end 비교

- ALS, BPR, LightGCN은 전체 train item catalog를 점수화하고 Top-K를 생성한다.
- ALS+BPR은 전체 catalog에서 두 모델 score를 사용자별 min-max 정규화한 뒤 validation 선택 weight로 결합한다.
- Hybrid는 ALS Top-K와 BPR Top-K의 union을 후보로 만들고, union에서 세 모델 score를 정규화·결합한다.
- 이 protocol은 candidate retrieval을 포함한 전체 시스템 결과다. Candidate Recall/coverage, union 크기, latency를 함께 보고한다.

#### Protocol B — shared-candidate 비교

- 다섯 모델 모두 동일한 사용자별 ALS∪BPR union을 입력으로 사용한다.
- ALS, BPR, LightGCN은 동일 union 안에서 각각 자기 score로 정렬한다.
- ALS+BPR은 동일 union 내에서 normalized ALS/BPR score를 결합한다.
- Hybrid는 동일 union 내에서 normalized ALS/BPR/LightGCN score를 결합한다.
- 이 protocol은 후보 집합을 고정해 ranker와 score fusion의 기여를 분리한다.

두 protocol은 `comparison_protocol` 값 `all_catalog`과 `shared_candidate`로 구분하며 성능 행을 합쳐 평균하거나 같은 조건으로 취급하지 않는다. 모든 비교에서 split, seed, truth, scope, K, inventory 조건을 맞춘다.

### 8.4 Ablation과 선택 규칙

- Retrieve 후보의 개별 독립 축은 ALS K와 BPR K를 독립적으로 바꾸고 union 크기 변화를 함께 기록한다.
- Candidate source는 ALS-only, BPR-only, union을 비교하되 Rank 단계의 후보 크기 차이를 함께 기록한다.
- LightGCN loss는 단독 validation NDCG@50으로 먼저 선택한다.
- LightGCN의 category 유무는 아래 controlled ablation으로 비교한다.
- Fusion은 validation NDCG@50을 최대화한다. 세 weight가 0.1 간격일 때 tie는 LightGCN 비중이 큰 조합을 고른다.
- Inventory는 off와 gamma=1.5를 주 실험으로 고정하고, `[0.5,1.0,1.5,2.0]`의 validation sensitivity를 별도 기록한다.
- gamma와 ablation 선택에는 test 점수를 사용하지 않는다.

#### LightGCN category ablation

| `graph_variant` | Graph |
|---|---|
| `ui_only` | user-item edges only; category node/edge 없음 |
| `ui_item_category` | 동일한 user-item edges + train item별 최신 item-category edge 1개 |

- 두 variant는 train/validation/test, user/item catalog, seed, candidate union, loss, sampler, optimizer, embedding dimension, layer 수를 동일하게 유지한다.
- InfoNCE와 BPR loss 각각에 두 graph variant를 모두 실행한다.
- 각 variant는 validation NDCG@50으로 checkpoint를 독립 선택한다. Test에서는 variant를 선택하지 않고 두 결과를 모두 보고한다.
- Category는 split별 train cutoff 이전 최신 값을 쓴다. Category가 없는 item node는 유지하고 edge만 생략한다.
- Graph 비교가 category edge 유무만 다르게 되었는지 user-item edge set과 candidate set의 hash를 검증한다.
- 주 평가는 shared-candidate, 보조 평가는 all-catalog protocol이다.
- `NDCG@50`, `Recall@50` 및 전체 K 결과를 보고한다. Seed/user별 `category_on - category_off` paired delta와 평균/표본 표준편차를 저장한다.
- Category edge coverage와 graph node/edge 수를 성능과 함께 제시한다.

### 8.5 평가 지표

필수 지표는 다음과 같다.

| 지표 | 의미 |
|---|---|
| NDCG@K | 관련 상품의 순위 품질 |
| Recall@K | 전체 relevant item 중 추천이 포함된 비율 |
| Precision@K | 추천 상위 K개 중 relevant item 비율 |
| HitRatio@K | 최소 하나의 relevant item을 맞힌 사용자/query 비율 |
| CandidateRecall@K | candidate union이 relevant item을 얼마나 회수했는지 |
| MRR@K | 가장 이른 정답의 역순위 평균 |
| MAP@K | 사용자/query별 AP의 평균 |
| Coverage@K | 추천 목록이 포괄한 고유 item 비율 |

Final ranking의 대표 지표는 NDCG@50과 Recall@50이며, 세부 표는 아래 전체 K로 산출한다.

```text
K = 5, 10, 20, 30, 40, 50, 60, 70, 80, 90,
    100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200
```

Candidate Recall의 분모는 사용자의 relevant item 수이고, user-level 및 event-time query-level 평가를 혼용하지 않는다.

- `all_users`: positive test가 있는 전체 사용자/query, cold-start 포함
- `warm_users`: train에 등장한 사용자/query만
- Cold-start 후보가 없으면 해당 사용자/query의 ranking 지표는 0점으로 계산
- Inventory는 event-time query 단위의 별도 프로토콜로만 비교

### 8.6 Hyperparameter 실험

Base pipeline 완주 전에는 hyperparameter 탐색을 시작하지 않는다. 탐색은 아래 후보 중 **한 파라미터만 한 번에 변경**하고 full Cartesian product는 실행하지 않는다. 각 split에서 seed별 `all_users` validation NDCG@50을 측정하고 3개 seed 평균으로 선택한다. `warm_users` validation metric은 보조 결과로 보존한다. Base 설정은 각 모델에 포함하며 base phase에서 이미 실행된 설정을 재사용하고 중복 학습하지 않는다.

#### ALS OFAT grid

| 파라미터 | 값 | Base |
|---|---|---:|
| factors | `{64,128,256}` | 128 |
| regularization | `{0.01,0.02,0.05}` | 0.02 |
| alpha | `{1,2,4}` | 2 |
| iteration checkpoints | `{32,64,128,256}` | 고정 |

총 7개 unique 파라미터 조합(기준 1개 + 세 축의 비기준 값 6개)이다. 한 학습 trajectory에서 checkpoint를 저장하며, 내부 checkpoint 선택은 기존 기준인 validation Candidate Recall@500 최대, 동률이면 더 이른 iteration으로 유지한다. 각 파라미터 조합을 비교할 때는 선택된 checkpoint의 validation NDCG@50을 사용한다.

#### BPR OFAT grid

| 파라미터 | 값 | Base |
|---|---|---:|
| factors | `{64,128,256}` | 128 |
| regularization | `{0.01,0.03,0.1}` | 0.03 |
| learning rate | `{0.0003,0.001,0.003}` | 0.001 |
| negative sampler | `{uniform,popularity}` | popularity |
| epoch/early stop | max 128, min 20, patience 10 | 고정 |

총 8개 unique 설정(기준 1개 + 변경 후보 7개)이다. 내부 epoch 선택/early stopping은 validation Candidate Recall@50 우선, 동률이면 낮은 validation loss로 유지한다. 하이퍼파라미터 조합 간 최종 비교는 validation NDCG@50으로 한다.

#### LightGCN OFAT grid

| 파라미터 | 값 | Base |
|---|---|---:|
| embedding dimension | `{32,64,128}` | 64 |
| layers | `{2,3,4}` | 3 |
| edge dropout | `{0,0.1,0.2}` | 0.1 |
| learning rate | `{0.0003,0.001}` | 0.001 |
| InfoNCE negatives / temperature | 32 / 0.2 | 고정 |
| BPR negative 수 | 1 | 고정 |
| epoch/early stop | max 200, min 20, patience 30 | 고정 |

총 8개 unique 설정을 **각 loss별**로 평가한다(기준 1개 + OFAT 변경 후보 7개). Checkpoint는 기존대로 validation NDCG@50으로 선택한다. Loss-specific negative 수와 temperature는 이 튜닝 phase에서는 고정한다.

#### 선택·category ablation 규칙

- Hyperparameter 설정 선택 metric은 각 split의 validation NDCG@50 seed 평균이다.
- 동률이면 base 설정과의 차이가 가장 작은 설정을 선택한다. 그래도 동률이면 더 작은 모델(낮은 factors/dimension/layers)과 더 강한 regularization을 우선한다.
- ALS iteration checkpoint는 validation Candidate Recall@500, BPR epoch checkpoint는 validation Candidate Recall@50을 사용한다. 이 checkpoint 선택은 hyperparameter 후보 사이 선택 metric을 대체하지 않는다.
- LightGCN 튜닝은 `ui_only`에서 loss별로 먼저 진행한다. 선택한 파라미터를 고정해 `ui_only`와 `ui_item_category`를 비교하고, 각 graph variant의 checkpoint만 validation NDCG@50으로 독립 선택한다.
- Candidate Recall@500, Jaccard, union 크기는 후보 생성 진단값으로 저장한다. Retrieve K와 최종 fusion/Hybrid 설정은 별도 validation sweep 및 NDCG@50 기준으로 선택한다.
- Test 결과로 설정을 선택한 경우 leakage로 표시하고 최종 실험에서 제외한다.

#### Tuning artifact

`hyperparameter_trials.csv`에 후보 설정마다 아래 필드를 저장한다.

```text
dataset,run_id,experiment_phase,split_config,seed,model,loss,graph_variant,
parameter_name,parameter_value,full_config_hash,selected_checkpoint,
validation_ndcg_at_50,candidate_recall_at_500,training_seconds,selected
```

`experiment_metrics.csv`와 `seed_summary.csv`에도 `experiment_phase`와 실제 설정 hash를 포함해 base 및 tuned 결과를 구분한다.

### 8.7 결과 CSV 계약

모델별 wide CSV와 공통 tidy CSV를 병행한다.

| 파일 | 형식 |
|---|---|
| `seed_metrics_wide.csv` | seed별/모델별 metric과 K를 넓은 열로 저장 |
| `experiment_metrics.csv` | run 전체의 tidy seed별 결과 |
| `seed_summary.csv` | 각 조건의 seed 평균, 표본 표준편차 및 seed별 원점수 |
| `hyperparameter_trials.csv` | OFAT 후보 설정과 validation 선택 결과 |
| `candidate_comparison.csv` | candidate K/source/union 크기/중복률/Jaccard 비교 |
| `candidate_jaccard_per_user.csv` | user-wise Jaccard와 candidate intersection/union count |
| `ablation_metrics.csv` | ablation 조건별 tidy 결과 |
| `timing_metrics.csv` | 단계별 소요시간 |
| `inventory_query_metrics.csv` | inventory query-level tidy 결과 |
| `per_user_metrics.csv` | 사용자/query별 지표 |
| `model_comparison.csv` | 다섯 모델의 all-catalog/shared-candidate 비교 결과 |
| `category_ablation_metrics.csv` | graph variant/loss/protocol별 aggregate 결과 |
| `category_ablation_per_user.csv` | category on/off별 user metric 및 paired delta |
| `category_ablation_summary.csv` | seed별 원점수와 category_on - category_off 요약 |

Tidy 공통 스키마:

```text
dataset,run_id,experiment_phase,split_config,seed,comparison_protocol,model,loss,graph_variant,ablation,scope,inventory_enabled,gamma,k,
ndcg,recall,precision,hit_ratio,mrr,map,coverage,candidate_recall
```

모든 모델별 wide 결과는 위 공통 열을 복제 가능한 형태로 변환할 수 있어야 한다.

### 8.8 시간 측정

각 run에 stage별 wall-clock 시간을 CSV로 남긴다.

```text
stage,started_at_utc,finished_at_utc,elapsed_seconds,device,seed,split_config,model,loss,ablation
```

필수 stage:

- `prepare`
- `train_als`
- `train_bpr`
- `retrieve`
- `train_gnn`
- `rank`
- `inventory`
- `evaluate`

ALS/BPR/LightGCN 학습 시간과 candidate retrieval/re-ranking/evaluation 시간을 분리한다. GPU 장치명과 사용 가능한 경우 peak memory도 `timing_metrics.csv` 또는 별도 environment 파일에 보존한다.

### 8.9 Seed 요약

주결과는 seed별 원점수를 `experiment_metrics.csv`에 보존한다. `seed_summary.csv`에는 각 dataset/split/model/loss/ablation/K/metric 조건의 평균과 표본 표준편차를 기록한다.

표본 표준편차는 다음 식을 사용한다.

```text
std = sqrt(sum((x_i - mean)^2) / (n - 1))
```

Seed가 한 개면 표준편차는 null 또는 `0.0`이 아니라 기록 불가로 표시한다. 최종 논문 표는 42/43/44의 seed 원점수 평균과 표본 표준편차를 사용한다.

## 9. 재현성, 실행 및 검증

### 9.1 환경 고정

실행에는 Python 버전을 고정하고 `requirements.lock.txt`에 핵심 패키지의 정확한 버전을 기록한다. 최소 실행 환경 정보는 다음이다.

| 항목 | 기록 위치 |
|---|---|
| Python 버전 | `environment.json` |
| OS/architecture | `environment.json` |
| lock dependency 목록 | `requirements.lock.txt` |
| NumPy/Pandas/SciPy/scikit-learn/PyTorch/CUDA | `environment.json` |
| CPU/GPU 명과 thread 설정 | `environment.json`, `timing_metrics.csv` |
| 실행 명령과 CLI 인자 | `run_config.json`, `commands.jsonl` |

실행 전 Python 버전과 lock 목록의 fingerprint가 manifest와 일치하는지 검증한다. Lock이 다르면 현재 run을 재개하지 않고 새 run ID를 만든다.

### 9.2 콘솔 진행 상황 표시

모든 장시간 실행 단계는 공통 `revision_pipeline/progress.py`의 `ProgressReporter`를 사용해 콘솔에 전체 진행률을 표시한다. 진행 출력은 자동화 환경에서도 보이도록 한 줄씩 출력하며, `RUNNING`, `DONE`, `FAILED` 상태와 경과 시간을 포함한다.

```text
  0% [....................] RUNNING step 1/11: Load interaction events
  9% [#...................] DONE step 1/11: Load interaction events (2.1s)
 18% [###.................] RUNNING step 2/11: Load item property history
 22% [####................] RUNNING step 2/11: Loaded item_properties_part1.csv (rows=...)
```

- 전체 퍼센트는 완료된 단계와 현재 단계의 명시적 하위 진행값으로 계산한다. 하위 진행값을 모르는 작업은 시작/완료 상태와 elapsed time을 표시하며 임의의 퍼센트를 추정하지 않는다.
- 파일 읽기/쓰기, 각 split, hash, 모델별 학습과 평가 등 경계가 분명한 작업은 개별 task로 감싼다.
- epoch/batch/chunk처럼 반복 횟수를 아는 내부 루프는 적절한 주기로 `progress.update(current, total, label)`을 호출한다. 반복 수를 모르는 K-core는 round별 처리 행 수와 수렴 여부를 표시한다.
- 예외는 감추지 않는다. 현재 task를 `FAILED`로 출력하고 원래 예외를 다시 발생시킨다.
- 새 stage는 `ProgressReporter(total_steps=...)`로 단계 수를 선언하고, 각 작업을 `with progress.task("..."):`로 실행한다. 중첩 task는 허용하지 않으며, 반복 진행은 현재 task 안에서 `progress.update(...)`를 사용한다.

현재 `preprocess`는 11개, `retrieve`는 7개 상위 단계를 표시한다. Retrieve는 ALS iteration, BPR epoch, validation 후보 scoring batch 및 artifact hash 진행도 표시한다. pandas 단일 `read_csv`나 대형 CSV 저장처럼 내부 callback이 없는 호출 중에는 해당 task가 `RUNNING`으로 표시되고, 완료되면 처리량과 소요 시간을 출력한다. 따라서 상위 task 진행률은 단계 기반이며 각 행의 남은 시간을 예측하지 않는다.

### 9.3 run 폴더 불변 규칙

- 완성된 stage 결과는 불변이며 덮어쓰지 않는다. 같은 명령을 다시 실행하면 stage version, run/split/seed, 설정, 입력 hash 및 산출물 목록/hash가 모두 맞는 완성 결과만 검증 후 재사용한다. 재사용 시 콘솔에 `Reusing verified ... artifacts`를 표시하고 해당 학습/계산을 건너뛴다.
- 설정·입력·환경이 다르거나 산출물이 누락/변조된 경우에는 명시적으로 중단하고 기존 결과를 보존한다. 다른 설정이나 device/environment로 실행하려면 새 run ID 또는 seed를 사용한다. Rank는 네 loss/graph 산출물이 모두 존재할 때만 전체를 재사용하며, 일부만 있으면 새 결과와 섞지 않는다.
- Preprocess는 manifest에 기록된 전처리 파일을 모두 검증하고, 그 아래에 있는 알려진 downstream stage 폴더는 허용한다. Downstream 산출물은 preprocess의 hash 대상에 포함되지 않는다.
- `code_sha256`은 provenance로 보존한다. 학습/전처리 알고리즘이나 artifact 계약이 바뀌면 해당 stage의 `stage_version`을 올려 이전 산출물이 새 결과로 오인되어 재사용되지 않게 한다.
- Publish 직전에도 목적지 run 디렉터리 존재를 확인해 동시 실행으로 기존 결과를 교체하지 않도록 한다.
- 부분 실행에서는 검증을 통과한 완료 stage만 skip한다.
- 같은 stage 경로에 부분 파일, 잘못된 manifest/config, artifact hash 불일치가 있으면 자동 재실행/덮어쓰기를 하지 않고 오류로 알린다. 원인을 확인한 뒤 새 run ID/seed로 실행한다.
- Windows `PermissionError`로 최종 디렉터리를 publish하지 못하면 최대 15초 동안 0.5초 간격으로 재시도한 뒤 `shutil.copytree`로 fallback한다. 복사 중에는 파일별 진행 상황을 표시한다. fallback이 실패하면 이번 시도에서 만든 부분 최종 폴더를 정리하고 원래 오류를 다시 발생시킨다. 임시 디렉터리 정리 실패도 기존 오류를 가리지 않도록 무시한다.
- Copy fallback은 디렉터리 이름 변경과 달리 원자적이지 않으므로, 결과를 소비하는 코드는 `manifest.json`의 artifact hash 검증을 통과한 뒤 사용해야 한다.

```text
stage_status.csv
stage,code_hash,input_hash,config_hash,status,completed_at_utc,artifact_hashes
prepare,...,done
train_als,...,done
train_bpr,...,done
candidate_build,...,done
train_gnn,...,done
category_ablation,...,pending
model_compare,...,pending
fusion_select,...,pending
inventory_eval,...,pending
final_test,...,pending
verify,...,pending
```

완료하지 않은 run은 `complete.json`을 생성하지 않는다. 모든 필수 stage와 artifact가 통과한 경우에만 `complete.json`을 기록한다.

### 9.4 Hash 계약

다음 항목의 SHA-256 hash를 manifest에 저장한다.

| 대상 | 예시 |
|---|---|
| 원본 데이터 | 각 `raw/*.csv` |
| canonicalized 데이터 | 각 split의 `train/validation/test.csv` |
| preprocessing 코드 | 데이터 loader/K-core/split 구현 |
| 모델 코드 | ALS/BPR/LightGCN/ranking/recommendation 구현 |
| 실행 설정 | run config/hyperparameter grid |
| intermediate artifact | embeddings/candidate/union/node/edge CSV |
| 최종 result | metric/ranking/timing CSV |

초기 데이터 파일 순서가 hash 대상이다. 입력 파일명을 바꾸지 않고도 동일 데이터인지 검증할 수 있어야 한다.

### 9.5 실행 명령

전처리, Retrieve, Rank train, validation shared-candidate Category ablation, Model comparison, Inventory 평가, Final test 평가, 통합 리포팅(`report`), 완료 게이트(`verify`) 및 Python `run-all --phase base`는 현재 실행할 수 있다. `fusion-select`(별도 CLI; 현재 `model-compare`에서 수행)와 `run-all --phase tuned` (OFAT 하이퍼파라미터 튜닝)는 base 실행 완료 후 구현 대상이다.

```powershell
cd Model/revision_pipeline

python main.py preprocess --run-id <run_id>
python main.py retrieve --run-id <run_id> --split-config 80-10-10 --seed 42 --device auto
python main.py retrieve --run-id <run_id> --split-config 70-10-20 --seed 42 --device auto
python main.py rank-train --run-id <run_id> --split-config 80-10-10 --seed 42 --device auto
python main.py rank-train --run-id <run_id> --split-config 80-10-10 --seed 42 `
  --embedding-dim 4 --layers 1 --max-epochs 1 --min-epochs 1 --patience 1 --device cpu
python main.py retrieve --run-id <run_id> --split-config 80-10-10 --seed 43 --device auto --bpr-negative-sampler uniform
python main.py category-ablation --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py model-compare --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py fusion-select --run-id <run_id> --seed 42
python main.py inventory-eval --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py final-test --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py report --run-id <run_id>
python main.py run-all --phase base --run-id <base_run_id> --seeds 42 43 44
python main.py run-all --phase tuned --run-id <tuned_run_id> `
  --baseline-run-id <base_run_id> --seeds 42 43 44
python main.py verify --run-id <run_id>

python -m pytest test_revision_v2.py test_retrieve.py test_rank.py test_model_comparison.py test_inventory.py test_evaluation.py test_artifacts_plotting.py test_run_all.py -q
```

`run-all`은 아래 순서를 실행하며, 각 stage 명령은 독립 디버깅과 부분 실행에 사용한다.

```powershell
01 preprocess
02 retrieve (ALS/BPR train + validation candidate build/Jaccard)
04 rank-train
05 category-ablation (both losses, both graph variants)
06 model-compare (all_catalog + shared_candidate)
07 fusion-select
08 inventory-eval
09 final-test
10 verify
```

완료된 stage는 stage version/config/input hash와 선언된 artifact 전체 hash가 일치할 때만 재사용한다. Retrieve/Rank는 실행 환경도 비교한다. 변경된 upstream artifact가 있으면 이후 stage를 재실행하며, 경로가 이미 사용됐다면 새 run ID/seed를 사용한다. 실행 기록은 `commands.jsonl`에 append-only로 남긴다.

### 9.6 필수 검증 테스트

다음 항목을 합성 데이터와 최소 Retailrocket 데이터로 검증한다.

| 테스트 영역 | 필수 assertion |
|---|---|
| Schema | canonical 열과 타입이 일치하고 필수 열이 비어 있지 않음 |
| Missing/duplicate | 결측 제거와 첫 행 유지 중복 제거가 정확히 적용됨 |
| K-core | 수렴 후 모든 user/item의 interaction 수가 3 이상 |
| Split | train < validation < test 시간 순서와 실제 비율이 명세와 일치 |
| Timestamp tie | 같은 timestamp가 기준에 따라 정렬되고 partition이 비어 있지 않음 |
| Candidate union | `(user_id,item_id)` 중복 없음; source rank/score/split union 규칙 일치 |
| Candidate Jaccard | 같은 K의 per-user/pooled Jaccard 산출 및 empty-set 정책 확인 |
| Model comparison | 다섯 모델 모두 두 protocol에서 생성되고 candidate universe가 의도와 일치 |
| Hyperparameter selection | tuner 입력에 validation만 전달되고 test는 선택에 사용되지 않음; base artifact 불변 |
| ALS checkpoint | checkpoint가 연속 trajectory에서 생성되고 selected checkpoint가 검증 지표와 일치 |
| BPR early stop | min epoch/patience와 validation 기준을 준수 |
| Rank graph | user-item/ item-category edge가 train만 사용하고 category 없는 item을 누락하지 않음 |
| Category ablation | `ui_only`와 `ui_item_category`의 user-item edge 및 candidate hash가 같고 category edge만 다름 |
| Rank tie | final score 내림차순 후 item_id 오름차순 |
| Inventory | 미래 property 미사용, unknown 미조정, on/off가 같은 query와 seed 사용 |
| Metric | 각 scope와 K의 분모/평균 계산이 올바름 |
| Seed | 같은 seed와 설정은 factor/model/result CSV를 재현 |
| Hash | 설정 변경 시 새 run ID 또는 재실행 근거가 명확함 |
| IF absent | 현행 실행 코드와 artifact에 IF 설정/산출물이 없음 |

기존 `test_revision.py`는 이 통합 프로토콜의 seed와 합성 fixture를 가질 수 있다. Test 성능 수치는 가이드의 정확성을 검증하는 성공 기준이 아니며, 합성 데이터에서만 논리·누수·schema를 검증한다.

### 9.7 완료 게이트

`complete.json` 생성 조건은 다음과 같다.

- 모든 필수 stage가 `done`
- validation에 기반한 선택 설정이 manifest에 고정됨
- test가 최종 고정 설정으로 한 번만 실행됨
- 모든 필수 CSV와 파일 hash가 manifest와 일치
- IF 관련 설정/파일이 출력에 없음
- 모든 seed별 원점수와 `seed_summary.csv`가 존재
- Inventory on/off가 같은 user/query/candidate 집합으로 실행됨

## 10. 신규 데이터셋 확장 규약

### 10.1 Adapter 책임

신규 데이터셋은 공통 추천 코드를 복제하지 않고 dataset adapter를 구현한다. Adapter는 아래 다섯 단계를 제공한다.

```text
load
→ canonicalize
→ validate
→ inventory_extract
→ category_extract
```

| 단계 | 책임 |
|---|---|
| `load` | 원본 파일 경로와 형식을 읽고 데이터셋별 schema를 원본 그대로 보존 |
| `canonicalize` | canonical interaction 열을 생성 |
| `validate` | 필수 열, 타입, 허용 이벤트, ID, timestamp와 원본 무결성 검증 |
| `inventory_extract` | 시점별 재고 속성 추출 또는 지원 불가를 명시 |
| `category_extract` | 시점별 category mapping 추출 또는 category-less 구현 선택 |

Adapter는 raw 데이터를 수정하지 않는다.

### 10.2 Canonical 계약

모든 Adapter는 아래 canonical interaction table을 반환한다.

```text
event_id,timestamp,user_id,item_id,event_type
```

이후 전처리와 모델은 canonical table만 읽는다. 원본 열명과 원본 파일 형식은 Adapter 내부에 격리한다.

| 규칙 | 필수 |
|---|---|
| timestamp | 정수 UTC milliseconds 또는 epoch 변환 규칙을 manifest에 기록 |
| user/item ID | 정수 또는 안정적 string-to-integer mapping |
| event type | 허용 enum으로 매핑하거나 unknown row로 분리 |
| event_id | 실행과 무관하게 재현 가능한 입력 행 순서 기반 ID |
| inventory | 지원 시 `(timestamp,item_id,available)` 이력 반환 |
| category | 지원 시 `(timestamp,item_id,category_id)` 이력 또는 none 반환 |

Adapter는 데이터셋별 ID 중복과 null을 자동으로 고치기보다, canonicalize 전에 validate에서 명확한 오류 또는 invalid artifact를 생성한다.

### 10.3 공통 실험 계약

전처리는 동일하게 아래 조건을 강제한다.

- 결측/중복 처리
- 전체 interaction에 K-core 적용
- Retailrocket 기본값 포함 데이터셋별 명시된 k
- 80:10:10 및 70:10:20 split 생성
- stage별 통계와 split manifest
- 공통 canonical 스키마
- 동일 Retrieve candidate, Rank, inventory, metric schema

다른 데이터셋도 모델 hyperparameter와 k를 독립적으로 최적화할 수 있지만, 두 split과 seed schedule, validation-before-test gate, final tidy CSV schema는 동일하게 유지한다.

데이터셋별로 필수 설정이 없으면 기본값을 만들지 않고 명시적 `unsupported` 또는 manifest의 정책 필드를 남긴다.

### 10.4 신규 Adapter 테스트

신규 데이터셋 Adapter는 fixture 기반 테스트를 통과해야 한다.

| 테스트 | 조건 |
|---|---|
| Type conversion | timestamp/ID가 canonical 타입으로 변환됨 |
| Unknown event | 허용되지 않은 event가 정상 학습 데이터에 혼입되지 않음 |
| Missing/duplicate | invalid와 duplicate 규칙이 명세대로 적용됨 |
| Timestamp split | 동일 timestamp가 stable 정렬로 처리되고 partition이 비어 있지 않음 |
| Inventory leakage | test 이후 inventory 값이 test query에 사용되지 않음 |
| Unknown inventory | missing inventory가 조정되지 않고 unknown으로 기록됨 |
| Category leakage | train cutoff 이후 category이 graph에 사용되지 않음 |
| Missing category | item node는 유지되고 category edge만 생략됨 |

Adapter 테스트 통과 후에만 전처리 공통 stage를 실행한다.

## 11. 논문 실험 표와 그림 규약

### 11.1 세 가지 표 형식

논문용 성능 표는 아래 세 가지를 모두 생성한다.

| 표 형식 | CSV | 용도 |
|---|---|---|
| 주표 | `paper_primary_table.csv` | 모델×split×K=50 또는 selected K의 평균±표본 std |
| 전체 K 표 | `paper_k_heatmap_table.csv` | 모델×split×K×metric의 전체 값 |
| Seed 원점수 표 | `paper_seed_table.csv` | 각 seed의 split/model/metric 원점수와 평균/std |

주표 열 예시:

```text
dataset,experiment_phase,split_config,comparison_protocol,scope,inventory_enabled,model,metric,k,seed_42,seed_43,seed_44,mean,std
```

동일 표에 `all_catalog`과 `shared_candidate`를 혼합하지 않고 `comparison_protocol`로 분리한다. Inventory off/on은 별도 행 또는 `inventory_enabled` 열로 저장한다. 모든 숫자는 원점수 CSV에서 직접 파생하며 하드코딩하지 않는다.

`paper_seed_table.csv`에는 `dataset,experiment_phase,split_config,comparison_protocol,seed,model,loss,graph_variant,scope,inventory_enabled,gamma,k,metric,value`를 저장한다.

### 11.2 All/Warm scope

`all_users`와 `warm_users`는 별도 표와 그림으로 분리한다. 파일명과 열 이름에 scope를 반드시 포함한다.

```text
paper_primary_<comparison_protocol>_all_users.csv
paper_primary_<comparison_protocol>_warm_users.csv
paper_k_<comparison_protocol>_all_users.csv
paper_k_<comparison_protocol>_warm_users.csv
```

Inventory query-level 표는 별도 scope로 분리하고 기존 user-level 표와 직접 합산하지 않는다.

### 11.3 Seed 불확실성

각 seed 원점수는 `experiment_metrics.csv`에 유지한다. 요약 표에는:

- 평균
- 표본 표준편차
- paired seed 차이
- seed별 원점수

을 저장한다.

Paired difference는 동일 split/model/loss/ablation/K/metric에서 inventory off/on 또는 다른 비교 조건의 seed별 차이를 기록한다.

```text
paired_delta = on_score_seed - off_score_seed
```

Seed가 세 개가 아니거나 누락되면 confidence를 계산하지 않고 seed coverage를 명시한다.

### 11.4 필수 그림

모든 그림은 같은 tidy CSV에서 파생한다.

| 그림 | 입력 | 의미 |
|---|---|---|
| K curve | `paper_k_heatmap_table.csv` | 각 모델의 K별 metric 변화 |
| Ablation bar | `ablation_metrics.csv`, `category_ablation_metrics.csv` | candidate/rank/fusion/inventory/category graph 차이 |
| Seed confidence | `seed_summary.csv` | 평균±표본 std 또는 seed 원점수 CI |
| Inventory paired difference | `paired_inventory_metrics.csv` | seed별 off→on paired change |

각 그림에 dataset, split, comparison protocol, scope, metric, inventory/gamma, seed 수를 제목 또는 파일 metadata에 기록한다. All-catalog와 shared-candidate 결과는 별도 그림으로 저장한다. Figure color는 모델별로 고정한다.

### 11.5 Figure 생성 규약

모든 그림은 PNG와 PDF로 동시에 저장한다.

```text
figures/
├── k_curve_<metric>_<scope>.png
├── k_curve_<metric>_<scope>.pdf
├── ablation_<metric>_<scope>.png
├── ablation_<metric>_<scope>.pdf
├── seed_confidence_<metric>_<scope>.png
├── seed_confidence_<metric>_<scope>.pdf
├── inventory_paired_difference_<metric>_<scope>.png
└── inventory_paired_difference_<metric>_<scope>.pdf
```

- 그림은 CSV 직접 읽기만 허용하며 결과값을 하드코딩하지 않는다.
- 선택된 하이퍼파라미터와 선택 metric을 그림 설정에 포함한다.
- Test-only 결과와 validation curve를 혼합하지 않는다.
- Validation 선택 곡선은 별도 `validation_` prefix를 사용한다.
- Test figure는 최종 고정 설정으로 생성한다.

## 12. 구현 우선순위 및 완료 기준

### 12.1 신규 구현 위치

현재 legacy 코드는 수정하지 않는다. 새 실행 구현은 별도 폴더에 만든다.

```text
Model/revision_pipeline/
├── main.py
├── progress.py
├── data_adapter.py
├── preprocessing.py
├── retrieve.py
├── candidate_analysis.py
├── rank.py
├── model_comparison.py
├── category_ablation.py
├── inventory.py
├── evaluation.py
├── artifacts.py
├── plotting.py
├── test_revision_v2.py
├── test_retrieve.py
└── pipeline_config.json
```

메인 진입점은 `main.py`다.

현재 Retailrocket Adapter, 전처리/K-core/시간 split, 공통 콘솔 진행률, ALS/BPR Retrieve, validation candidate/union/Jaccard, LightGCN Rank(loss/graph variant), validation shared-candidate Category ablation, validation-only Model comparison, event-time Inventory 평가, locked-selection Final test 평가, multi-seed 리포팅·논문 표/그림(`artifacts.py`, `plotting.py`), `complete.json` 검증 게이트, Python base-phase 통합 실행기(`runner.py` / `pipeline_config.json`), manifest/hash와 합성 테스트가 구현되었다. CLI에서 `preprocess`, `retrieve`, `rank-train`, `category-ablation`, `model-compare`, `inventory-eval`, `final-test`, `report`, `verify`, `run-all --phase base`를 실행할 수 있으며, `run-all`은 `<run_id>/run_config.json`과 append-only `<run_id>/commands.jsonl`을 남기고 완료 단계를 안전하게 재사용한다. `run-all --phase tuned` (OFAT hyperparameter 튜닝 및 `hyperparameter_trials.csv`)는 base 실행 완료 후 진행할 수 있도록 baseline `complete.json` 게이트와 함께 대기 상태다. Model comparison은 다섯 모델을 all-catalog 및 shared-candidate protocol에서 all/warm validation users와 전체 K로 평가하고, validation NDCG@50으로 LightGCN variant와 fusion weights를 선택한다. Inventory eval은 선택된 Hybrid 설정과 고정 `gamma=1.5`로 test 시점 as-of 재고 on/off를 paired 비교하고, validation gamma sensitivity(`[0.5, 1.0, 1.5, 2.0]`)를 함께 `split_<split>/inventory/seed_<seed>/`에 저장한다. Final-test 평가는 validation에서 고정된 선택 설정을 사용해 `split_<split>/final_test/seed_<seed>/`에 user-level test 5-model 비교(`all_catalog`/`shared_candidate`), test retrieval 진단, test category/fusion/candidate-source ablation, `seed_metrics_wide.csv`, `timing_metrics.csv`를 생성하며, `report`와 `verify`는 `<run_id>/reports/`, `<run_id>/figures/`(PNG+PDF), `<run_id>/complete.json`을 생성·검증한다.

### 12.2 구현 순서

각 단계는 독립 실행 가능하며 `run_pipeline.ps1`에서 현재 구현된 단계를 같은 순서로 자동 실행한다. 단계별 디버깅과 end-to-end 재현 실행을 모두 지원하며, 각 stage는 manifest와 선행 artifact hash를 확인한다.

01. `progress.py` — 모든 장시간 코드가 공유하는 전체/하위 단계 진행률 표시 helper
02. `data_adapter.py` — 원본 load, canonicalize, schema/ID/event 검증, inventory/category 이력 추출
03. `preprocessing.py` — missing/duplicate/valid 처리, K-core 3, 80:10:10과 70:10:20 split, stats/manifest
04. IF-free preprocess 검증 — 신규 구현에 IF 코드/설정/output/test를 추가하지 않고 legacy는 수정하지 않음
05. `retrieve.py` — ALS/BPR 학습, validation checkpoint/epoch 선택, embeddings와 source candidates 저장 (구현 완료)
06. `candidate_analysis.py` — union 생성, Candidate Recall/coverage, 같은 K의 user-wise 및 pooled Jaccard 산출 (구현 완료; Retrieve CLI에서 실행)
07. `rank.py` — `ui_only`/`ui_item_category` graph variant별 InfoNCE/BPR 학습, validation checkpoint, embedding 저장
08. `category_ablation.py` — 동일 user-item edge와 candidate hash 검증, NDCG/Recall paired category delta 산출
09. `model_comparison.py` — ALS/BPR/LightGCN/ALS+BPR/Hybrid의 all-catalog 및 shared-candidate 결과 생성, validation fusion 선택 (구현 완료)
10. `inventory.py` — event-time as-of join, inventory on/off/gamma, paired query artifact 저장 (구현 완료)
11. `evaluation.py` — user-level/event-query-level metric, all/warm scopes, 전체 K 및 `final-test` 산출 (구현 완료)
12. `artifacts.py` 및 `plotting.py` — hash/stage status/timing/seed summary, 표 및 그림 생성, `complete.json` 게이트 (구현 완료)
13. `test_revision_v2.py`, `test_retrieve.py` — 전처리와 Retrieve 합성 contract/end-to-end 검증

수동 실행은 원하는 stage에서 시작할 수 있다. 단, required dependency artifact가 없거나 그 hash가 맞지 않으면 명확한 오류를 내고 선행 stage를 안내한다. `run_pipeline.ps1`은 hash가 일치하는 stage output을 재사용하고, 매 실행마다 고유한 `pipeline_run_summaries` 파일을 남긴다. 변경된 입력/config/code는 새 run_id를 사용한다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  .\Model\revision_pipeline\run_pipeline.ps1 -RunId <new_run_id> -Device cuda
```

### 12.3 Legacy 경계

다음 두 구현은 물리적으로 분리한다.

- legacy: `Model/paper/`, `Model/paper_revision/`의 기존 코드와 결과
- new: `Model/revision_pipeline/`

신규 pipeline은 legacy module을 import해 모델 구현을 재활용하지 않는다. 공통 파라미터와 artifact는 신규 경로에서 재구현하거나 명시적으로 adapter로 이관한다.

신규 구현에서 기존 IF 관련 테스트를 따라할 필요가 없다.

### 12.4 각 단계의 완료 기준

| 단계 | 완료 기준 |
|---|---|
| Adapter | canonical table과 inventory/category 이력이 schema test 통과 |
| Preprocessing | 두 split CSV와 stats/manifest/hash가 생성되고 K-core가 수렴 |
| IF removal | 신규 코드/산출물/test에서 IF 식별자가 없음 |
| Retrieve | ALS/BPR checkpoint/epoch, union, all/warm coverage CSV 존재 |
| Candidate analysis | matched K별 per-user Jaccard와 pooled Jaccard가 검증됨 |
| Rank | graph node/edge/count, embedding, loss history, candidate score CSV 존재 |
| Category ablation | 두 graph variant 모두 평가되고 paired delta와 category edge coverage 저장 |
| Model comparison | 5개 모델 결과가 all-catalog/shared-candidate 각각에 생성 |
| Inventory | event query snapshot과 off/on query metric이 동일 query에서 비교됨 |
| Evaluation | 전체 K와 필수 metric, seed별 원점수 및 seed summary 존재 |
| Plotting | 필수 PNG/PDF와 source CSV가 존재 |
| Reproducibility | 두 번 실행해 동일 seed/config의 artifact hash가 일치 |

최종 완료는 다음을 모두 만족해야 한다.

- 합성 테스트 통과
- 80:10:10과 70:10:20 산출물 생성
- seed 42/43/44 실행 또는 누락 사유 명시
- validation-before-test 선택 기록
- 필수 CSV와 시간 측정 저장
- 원본/canonical/code/config/artifact hash 저장
- IF 식별자와 IF 산출물 부재
- user-level과 inventory event-query-level 결과 분리
- 다섯 모델의 all-catalog 및 shared-candidate 비교 결과 생성
- 논문 주표, 전체 K 표, seed 원점수 표 생성

완료된 run은 `complete.json`을 생성하고 구현이 완료되기 전에는 `complete.json`을 만들지 않는다.

### 12.5 Base 및 tuned 실행 gate

- `base` phase는 모든 stage와 두 split, seed 42/43/44를 포함한 완전한 end-to-end 실행이다.
- `base` phase에서 `complete.json`과 validation/test metrics가 생성되기 전에는 튜닝을 시작하지 않는다.
- `tuned` phase는 별도 run ID를 사용하고 manifest에 `baseline_run_id` 및 baseline manifest hash를 기록한다.
- 튜닝은 validation artifact만 사용한다. Base test 점수는 hyperparameter 선택, trial pruning, tie-break에 입력하지 않는다.
- `tuned` phase는 선택된 설정을 고정하고 seed 42/43/44, 두 split에서 최종 test를 실행한다.
- Base와 tuned의 결과는 같은 metric/split/protocol/seed로 나란히 비교하며 서로의 artifact를 덮어쓰지 않는다.

