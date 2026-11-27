# Revision Pipeline — 실행 흐름과 결과 읽기

> 이 문서는 [REVISION_GUIDE.md](./REVISION_GUIDE.md)의 빠른 참조용 runbook이다. 현재 `preprocess`, ALS/BPR `retrieve`, LightGCN `rank-train`, validation shared-candidate `category-ablation`, validation-only `model-compare`, event-time `inventory-eval`, locked-selection `final-test`, 통합 리포팅·그림 `report`, 완료 게이트 `verify`, 그리고 Python `run-all --phase base` stage를 실행할 수 있다. [run_pipeline.ps1](./revision_pipeline/run_pipeline.ps1) 및 `python main.py run-all`은 현재 구현된 단계를 순서대로 실행하고 재사용·로그를 기록한다.

## 1. 한눈에 보는 전체 흐름

파이프라인은 단계를 따로 실행하거나 `run_pipeline.ps1`로 현재 구현된 전체 단계를 순서대로 실행할 수 있다. 각 단계 결과는 다음 단계의 입력 artifact가 된다.

```text
BASE PHASE
01 Preprocess
   raw → canonical → 결측/중복/유효 이벤트 처리 → K-core → 두 시간 split
02 Retrieve
   train → ALS/BPR 학습 → validation checkpoint/epoch 선택
   → Top-K candidates/union → Candidate Recall / Jaccard → embeddings 저장
04 Rank train
   train graph → LightGCN(InfoNCE/BPR, category on/off) → embeddings
05 Model compare
   ALS / BPR / LightGCN / ALS+BPR / Hybrid
   → all-catalog 및 shared-candidate 비교
06 Fusion select
   validation NDCG@50으로 score weight 고정
07 Inventory eval
   event-time 재고 on/off, gamma 비교
08 Final test + verify
   고정된 설정 평가 → CSV/hash/test 확인 → complete.json

TUNED PHASE
09 Base 완료 후, validation에서만 제한된 OFAT hyperparameter 실험
10 선택된 파라미터를 고정해 tuned test 실행
11 base와 tuned 결과를 같은 split/seed/protocol/K에서 비교
```

### 실행 모드

- **단계 실행:** 디버깅이나 부분 재실행에 사용한다. 선행 artifact와 hash가 있어야 한다.
- **전체 실행:** `python main.py run-all --phase base --run-id <base_run_id> --device cuda` 또는 `run_pipeline.ps1`으로 구현된 base 단계 전체를 순서대로 orchestration하고, hash가 일치하는 완료 단계는 재사용한다.
- **실험 순서:** 먼저 두 split과 seed 42/43/44를 포함한 base 전체 실행을 완료한다. 그 후 별도 `tuned` run에서 튜닝한다.
- **test 보호:** base test는 baseline 결과로 기록하되 tuned 설정 선택에는 사용하지 않는다. 모든 tuned 선택은 validation 기준이다.
- **상태:** `preprocess`, `retrieve`, `rank-train`, `category-ablation`, `model-compare`, `inventory-eval`, `final-test`, `report`, `verify`, `run-all --phase base` 명령과 PowerShell 실행 스크립트가 구현되어 있다. `run-all --phase tuned` (OFAT 튜닝 및 `hyperparameter_trials.csv`)는 base 실행 완료 후 진행할 예정이다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  .\Model\revision_pipeline\run_pipeline.ps1 -RunId <new_run_id> -Device cuda
```

`-ExecutionPolicy Bypass`는 이 PowerShell 프로세스에만 적용되며 시스템의 실행 정책을 영구 변경하지 않는다.

기본으로 두 split(`80-10-10`, `70-10-20`)과 seed 42를 실행한다. 특정 split이나 seed를 지정할 수도 있다. 전체 실행이 끝나거나 중간에 실패해도 요약 JSON과 단계별 CSV를 `data\retailrocket\processed\pipeline_run_summaries\`에 저장한다. JSON의 `complete`, `status`, `total_elapsed_seconds`와 CSV의 단계별 `status`, `elapsed_seconds`를 확인한다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  .\Model\revision_pipeline\run_pipeline.ps1 -RunId <new_run_id> `
  -SplitConfigs 80-10-10 -Seeds 42 43 44 -Device cuda
```

`rank-train`은 두 loss(InfoNCE/BPR)와 두 graph variant(UI-only/UI+category)를 모두 학습한다. 아래 짧은 CPU 명령은 smoke test용이며, 기본 실행은 가이드의 64차원·3 layer·최대 200 epoch 설정을 사용한다. `category-ablation`은 두 graph variant의 동일 user-item edge와 후보를 검증한 다음 GNN 점수만으로 validation shared-candidate NDCG/Recall paired delta를 저장한다. `model-compare`가 validation all-catalog/shared-candidate 결과를 생성하고, `inventory-eval`은 선택된 Hybrid 모델로 `split_<split>/inventory/seed_<seed>/`에 test as-of 재고 on/off(`gamma=1.5`) 및 validation gamma sensitivity 결과를 저장한다. `final-test`는 validation에서 고정된 선택 설정을 한 번만 적용해 `split_<split>/final_test/seed_<seed>/`에 user-level test 결과, test retrieval 진단, ablation 및 `timing_metrics.csv`를 저장한다.

```powershell
python main.py rank-train --run-id <run_id> --split-config 80-10-10 --seed 42 `
  --embedding-dim 4 --layers 1 --max-epochs 1 --min-epochs 1 --patience 1 --device cpu
python main.py category-ablation --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py model-compare --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py inventory-eval --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py final-test --run-id <run_id> --split-config 80-10-10 --seed 42
python main.py report --run-id <run_id>
python main.py verify --run-id <run_id> --missing-seeds-reason "single-seed smoke test"
python main.py run-all --phase base --run-id <base_run_id> --device cuda
```

전처리 stage는 현재 다음 명령으로 실행할 수 있다. 원본 파일이 기본 경로에 없으면 `--raw-dir`로 위치를 지정한다.

```powershell
python main.py preprocess --run-id <run_id> --raw-dir ..\..\data\retailrocket\raw
```

전처리가 완료된 run에서 각 split의 ALS/BPR Retrieve를 실행한다. 기본 `auto`는 CUDA-enabled PyTorch를 찾지 못하면 CPU를 사용한다. 같은 run/split/seed의 완성 산출물은 설정·입력·환경과 파일 hash를 확인한 뒤 재사용한다. 설정이나 실행 환경이 달라 기존 결과를 재사용할 수 없으면 기존 파일을 덮어쓰지 않고 오류를 내므로 새 run ID/seed를 사용한다.

이번 환경 확인에서 `.venv`는 `torch 2.11.0+cu128`이며 RTX 5070을 사용할 수 있다. Retrieve의 BPR과 Rank의 LightGCN에서 `--device auto`는 CUDA를 자동 선택하고, GPU 사용을 강제하려면 `--device cuda`를 지정한다. ALS는 NumPy/SciPy 구현이므로 CPU에서 실행된다. `requirements.txt`는 CUDA build를 고정하지 않으므로 다른 환경에서는 PyTorch CUDA 설치 여부를 별도로 확인한다.

```powershell
python main.py preprocess --run-id <new_gpu_run_id> --raw-dir ..\..\data\retailrocket\raw
python main.py retrieve --run-id <new_gpu_run_id> --split-config 80-10-10 --seed 42 --device cuda
python main.py retrieve --run-id <new_gpu_run_id> --split-config 70-10-20 --seed 42 --device cuda
python main.py retrieve --run-id <run_id> --split-config 80-10-10 --seed 43 --device auto --bpr-negative-sampler uniform
python main.py rank-train --run-id <new_gpu_run_id> --split-config 80-10-10 --seed 42 --device cuda
```

기존 CPU 산출물과 같은 run/split/seed 경로를 재사용하려고 하면 기록된 PyTorch/device 환경과 현재 환경이 달라 검증 단계에서 중단된다. CPU 결과를 보존하면서 GPU 실험을 하려면 새 run ID를 사용한다.

Retrieve의 ALS는 `scipy.sparse` confidence 행렬을 사용한 `numpy.linalg.solve` 구현이며 `implicit` 패키지는 필요하지 않다. BPR의 기본 negative sampler는 popularity이고, OFAT 비교 시 `--bpr-negative-sampler uniform`으로 균등 sampler를 지정한다. BPR epoch 선택은 validation Recall@50 우선, 동률이면 validation pairwise loss로 한다. Rank는 train-only graph와 validation candidate union으로 학습/선택하며 test 파일은 읽지 않는다.

## 2. 단계별 결과 확인

| 단계 | 무엇을 하는가 | 결과 파일과 먼저 볼 항목 | 해석 방향 |
|---|---|---|---|
| 01 Preprocess | 원본을 canonical화하고 결측/중복/이벤트를 처리한 뒤 전체 데이터에 K-core 3, 80:10:10·70:10:20 시간 분할을 적용 | `preprocessing_statistics.csv`: `interaction_total`, 이벤트별 count/ratio, `removed_*_ratio`, `unique_user_count`, `unique_item_count`, `density`, 평균 interaction/user; `manifest.json`: split cutoff/실제 비율; split별 `train.csv`, `validation.csv`, `test.csv` | 단계별 삭제율과 유저/아이템 감소가 어디서 발생했는지 확인한다. K-core 전후 interaction 감소와 이벤트 종류별 잔존율을 함께 본다. Density 상승만으로 데이터 품질이나 추천 성능이 좋아졌다고 판단하지 않는다. |
| 02 Retrieve | ALS/BPR을 train으로 학습하고 validation으로 checkpoint/epoch를 선택한 뒤 후보·union·coverage/Jaccard를 생성 | `model_config.json`; 4개 embedding CSV; `als_training_history.csv`, `bpr_training_history.csv`; `als_candidates.csv`, `bpr_candidates.csv`, `als_bpr_candidates_union.csv`; Jaccard/metrics/coverage CSV | Candidate Recall은 정답을 ranker에 전달할 수 있는지 보여준다. Jaccard가 높으면 후보가 중복되고, 낮으면 다양할 수 있지만 좋은 성능을 보장하지 않는다. **Jaccard와 union Candidate Recall을 함께** 해석한다. Union@500은 최대 1000개일 수 있으므로 ALS@1000/BPR@1000 대조군과 크기·coverage도 비교한다. |
| 04 Rank train | user-item graph와 선택적으로 item-category graph를 구성해 LightGCN을 학습 | `nodes.csv`, `edges.csv`, `node_counts.csv`: 노드/edge 수와 `category_link_coverage`; `training_history.csv`: loss, validation NDCG@50, 선택 epoch; embedding CSV; `model_config.json` | train loss가 낮다는 사실만으로 rank 성능이 좋다고 결론 내리지 않는다. validation NDCG@50과 선택 epoch를 본다. Category 조건은 edge coverage를 함께 확인한다. |
| 05 Category ablation | `ui_only`와 `ui_item_category` graph를 InfoNCE/BPR 각각에서 비교 | `category_ablation_metrics.csv`, `category_ablation_per_user.csv`, `category_ablation_summary.csv`; graph variant별 `node_counts.csv`, config | category_on − category_off paired delta가 양수면 해당 설정에서 category edge가 도움을 준 것이다. seed·유저 편차, NDCG@50과 Recall@50을 같이 보고, user-item edge 및 candidate hash가 같은지 확인한다. |
| 06 Model comparison | validation에서 다섯 모델을 두 후보 비교 protocol로 평가하고 LightGCN/fusion을 선택 | `model_comparison.csv`, `experiment_metrics.csv`, `per_user_metrics.csv`, `model_config.json` | `all_catalog`은 전체 train item catalog를 대상으로 하고, `shared_candidate`는 동일 ALS∪BPR union을 사용한다. 두 protocol 결과를 섞지 않는다. Test split은 읽지 않으며 결과는 validation 선택/비교용이다. |
| 07 Fusion select | ALS/BPR/LightGCN 정규화 점수의 validation weight 선택 | validation ranking 결과, config의 `w_als`, `w_bpr`, `w_gnn`; base equal-weight와 selected weight 비교 | validation NDCG@50으로 선택한다. LightGCN 단독, ALS+BPR(w_gnn=0), 세 모델 Hybrid를 구분한다. test 점수로 weight를 재선택하지 않는다. |
| 08 Inventory eval | test positive event 시점의 재고를 후보에 매칭하고 on/off와 gamma를 비교 | split별 `inventory_test_snapshot.csv`, `inventory_query_metrics.csv`, `inventory_query_recommendations.csv`; 공통 `inventory_history.csv` | 반드시 같은 event-time query와 후보에서 on/off를 paired 비교한다. `gamma=1`은 multiplier상 neutral이다. `unknown` 비율이 크면 재고 정책 효과를 과대 해석하지 않는다. User-level 성적과 event-query 성적은 다른 평가 단위다. |
| 09 Hyperparameter tuning | base 완주 후 ALS/BPR/LightGCN의 작은 OFAT grid 탐색 | `hyperparameter_trials.csv`: 후보값, validation NDCG@50, 선택 여부, config hash, 학습시간; `experiment_metrics.csv`: `experiment_phase` | base와 tuned는 같은 split, seed, protocol, scope, K에서 비교한다. validation 점수가 올랐더라도 test 성능이 반드시 오른다는 보장은 없다. test를 튜닝 선택에 사용하지 않는다. |
| 10 Final reporting | seed 결과 집계, 논문용 CSV/그림 생성 및 검증 | `seed_summary.csv`, `paper_primary_table.csv`, `paper_k_heatmap_table.csv`, `paper_seed_table.csv`, `timing_metrics.csv`, `figures/`, `complete.json` | 평균만 보지 말고 3개 seed 원점수와 표본 표준편차를 함께 본다. 결과가 완성되었는지는 `complete.json`, hash, 필수 파일 존재로 확인한다. |

## 3. 실험별 확인표

### 3.1 Retrieve: ALS/BPR 후보 비교

**검색 키워드**

```text
5.3 Candidate 생성 및 union
Candidate Jaccard
5.4 Cold-start 및 retrieval 평가
candidate_jaccard_per_user.csv
```

**중요 파일**

- `als_candidates.csv`, `bpr_candidates.csv`: source별 Top-K와 순위/점수
- `als_bpr_candidates_union.csv`: union 중복 제거, `in_als_topk`, `in_bpr_topk`, source rank/score
- `candidate_jaccard_per_user.csv`: 사용자별 교집합 수, 합집합 수, Jaccard
- `retrieval_metrics.csv`: K별 평균/std Jaccard, pooled Jaccard, union 크기 및 Candidate Recall
- `retrieval_user_coverage.csv`: 평가 유저 중 후보를 받은 비율과 cold-start 유저

**해석**

- 높은 Jaccard: ALS와 BPR이 비슷한 후보를 찾음. 결합이 새 후보를 얼마나 더하는지 union Recall과 단독 추가 정답 수를 확인한다.
- 낮은 Jaccard: 서로 다른 후보를 찾음. 이 다양성이 실제 정답 coverage 상승으로 이어졌는지 확인한다.
- Union Recall 증가: 후보 생성 단계의 coverage 개선이다. 최종 NDCG 개선과 같은 의미는 아니다.
- `all_users`와 `warm_users`는 분리해 읽는다. `all_users`에는 후보가 없는 신규 유저가 포함되며, 이 경우 Recall 0이다.
- 같은 K끼리 Jaccard를 우선 비교한다. ALS@100과 BPR@500 같은 서로 다른 K는 별도 조합으로 해석한다.

### 3.2 Rank: loss 및 category 유무

**검색 키워드**

```text
6.2 그래프와 노드
6.4 Loss 조건
LightGCN category ablation
category_link_coverage
category_ablation_summary.csv
```

**중요 파일**

- `training_history.csv`: validation NDCG@50, 선택 epoch, train loss
- `node_counts.csv`: user/item/category node와 edge 수, category 연결률
- `edges.csv`: user-item와 item-category 관계가 train 기준인지 확인
- `category_ablation_metrics.csv`: graph variant × loss × protocol 집계
- `category_ablation_per_user.csv`: 유저별 category on/off 변화
- `category_ablation_summary.csv`: seed별 paired delta와 평균/std

**해석**

- InfoNCE와 BPR 비교에서는 loss 외의 graph, seed, 하이퍼파라미터가 같은지 먼저 확인한다.
- Category ablation은 `ui_only` 대비 `ui_item_category`의 delta로 본다. Delta가 전체 평균에서만 양수이고 seed별 결과가 불안정할 수도 있으므로 seed 분산도 확인한다.
- Category 연결률이 낮으면 전체 모델 평균에서 category 효과가 희석될 수 있다. 성능 delta와 함께 보고한다.
- 주 결론은 `shared_candidate` 결과로 후보 차이를 통제하고, `all_catalog`는 전체 시스템 성능을 보완한다.

### 3.3 다섯 모델 비교와 후보 protocol

**검색 키워드**

```text
8.3 다섯 모델과 두 비교 protocol
all_catalog
shared_candidate
model_comparison.csv
```

**모델 정의**

| 모델 | 읽는 방법 |
|---|---|
| ALS | ALS 점수 단독 순위 |
| BPR | BPR 점수 단독 순위 |
| LightGCN | LightGCN 점수 단독 순위 |
| ALS+BPR | ALS/BPR normalized score 결합 |
| Hybrid | ALS/BPR 후보 union을 LightGCN까지 포함해 재정렬하는 제안 모델 |

**두 protocol의 해석 차이**

- `all_catalog`: 전체 train item catalog 대상. 모델과 Hybrid 사이의 후보 생성 범위 차이까지 포함한 end-to-end 비교다. Candidate Recall/coverage와 latency도 확인한다.
- `shared_candidate`: 모든 모델이 같은 ALS∪BPR union을 사용한다. 후보 집합을 고정했을 때 score/ranker가 주는 차이를 본다.
- Hybrid가 all-catalog에서 낮아도 shared-candidate에서 좋다면 ranker 자체보다 candidate coverage가 병목일 수 있다.
- shared-candidate에서 LightGCN이 더 좋지만 Hybrid가 낮다면 score normalization/fusion weight 또는 ALS/BPR retrieval score 결합을 점검한다.
- `NDCG@K`는 정답 순위의 위치를, `Recall@K`는 회수한 정답의 비율을 본다. 둘 중 하나만 보고 모델 우열을 단정하지 않는다.

### 3.4 Base와 tuned 비교

**검색 키워드**

```text
8.1 실험 순서
8.6 Hyperparameter 실험
hyperparameter_trials.csv
experiment_phase
12.5 Base 및 tuned 실행 gate
```

**중요 파일**

- `hyperparameter_trials.csv`: 모든 trial과 validation 선택 근거
- `experiment_metrics.csv`: 각 phase/seed/split/protocol별 원점수
- `seed_summary.csv`: seed 평균과 표본 표준편차
- `model_config.json` / run manifest: 선택 파라미터, hash, checkpoint

**해석**

- tuned 성능은 반드시 같은 split, seed, scope, protocol, K의 base 결과와 비교한다.
- Validation NDCG@50은 설정 선택용이다. 최종 test는 선택된 설정을 고정한 뒤 비교 보고에 사용한다.
- 튜닝 후 validation 상승, test 하락이면 과적합/seed 민감성 가능성을 검토한다. 설정을 test 결과에 맞춰 다시 고르지 않는다.
- OFAT는 한 번에 파라미터 하나만 바꾸므로 개별 파라미터 영향은 읽기 쉽지만, 파라미터 간 상호작용을 완전히 탐색하지는 않는다.

### 3.5 Inventory on/off

**검색 키워드**

```text
7.1 재고 이력과 query
7.2 On/off 및 gamma
inventory_test_snapshot.csv
inventory_query_metrics.csv
```

**해석**

- on/off는 같은 query/candidate/seed에서 paired delta를 확인한다.
- Gamma는 available item 점수를 재조정하는 강도다. `gamma=1`과 off는 순위상 neutral이어야 한다.
- `gamma=0.5`는 available 점수를 낮추고, `gamma=1.5`는 높이는 조건이다. Recall/NDCG가 올라가도 unavailable truth가 제외되는 평가인지, 실제 정책 목표에 맞는지 살핀다.
- Unknown 재고는 score를 바꾸지 않는다. Unknown 비중 및 `property_timestamp`가 query timestamp보다 앞선 상태인지 검증한다.
- 이 결과는 event-time query-level이다. user-level 추천 결과 표와 숫자를 직접 비교하지 않는다.

## 4. 지표를 읽는 공통 규칙

| 지표 | 높을 때 의미 | 주의할 점 |
|---|---|---|
| CandidateRecall@K | 정답 item이 Rank 후보에 더 많이 포함됨 | 후보 크기가 다르면 Recall도 커질 수 있으므로 union size/단일 모델 @1000 대조군을 확인 |
| NDCG@K | 정답을 더 높은 순위에 배치 | 대표값은 NDCG@50, 선택 지표도 명시 |
| Recall@K | 정답 item 중 추천으로 회수한 비율 | 모든 positive item을 같은 비중으로 취급 |
| Precision@K | 추천 item 중 정답 비율 | K 및 평가 사용자별 positive 수에 영향을 받음 |
| HitRatio@K | 정답을 하나 이상 맞힌 사용자/query 비율 | 정답 개수에 대한 전체 회수량을 보여주지는 않음 |
| MRR@K | 첫 정답이 앞쪽에 있을수록 큼 | 첫 적중 중심 |
| MAP@K | 여러 정답의 순위 정확도를 요약 | NDCG와 다른 relevance weighting |
| Coverage@K | catalog 중 추천된 고유 item 범위 | 높다고 개인별 정확도가 높다는 뜻은 아님 |
| Jaccard@K | ALS와 BPR 후보 겹침 정도 | 후보 품질이 아니라 후보 중복/유사도 진단값 |

모든 결과에서 아래 키가 같은 행끼리 먼저 비교한다.

```text
dataset, split_config, seed, comparison_protocol, scope,
experiment_phase, graph_variant, loss, inventory_enabled, gamma, K
```

- `all_users`: positive가 있는 전체 사용자/query. cold-start 포함, 후보가 없으면 0점.
- `warm_users`: train에 있었던 사용자/query. 협업 필터링의 warm-start 성능.
- `all_catalog`와 `shared_candidate`는 후보 공간이 다르므로 서로 섞지 않는다.
- Inventory user-level이 아닌 event-query 결과는 별도 표로 유지한다.
- 3 seed의 평균뿐 아니라 각 seed 원점수와 표본 표준편차를 확인한다. 편차가 크면 평균 개선만으로 안정적 개선이라 결론 내리지 않는다.

## 5. 빠른 Ctrl+F 키워드 색인

| 알고 싶은 내용 | `REVISION_GUIDE.md`에서 검색할 키워드 |
|---|---|
| 폴더/파일 저장 규칙 | `0. 전체 구조`, `run_id` |
| Retailrocket 원본 열과 canonical 열 | `1. 데이터셋 스펙`, `canonical interaction` |
| 결측/중복/K-core 순서와 통계 | `3. 전처리 파이프라인`, `preprocessing_statistics.csv` |
| split 비율과 cutoff | `4. 시간 분할`, `80:10:10`, `70:10:20` |
| ALS/BPR base 파라미터 | `5.2 현재 base 파라미터`, `ALS checkpoint`, `BPR early stopping` |
| 후보 union/Jaccard | `Candidate 생성 및 union`, `Candidate Jaccard` |
| Cold-start 범위 | `Cold-start 및 retrieval 평가`, `all_users`, `warm_users` |
| LightGCN graph/loss/category | `6.2 그래프와 노드`, `6.4 Loss 조건`, `LightGCN category ablation` |
| 다섯 모델 및 비교 방식 | `다섯 모델과 두 비교 protocol`, `all_catalog`, `shared_candidate` |
| Gamma/재고 시점 | `7.1 재고 이력과 query`, `7.2 On/off 및 gamma` |
| 전체 실험 순서 | `8.1 실험 순서` |
| OFAT 튜닝과 validation 기준 | `8.6 Hyperparameter 실험`, `hyperparameter_trials.csv` |
| 결과 파일 schema/시간 | `8.7 결과 CSV 계약`, `8.8 시간 측정` |
| Base 완료 후 tuned 시작 | `12.5 Base 및 tuned 실행 gate` |

## 6. 결과 확인 순서 체크리스트

논문 결과를 해석하거나 공유하기 전에 이 순서로 확인한다.

1. `complete.json`이 있고 해당 run의 `manifest.json`/config hash가 일치하는가?
2. 비교 중인 두 행의 split, seed, scope, protocol, K, loss, inventory 조건이 같은가?
3. Candidate 비교라면 후보 크기와 Jaccard, Candidate Recall을 같이 봤는가?
4. Rank/category 비교라면 candidate hash와 user-item edge가 동일한가?
5. Base와 tuned phase를 혼동하지 않았는가? tuned 선택은 validation에서만 했는가?
6. Inventory 결과는 동일 event-time query 기반인가? Unknown 재고 비율은 얼마인가?
7. 평균과 함께 seed별 원점수, 표준편차, paired delta를 확인했는가?
8. 표/그림이 raw result CSV에서 생성되었으며 하드코딩된 숫자가 아닌가?

> 이 runbook은 결과를 올바르게 탐색하고 해석하기 위한 안내다. 실제 output 파일이 생성되기 전에는 여기에 적힌 planned path와 schema를 현재 존재하는 산출물로 간주하지 않는다.
