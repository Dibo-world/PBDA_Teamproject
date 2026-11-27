# Model

추천 시스템 코드를 논문 원본, 기존 리비전, 신규 재현 파이프라인(`revision_pipeline`)으로 나눠 둡니다.

| 폴더 | 내용 | 출처 / 비고 |
|------|------|------|
| [`paper/`](paper/) | 제출·GitHub에 올라간 원본 모델 코드 | [Nekerworld/PBDA_Teamproject](https://github.com/Nekerworld/PBDA_Teamproject.git) `Model/` (legacy) |
| [`paper_revision/`](paper_revision/) | IEEE Access 리비전용 재현·공정 프로토콜·paper_v2 실험 코드 | 기존 워크스페이스 개량본 (legacy) |
| [`revision_pipeline/`](revision_pipeline/) | IF 제거·해시 검증·불변 산출물 기반 통합 파이프라인 (전처리/K-core/시간 분할 → ALS+BPR Retrieve → LightGCN Rank & Category Ablation → 5모델 비교 → Event-time Inventory 평가 → Locked Final Test → 다중 seed 논문 표·그림 & `complete.json` 게이트) | 현행 신규 구현 ([설계 명세](REVISION_GUIDE.md), [실행 Runbook](REVISION_EXPERIMENT_RUNBOOK.md)) |

## 실행

### 1. 현행 신규 파이프라인 (`revision_pipeline/`)

원본 데이터는 프로젝트 루트의 `data/retailrocket/raw/`(`events.csv`, `item_properties_part1.csv`, `item_properties_part2.csv`, `category_tree.csv`)에 두고, 실행 결과는 `data/retailrocket/processed/<run_id>/`에 격리 저장됩니다.

```powershell
# 의존성 설치 (가상환경 권장)
pip install -r Model/revision_pipeline/requirements.txt

# 1) 합성 데이터 계약 테스트 (원본 데이터 없이 전체 35개 테스트 검증)
.\.venv\Scripts\python.exe -m pytest .\Model\revision_pipeline -q

# 2) Base phase 전체 실행 (2 split × seed 42/43/44, 리포트·그림·complete.json까지)
.\.venv\Scripts\python.exe .\Model\revision_pipeline\main.py run-all `
  --phase base --run-id retailrocket_base_20261128 --device cuda
```

PowerShell 스크립트로 단계별 요약(`pipeline_run_summaries/`)과 함께 실행할 수도 있습니다:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  .\Model\revision_pipeline\run_pipeline.ps1 -RunId retailrocket_base_20261128 -Seeds 42 43 44 -Device cuda
```

- **단계별 개별 실행**: `main.py`에서 `preprocess`, `retrieve`, `rank-train`, `category-ablation`, `model-compare`, `inventory-eval`, `final-test`, `report`, `verify`를 각각 단독 실행할 수 있습니다.
- **재사용 및 불변성**: 중단 후 같은 `--run-id`로 다시 실행하면 해시가 일치하는 완료 단계는 자동 재사용(`reused`)되고 `commands.jsonl`에 기록됩니다. 설정을 바꿀 때는 새 `--run-id`를 사용하세요.
- **주요 산출물**: `data/retailrocket/processed/<run_id>/` 아래에 `reports/`(논문 표·`seed_summary.csv`·`environment.json`), `figures/`(PNG+PDF), `run_config.json`, `commands.jsonl`, `complete.json`이 생성됩니다.
- **튜닝 단계**: `--phase tuned`(OFAT 하이퍼파라미터 튜닝)는 `base` 실행이 완료되어 `complete.json`이 생성된 뒤 진행합니다.

### 2. Legacy: 원본 파이프라인 (`paper/`)

```powershell
cd Model/paper
python model.py
```

### 3. Legacy: 기존 리비전 실험·시각화 (`paper_revision/`)

```powershell
cd Model/paper_revision
python experiments.py --output-dir ../../data/research_revision_paper --device cuda
python viz.py --experiment-dir ../../data/research_revision_paper --output-dir ../../data/research_revision_paper/figures
python -m pytest test_revision.py -q
```

데이터는 프로젝트 루트의 `data/`를 사용합니다 (`revision_pipeline`은 `data/retailrocket/raw/` 및 `data/retailrocket/processed/`, `paper_revision`은 `data_protocol.ROOT` 기준).
