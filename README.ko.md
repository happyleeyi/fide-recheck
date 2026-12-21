# 고주파가 먼저 사라지는가? 보고서의 코드

미니 프로젝트 보고서 *Do High Frequencies Dissipate First? Rechecking the Evidence in FIDE and
Comparing Various Ways to Match the Dissipation* (430.758 (002) 신호처리특강, Generative
Diffusion Models)의 코드와 결과입니다.

보고서는 FIDE(Galib, Tan, Luo, NeurIPS 2024)의 관찰 하나를 다시 확인하고, 노이즈를 더하는
여러 방식을 비교합니다.

| 폴더 | 보고서 | 하는 일 | 필요한 것 |
|---|---|---|---|
| `Q1/` | 2절, 그림 1 | forward 과정만 계산, 학습 없음 | numpy, matplotlib |
| `Q2/` | 3절과 4절, 표 1과 2 | 모델 9개를 seed 5개로 학습하고 평가 | PyTorch, 학습에는 GPU |

영문판은 `README.md`입니다.

## 준비

```
pip install -r requirements.txt
```

아래의 모든 명령은 그 스크립트가 있는 폴더(`Q1/` 또는 `Q2/`) 안에서 실행합니다.

| 쓰인 곳 | Python | numpy | matplotlib | PyTorch |
|---|---|---|---|---|
| 학습을 뺀 모든 것 (CPU) | 3.14.5 | 2.5.5 | 3.11.2 | 2.16.0 (CPU) |
| 학습과 생성 (RTX 4090 한 대) | | | | 2.5.1+cu124 |

## 그림과 표마다 명령 하나

아래 세 가지는 이 저장소에 들어 있는 결과 파일을 읽습니다. GPU가 필요 없고 몇 초 안에
끝납니다.

| 보고서의 항목 | 명령 | 출력 |
|---|---|---|
| 그림 1 | `cd Q1` 다음에 `python report_figures.py` | `Q1/figures/report_fig_residual_and_snr.pdf` |
| 표 1 | `cd Q2` 다음에 `python tables.py --setting w30n100` | `Q2/results/table_paper_w30n100.tex` |
| 표 2 | 같은 명령 | `Q2/results/table_metrics_w30n100.tex` |

두 `.tex` 파일은 보고서가 `\input`으로 읽는 표 그대로입니다.

## Q1을 처음부터

아래 seed 말고는 난수를 쓰지 않으므로 실행할 때마다 같은 수치가 나옵니다. 스크립트마다
`results/<이름>.json`, `results/<이름>.npz`와 `figures/`의 그림 하나를 씁니다. 전부 합쳐
CPU에서 1분이 걸리지 않습니다.

| 순서 | 명령 | 보고서가 여기서 가져오는 것 |
|---|---|---|
| 0 | `python check_setup.py` | 공통 코드의 점검. 보고서의 수치는 없음 |
| 1 | `python exp1_1_single_run.py` | 한 번씩 실행한 6개. block maximum이 중앙값보다 큰 비율이 처음 120 step에서 24% ~ 92%이고, inflation을 해도 많아야 24%에서 35%로 바뀜 |
| 2 | `python exp1_2_mean_vs_median.py` | 10,000번 실행. 1.18배, 창 최솟값, step 200의 중앙값 0.41, 그림 1의 왼쪽 칸 |
| 3 | `python exp1_3_many_runs.py` | 1,000번 실행. inflation이 있든 없든 52% |
| 4 | `python exp1_4_spike_vs_bump.py` | 높이가 같은 스파이크와 언덕의 잔차가 같음 |
| 5 | `python exp1_5_formula.py` | 잔차 식이 곡선을 1.5% 이내로 재현 |
| 6 | `python exp1_6_band_snr.py` | 대역별 SNR. step 169와 351, 노이즈 수준 0.26과 0.72, 파워 0.35와 2.53, inflation을 했을 때의 step 184, 292, 373, 그림 1의 나머지 두 칸 |
| 7 | `python report_figures.py` | 그림 1. 2번과 6번의 결과로 그림 |

## Q2를 처음부터

모든 명령에 `--setting w30n100`(창 길이 30, 100 step, 공개된 FIDE 코드의 설정)을 붙입니다.
붙이지 않으면 보고서에서 쓰지 않은 다른 설정으로 실행됩니다.

| 순서 | 명령 | 시간 | 나오는 것 |
|---|---|---|---|
| 1 | `python check_methods.py --setting w30n100` | 1초 | 대역마다 SNR이 1 아래로 떨어지는 step (3절) |
| 2 | `python check_sampler.py --setting w30n100` | 20초 | 가장 좋은 denoiser로 계산한 reverse 과정. 학습 없음 |
| 3 | `python smoke_test.py --quick --setting w30n100` | CPU에서 70초 | 모든 방법을 몇 update만 돌려 학습과 생성이 실행되는지 확인 |
| 4 | `python run_sweep.py --workers 1 --setting w30n100 --seeds 0,1,2,3,4 --n 20000 --sample-batch 20000` | RTX 4090 한 대에서 4.5시간 | 실행 45개(방법 9개, seed 5개). 실행마다 20,000 update를 학습하고 창 20,000개를 생성 |
| 5 | `python evaluate.py --setting w30n100` | CPU에서 1분 | `results/metrics_w30n100.json`과 `.csv` |
| 6 | `python paper_metrics.py --setting w30n100` | 3초 | `results/paper_metrics_w30n100.json` |
| 7 | `python tables.py --setting w30n100` | 1초 | 표 1과 2, 그리고 4절 본문이 인용하는 수치 |

GPU가 필요한 것은 4번뿐이고, 4번은 다시 돌리지 않아도 됩니다. 보고서의 실행 45개마다 이
저장소의 `Q2/runs/ar1_w30n100/<방법>/seed<k>/`에 다음 파일이 들어 있습니다.

| 파일 | 내용 |
|---|---|
| `stats_20000.npz` | 20,000 update 뒤에 생성한 창 20,000개의 요약 (block maximum, 가장 큰 한 step 변화, bin별 파워, 전체 값의 분위수, 처음 2,000개 창) |
| `train_log.json` | 그 실행의 설정과 학습 손실 |
| `sample_log_20000.json` | 생성의 설정 |
| `done.json` | 실행이 끝났다는 표시 |

그래서 5번에서 7번까지를 돌리면 표 1과 2의 모든 수치가 CPU에서 다시 계산됩니다. 학습한
모델(`model_*.pt`)은 넣지 않았습니다. sweep은 800 update와 4,000 update의 모델도 저장하지만,
보고서는 마지막 update만 쓰므로 그 통계만 넣었습니다.

## Seed

| 대상 | Seed |
|---|---|
| Q1과 Q2의 AR(1) 시계열 | 0 (`DATA_SEED`) |
| Q1, 한 번씩 실행 | seed 0 ~ 5. seed s는 창 s와 노이즈 seed 1000 + s를 씀 |
| Q1, 실험 1-2와 1-5 | 노이즈 seed 2 |
| Q1, 실험 1-3 | 노이즈 seed 3 |
| Q1, 실험 1-4 | 노이즈 seed 4(스파이크)와 5(언덕) |
| Q2, 학습 | 0, 1, 2, 3, 4. 네트워크의 초기값, 배치, 노이즈를 정함 |
| Q2, 생성 | 10000 + 학습 seed |
| Q2, 참값으로 쓰는 진짜 과정의 창 | 12345 (`TRUTH_SEED`) |

## 보고한 수치의 설정

| | Q1 | Q2 |
|---|---|---|
| 데이터 | 합성 AR(1), x_t = 0.5 x_{t-1} + e_t, e_t ~ N(0, 0.05^2), 표준화 | 같은 과정, 학습 창 20,000개 |
| 창 길이 | 50 | 30 |
| Step | 1000 step 중 앞의 200 | 100 |
| Schedule | beta가 1e-4에서 0.02까지 선형 | beta가 1e-4에서 0.2까지 선형 |
| rFFT bin | 26개, 가장 높은 5개를 inflation | 16개, 가장 높은 3개를 inflation |
| 대역 | 저주파 0-4, 중간 5-20, 고주파 21-25 | 저주파 0-2, 중간 3-12, 고주파 13-15 |
| Inflation 배율 | 1.1, 2, 3 | 1.1, 2, 3 |
| 네트워크 | 없음 | 공개된 FIDE 코드의 Transformer에서 block maximum 입력을 뺀 것, hidden 크기 64, head가 1개인 attention 층 8개, 파라미터 145,793개 |
| 학습 | 없음 | Adam, 학습률 1e-3, 배치 크기 2,000, 20,000 update, 평균제곱오차 |
| 생성 | 없음 | reverse 100 step, forward step의 분산을 사용, 모델마다 창 20,000개 |

값은 `Q1/q1_common.py`와 `Q2/q2_common.py`에 정해져 있고, 실행마다 `train_log.json`에
기록됩니다. `Q2/model.py`는 github.com/galib19/FIDE의 `Code/model.py`를 따릅니다.

## 코드의 이름과 보고서의 이름

| 코드 | 보고서 |
|---|---|
| `M0` | M0, 일반 DDPM |
| `M1_g1.1`, `M1_g2`, `M1_g3` | gamma = 1.1, 2, 3인 M1 |
| `M2_g1.1`, `M2_g2`, `M2_g3` | M2. 따로 학습하지 않음. M1의 출력에서 가장 높은 bin 3개를 gamma로 나눈 것 |
| `M3` | M3 |
| `M3w` | M3, 2nd version |
| `M4`, `M5`, `M6` | M4, M5, M6 |

## 본문의 수치가 나오는 곳

| 본문 | 출처 |
|---|---|
| 2절 | 위의 Q1 표와 `Q1/results/`의 `.json` 파일 |
| 3절의 step 35.5, 24.2, 17.7, 19.2, 29.8, 37.7, 26.4 | Q2의 1번, `Q2/results/check_methods_w30n100.json` |
| 4절의 "인쇄된 값의 0.86배에서 1.19배" | Q2의 7번이 출력 |
| 4절의 seed마다 오차가 가장 큰 bin | Q2의 7번이 출력 |
| 4절의 나머지 수치 | 표 1과 2 |

## 확인한 것

이 저장소를 새로 받은 사본에서 Q2의 4번을 뺀 위의 모든 명령을 CPU로 실행했습니다. Q1의
결과와 점검 결과 2개는 저장된 파일과 같게 나왔고, 그림 1의 이미지도 같게 나왔으며(PDF는 만든
날짜만 다릅니다), 표 2개는 보고서의 표와 같게 나왔습니다.
학습(4번) 자체는 다시 돌리지 않았습니다. 다른 GPU나 다른 PyTorch 버전에서 같은 모델이
나오는지는 시험하지 않았습니다.
