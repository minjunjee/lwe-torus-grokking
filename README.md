# LWE Torus Regression & Repetition Grokking XAI

> **Torus-Geometry Sparse Linear Estimation and Mechanistic Grokking Analysis of Data Repetition in Sparse-Secret LWE Benchmarks**
>
> Reference literature: Alfarano, Saxena, Wenger, Charton, & Lauter (Meta FAIR / Duke, April 2026), `arXiv:2604.03903` (benchmarking hardness margins of sparse-secret LWE variants using transformers and stepwise regression).

> **Academic & Defensive Research Scope:**
> This repository is strictly a **pure academic & defensive post-quantum cryptography (PQC) hardness-evaluation and ML interpretability study**. All experiments operate exclusively on **synthetic, reduced-scale mathematical benchmarks ($n \in \{32, 64, 128, 256\}$, sparse toy vectors)** — far below production NIST ML-KEM / ML-DSA / FHE deployment parameters. No real systems, software implementations, network traffic, or production keys are targeted. Following the defensive standardization motivation of `arXiv:2604.03903` (Section 8), the sole goal is to rigorously characterize mathematical hardness boundaries of sparse-secret LWE variants (informing safe parameter selection in FHE and PQC) and to advance mechanistic interpretability of modular-arithmetic transformers (extending Nanda et al. ICLR 2023 and Zhong et al. NeurIPS 2023).

---

## 1. 프로젝트 한눈에 보기 (Two-Pillar Academic Research Architecture)

본 프로젝트는 포스트양자 암호(PQC) 및 동형암호(FHE)의 기반 난제인 **희소 비밀벡터 LWE(Sparse-Secret Learning With Errors)** 의 안전성 마진 평가 연구(`arXiv:2604.03903`)가 남긴 **두 개의 독립적이고 상호보완적인 수학적·해석적 연구 공백**을 다룹니다.

| 축 (Pillar) | 연구 대상 | 선행 문헌(`2604.03903`)의 핵심 공백 | 본 연구의 핵심 학술 기여 |
| :--- | :--- | :--- | :--- |
| **Pillar 1 (방향통계 · 격자 안전성 마진 분석)** | **원환면($\mathbb{T}=\mathbb{R}/q\mathbb{Z}$) 위 희소 선형 추정 & `ORA`/Ring-LWE 벤치마킹** | Alg. 1이 $\bmod q$ 나머지에 **유클리드 $L_2$ 회귀**를 써 랩어라운드 오차 발생(Sec. 5 p. 6 시인) + 0좌표만 제거하는 후진 소거라 분산이 안 줄음 + App. B `ORA` 증강 및 Ring-LWE 미분석 | ① Stein 보조정리·톱니바퀴 푸리에 급수 기반 **$\frac{\pi^2}{6} \approx 1.645\times$ SNR 우위 정리 증명**<br>② **원환면($\mathbb{T}=\mathbb{R}/q\mathbb{Z}$) Von Mises 점수 / Forward-Peeling / Joint Torus Optimization** 제안<br>③ **`ORA` 준직교 증강 상전이 경계 & Ring-LWE 안전성 마진** 체계적 검증 |
| **Pillar 2 (기계적 해석가능성 · XAI)** | **데이터 반복($R$)에 의한 모듈러 연산 트랜스포머 Grokking 회로 규명** | 데이터 반복 $R=1\to 50$이 경험적 스케일링 지수를 `0.70 → 1.95`로 급등시키는데(Table 13) 모델 크기 $N$ 증가는 무효(Fig. 1), $n=512$가 $n=256$보다 적은 샘플로 수렴(p. 5) — **내부 회로 원인 규명 전무** | ① LWE 모듈러 회귀 트랜스포머 학습 궤적에 **Grokking 진행 척도(원점반경·Support Attention 집중도·푸리에 고조파·회로 절제)** 최초 적용<br>② **3대 경험적 미스터리(반복 멱법칙·스케일 정체·Cool 잡음 간섭)** 의 기계적 원인 규명<br>③ **화이트박스 어트리뷰션(Attention·Gradient·MaxPool) 지지집합 식별 효율** 정량 비교 |

> **왜 "독립 투-필러(Two-Pillar)"인가?**
> 두 축은 서로 독립적으로 학술적 가치를 지닙니다. Pillar 1은 원형/방향통계학(Directional Statistics)과 방어적 PQC 파라미터 마진 분석 기여로 단독 성립하고, Pillar 2는 딥러닝 기계적 해석가능성(Mechanistic Interpretability) 기여로 단독 성립합니다. 두 축이 결합되면 **"이론 증명 + 원환면 추정 알고리즘 + 기계적 Grokking 해석 + 방어적 파라미터 권고"** 의 완결된 학술 논문이 됩니다.

---

## 2. 레포지토리 구조

```text
lwe-torus-grokking/
├── AGENTS.md                          # AI 세션 진입 계약서 (학술/방어 범위, 현재 상태, 10대 규칙, 실행 순서)
├── CLAUDE.md                          # Claude Code용 AGENTS.md 포인터
├── RESEARCH_LOG.md                    # 세션 간 실험 결과·의사결정 누적 기록장
├── README.md                          # 프로젝트 개요, 학술 범위, Blackwell 환경 셋업
├── pyproject.toml                     # uv / pip 의존성 정의
├── .gitignore                         # 캐시, 체크포인트, 대용량 실험 로그 제외
├── docs/
│   ├── 01_research_background.md      # 1. 연구 배경, 방어적 PQC 마진 평가 의의, 연구 질문(RQ1~RQ4)
│   ├── 02_prior_work_survey.md        # 2. 선행연구 정밀 조사 (LWE ML 벤치마크 계보 + Grokking/MI + 원형통계)
│   ├── 03_theoretical_background.md   # 3. 이론적 배경 및 수학 증명 (Sawtooth Fourier, π²/6 SNR 정리 등)
│   ├── 04_ideas_and_methodology.md    # 4. 핵심 아이디어 5선 및 전체 알고리즘 의사코드
│   ├── 05_experimental_protocol.md    # 5. 초구체적 실험 설계서 (Exp 1~7, 그리드, CLI, 96시간 타임라인)
│   ├── 06_result_interpretation.md    # 6. 실험 결과별 상세 해석 매트릭스 및 예외 대응 가이드
│   └── 07_implementation_spec.md      # 7. 무모호성 구현 계약서 (원문 Alg.1 전문, 커스텀 Transformer, 단위테스트 기준)
├── configs/
│   ├── pillar1_torus_sweep.yaml       # Pillar 1 전체 하이퍼파라미터 및 실험 그리드
│   └── pillar2_grokking_xai.yaml      # Pillar 2 트랜스포머 학습 + XAI 프로브 전체 설정
├── src/                               # (구현 예정) 실험 코드 디렉터리
├── tests/                             # (구현 예정) 사전 단위 테스트 디렉터리
└── results/                           # (실행 시 생성) 요약 CSV/JSON 및 Figure 디렉터리
```

---

## 3. 문서 읽는 순서

- **AI 에이전트(콜드 스타트 세션)**: **`AGENTS.md` → `docs/07_implementation_spec.md` → `docs/05_experimental_protocol.md` → `docs/06_result_interpretation.md`** 순서로 읽고 구현 착수.
- **연구자(사람)**:
  1. [docs/01_research_background.md](docs/01_research_background.md) — 연구 배경 및 RQ1–RQ4
  2. [docs/02_prior_work_survey.md](docs/02_prior_work_survey.md) — 선행연구 계보 및 공백 대조표
  3. [docs/03_theoretical_background.md](docs/03_theoretical_background.md) — 수학적 정리 및 증명
  4. [docs/04_ideas_and_methodology.md](docs/04_ideas_and_methodology.md) — 핵심 아이디어 5선 및 알고리즘
  5. [docs/05_experimental_protocol.md](docs/05_experimental_protocol.md) — Exp 1–7 프로토콜 및 96시간 일정
  6. [docs/06_result_interpretation.md](docs/06_result_interpretation.md) — 결과 케이스별 해석 및 프레이밍
  7. [docs/07_implementation_spec.md](docs/07_implementation_spec.md) — 코드 구현 세부 계약서 및 단위 테스트 기준

---

## 4. GPU 서버 (RTX PRO 6000 Blackwell 등) 환경 셋업

> **주의**: 현재 단계(`Phase 0`)에서는 문서·설정·구현 사양서만 완비되었으며 실험은 아직 실행하지 않았습니다.

```bash
git clone git@github.com:minjunjee/lwe-torus-grokking.git
cd lwe-torus-grokking

# 1. 가상환경 생성 및 기본 의존성 설치
uv venv --python 3.11
source .venv/bin/activate

# 2. RTX PRO 6000 Blackwell (sm_120) 전용 CUDA 12.8+ PyTorch 설치
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
# (Ampere/Ada 등 기존 GPU는 일반 `uv sync` 또는 cu124 휠 사용 가능)

# 3. 나머지 패키지 설치
uv pip install numpy scipy matplotlib seaborn pyyaml tqdm pandas pytest ruff

# 4. GPU 커널 정상 작동 확인 (no kernel image 오류 체크)
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); x=torch.randn(1024,1024,device='cuda'); print('matmul OK:', (x@x).norm().item())"
```
