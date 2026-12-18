# LWE Torus Regression & Repetition Grokking XAI

> **Torus-Geometry Cool-Bit Recovery and Mechanistic Grokking Analysis of Data Repetition in ML Attacks on LWE**
>
> Baseline anchor: Alfarano, Saxena, Wenger, Charton, & Lauter (Meta FAIR / Duke, April 2026), *"Improving ML Attacks on LWE with Data Repetition and Stepwise Regression"* (`arXiv:2604.03903`).

---

## 1. 프로젝트 한눈에 보기 (Two-Pillar Research Architecture)

본 프로젝트는 포스트양자 암호(PQC) 격자 문제인 **LWE(Learning With Errors)** 에 대한 머신러닝 공격의 최신 최전선(`arXiv:2604.03903`)이 남긴 **두 개의 독립적이고 상호보완적인 핵심 빈틈**을 동시에 해결하는 연구입니다.

| 축 (Pillar) | 공략 대상 | 선행 연구(`2604.03903`)의 핵심 빈틈 | 본 연구의 핵심 기여 |
| :--- | :--- | :--- | :--- |
| **Pillar 1 (알고리즘 암호해독)** | **Cool-bit 비밀키 복구 & 데이터 증강** | Alg. 1이 $\bmod q$ 나머지에 **유클리드 $L_2$ 회귀**를 써 랩어라운드 오차 발생(Sec. 5 p. 6 시인) + 0비트만 제거하는 후진 소거라 분산이 안 줄음 + App. B `ORA` 증강 및 Ring-LWE 미분석 | ① Stein 보조정리·톱니바퀴 푸리에 급수 기반 **$\frac{\pi^2}{6} \approx 1.645\times$ SNR 우위 정리 증명**<br>② **원환면($\mathbb{T}=\mathbb{R}/q\mathbb{Z}$) 복소·Von Mises 회귀 / Forward-Peeling / Joint Torus Optimization** 제안<br>③ **`ORA` 준직교 증강 & Ring-LWE** 체계적 검증 |
| **Pillar 2 (기계적 해석가능성 XAI)** | **Cruel-bit 학습 & 데이터 반복($R$) Grokking** | 데이터 반복 $R=1\to 50$이 멱법칙 지수를 `0.70 → 1.95`로 급등시키는데(Table 13) 모델 크기 $N$ 증가는 무효(Fig. 1), $n=512$가 $n=256$보다 적은 샘플로 풀림(p. 5) — **내부 회로 원인 규명 전무** | ① LWE 트랜스포머의 반복 학습 궤적에 **Grokking 진행 척도(원점반경·Support Attention 집중도·푸리에 고조파·회로 절제)** 최초 적용<br>② **3대 미스터리(반복 멱법칙·스케일 정체·Cool 간섭)** 의 기계적 원인 규명<br>③ **화이트박스 XAI 어트리뷰션 기반 조기 비밀키 구별자**로 공격 루프 피드백 |

> **왜 "독립 투-필러(Two-Pillar)"인가?**
> 두 다리는 서로 독립적으로 성립합니다. Pillar 1은 순수 통계·암호해독 알고리즘 기여로 단독 성립하고, Pillar 2는 딥러닝·XAI(Mechanistic Interpretability) 기여로 단독 성립합니다. 어느 한 실험에서 예상 밖의 변수가 생겨도 연구 전체가 무너지지 않으며, 두 축이 모두 성공하면 **"이론 증명 + 알고리즘 성능 개선 + 기계적 XAI 해석 + XAI 기반 공격 가속"** 의 완결된 학회 논문이 됩니다.

---

## 2. 레포지토리 구조

```text
lwe-torus-grokking/
├── README.md                          # 프로젝트 개요, 구조, 환경 셋업, GitHub 푸시 가이드
├── pyproject.toml                     # uv / pip 의존성 정의 (Blackwell Pro 6000 / CUDA 12.8+ 호환)
├── .gitignore                         # 캐시, 체크포인트, 대용량 실험 로그 제외
├── docs/
│   ├── 01_research_background.md      # 1. 연구 배경, 문제의식, 연구 질문(RQ1~RQ4), 4일 전략
│   ├── 02_prior_work_survey.md        # 2. 선행연구 정밀 조사 (SALSA계보 + Grokking/MI + Circular Stats)
│   ├── 03_theoretical_background.md   # 3. 이론적 배경 및 수학 증명 (Sawtooth Fourier, π²/6 SNR 정리 등)
│   ├── 04_ideas_and_methodology.md    # 4. 핵심 아이디어 5선 및 전체 알고리즘 의사코드
│   ├── 05_experimental_protocol.md    # 5. 초구체적 실험 설계서 (Exp 1~7, 그리드, CLI, 96시간 타임라인)
│   └── 06_result_interpretation.md    # 6. 실험 결과별 상세 해석 매트릭스 및 반전/예외 대응 가이드
├── configs/
│   ├── pillar1_torus_sweep.yaml       # Pillar 1 전체 하이퍼파라미터 및 실험 그리드
│   └── pillar2_grokking_xai.yaml      # Pillar 2 트랜스포머 학습 + XAI 프로브 전체 설정
├── src/                               # (구현 예정) 실험 코드 디렉터리
└── results/                           # (실행 시 생성) CSV/JSON/Figure 출력 디렉터리
```

---

## 3. 문서 읽는 순서

1. **[docs/01_research_background.md](docs/01_research_background.md)** — 왜 지금 이 문제를 푸는지, 핵심 연구 질문(RQ1–RQ4)과 프로젝트 범위
2. **[docs/02_prior_work_survey.md](docs/02_prior_work_survey.md)** — SALSA → PICANTE → VERDE → FRESCA → Cool & Cruel → `2604.03903` 계보와 Grokking/MI·원형통계 선행연구의 정확한 빈틈
3. **[docs/03_theoretical_background.md](docs/03_theoretical_background.md)** — 유클리드 $L_2$ 붕괴 정리, 원환면 $\frac{\pi^2}{6}$ SNR 우위 증명, Forward-Peeling 지수 분산 붕괴, Angular Embedding 원점 붕괴 및 푸리에 회로 이론
4. **[docs/04_ideas_and_methodology.md](docs/04_ideas_and_methodology.md)** — 제안 알고리즘 4종(Torus-Score, Torus-Forward-Peeling, Joint Torus Opt, Hybrid) + `ORA`/Ring-LWE + MI 진행 척도 6종 및 White-Box XAI 구별자
5. **[docs/05_experimental_protocol.md](docs/05_experimental_protocol.md)** — **실험 1~7의 모든 파라미터·시드·명령어·예상 VRAM/소요시간·Day 1~4 시간표·디버깅 가드레일**
6. **[docs/06_result_interpretation.md](docs/06_result_interpretation.md)** — 모든 실험 결과 케이스(이상적 성공 / 부분 성공 / 역설적 결과 / 실패)별 수학적 해석과 즉시 실행할 진단 프로토콜

---

## 4. 원격 GitHub 레포지토리 연결 방법 (초기 1회)

현재 로컬 Git 레포지토리(`main` 브랜치)는 이미 초기화 및 초기 커밋되어 있습니다. GitHub 웹에서 빈 레포지토리(예: `lwe-torus-grokking`, README/gitignore 체크 해제)를 만든 뒤 아래 3줄을 실행하세요:

```bash
cd /home/ddddewang/Desktop/lwe-torus-grokking
git remote add origin git@github.com:minjunjee/lwe-torus-grokking.git
git push -u origin main
```

---

## 5. GPU 서버(RTX PRO 6000 Blackwell 등) 환경 셋업 (실험 착수 시)

> **주의**: 현재 단계에서는 문서·설정만 작성되었으며 실험은 아직 실행하지 않았습니다.

```bash
git clone git@github.com:minjunjee/lwe-torus-grokking.git
cd lwe-torus-grokking
uv sync
# CUDA 12.8+ (Blackwell sm_120 지원 PyTorch nightly/cu128) 확인:
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
