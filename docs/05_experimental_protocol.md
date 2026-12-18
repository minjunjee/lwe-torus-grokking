# 5. 초구체적 실험 설계서 및 96시간 실행 프로토콜 (Experimental Protocol)

> **원칙**: 이 문서만 보고도 코드 구현부터 최종 표·그래프 생성까지 **단 하나의 파라미터도 임의로 추측하지 않고 그대로 재현·실행**할 수 있도록 모든 하이퍼파라미터, 시드, 명령어, 로그 스키마, 검증 가드레일을 명시합니다.
> *(현재 단계에서는 문서·설정만 작성하며, 실험 실행은 GPU 서버 준비 후 수행합니다.)*

---

## 5.1 구현할 코드 모듈 구조 (`src/`)

실제 구현 시 `src/` 아래에 아래 7개 경량 Python 모듈만 작성합니다(외부 C++/CUDA 빌드 0개):

```text
src/
├── lwe_data.py              # LWE / Synthetic-BKZ (Table 14) / Ring-LWE / ORA 증강 / 소규모 fpylll BKZ 생성기
├── cool_solvers.py          # B1~B3 (Euclidean Linear/SW/Dual-SW) + P1~P4 (Torus-Score, Forward-Peeling, Joint, Hybrid)
├── transformer_lwe.py       # 2604.03903 Sec. 3 정확 구현 (Angular Emb + Pos + CC Emb + MaxPool + r^2+1/r^2 Loss)
├── grokking_probes.py       # M1~M6 XAI 진행 척도 (Attention Mass, Grad/Pool Attr, Partial-Sum DFT, Ablation, WB vs BB)
├── run_pillar1.py           # Exp 1, Exp 2, Exp 3 실행 스크립트 (YAML config 로드 → results/pillar1/*.csv)
├── run_pillar2.py           # Exp 4, Exp 5, Exp 6, Exp 7 실행 스크립트 (YAML config 로드 → results/pillar2/*.json)
└── plot_figures.py          # 논문/보고서용 6대 핵심 Figure 자동 생성 스크립트
```

### 필수 사전 단위 테스트 (`pytest tests/test_sanity.py` — 실험 전 10분 투자로 치명적 버그 차단!)
1. **Wrapping 대칭성 테스트**: $\mathrm{wrap}_q(a \cdot s + \epsilon)$와 $\mathrm{wrap}_q((a \bmod q)\cdot s + \epsilon)$가 정확히 일치하고 범위가 $[-q/2, q/2)$인지 검증.
2. **정리 3.1–3.2 이론치 수치 일치 테스트**: $k=50, h_{\text{cool}}=15, m=200,000$ 합성 데이터에서 (i) 경험적 $\hat{c}^{\text{OLS}}$가 이론치 $\kappa_{\text{OLS}}(\gamma) = 2\sum(-1)^{r-1}e^{-r^2\gamma}$와 3% 이내 일치, (ii) $\mathrm{SNR}_{\text{VM}} / \mathrm{SNR}_{\text{Euc}}$ 실측치가 $\gamma \ge 2.5$에서 $\pi^2/6 \approx 1.645$ ($\pm 0.08$)로 수렴하는지 검증.
3. **Alg. 1 정확 재현 테스트**: 무잡음($\sigma_\epsilon = 0$), 저밀도($h_{\text{cool}} = 5$)에서 B1~B3 및 P1~P4 모두 **100% 정확 복구** 확인.
4. **트랜스포머 $h=3$ 무잡음 빠른 수렴 테스트**: $n=32, \log_2 q=12, h=3, \sigma_\epsilon=0$에서 모델이 3분 이내에 원형 결맞음 $\bar{\mathcal{C}} > 0.9$에 도달하는지 확인(각도 임베딩/손실 부호 버그 즉시 차단!).

---

## 5.2 Pillar 1 상세 실험 설계 (Exp 1 ~ Exp 3)

모든 Pillar 1 실험은 `configs/pillar1_torus_sweep.yaml`로 제어합니다.

### Exp 1: 핵심 대결 — Euclidean (`2604.03903` SOTA) vs. Torus Cool-Bit Solvers (이진 & 삼진)
- **목적 (RQ1)**: 정리 3.1–3.3 및 명제 3.4의 이론적 예측이 실제 `2604.03903` Table 5 & Table 17–18 환경에서 **복구 성공률·샘플 효율·최대 $h_{\text{cool}}$** 돌파로 이어지는지 정밀 측정.
- **정확한 파라미터 그리드**:
  - **Setting A (`2604.03903` Table 5 & 18 정확 매칭 — 핵심 전장)**:
    - $n=256, \log_2 q = 20$ ($q = 1,048,576$ 또는 소수 $q = 1,048,583$), $c = 34 \Rightarrow k = n - c = 222$
    - $\sigma_{\text{cool}} = 0.23 \cdot q/\sqrt{12}$, $\sigma_\epsilon = 0.90 \cdot q/\sqrt{12}$
    - **이진 희소 벡터 ($s \in \{0,1\}^k$)**: $h_{\text{cool}} \in \{20, 26, 32, 38, 45, 52, 60, 68\}$ *(선행 연구는 52에서 2M 0/20, 20M 14/20; 본 벤치마크는 60, 68 경계까지 측정)*
    - **삼진 희소 벡터 ($s \in \{-1,0,+1\}^k$)**: $h_{\text{cool}} \in \{20, 30, 40, 48, 56\}$
    - **샘플 수 예산 $m$**: $m \in \{250\text{K}, 500\text{K}, 1\text{M}, 2\text{M}, 4\text{M}, 10\text{M}\}$ *(20M 없이 1M–4M 구간에서 얼마나 압도하는지가 핵심! 여유 시 20M 1점 추가)*
  - **Setting B (`2604.03903` Table 17 정확 매칭 — 작은 모듈러스)**:
    - $n=256, \log_2 q = 12$ ($q = 4,093$), $c = 143 \Rightarrow k = 113$, $\sigma_{\text{cool}} = 0.30\, q/\sqrt{12}$, $\sigma_\epsilon = 0.88\, q/\sqrt{12}$
    - $h_{\text{cool}} \in \{14, 18, 23, 28, 34\}$, $m \in \{500\text{K}, 1\text{M}, 2\text{M}, 4\text{M}\}$
  - **Setting C (고밀도 랩어라운드 상전이 지도 — Phase Diagram)**:
    - $k = 128, \log_2 q = 16$, $\sigma_\epsilon = 0.80\, q/\sqrt{12}$, $\sigma_{\text{cool}} / (q/\sqrt{12}) \in \{0.15, 0.23, 0.30\}$, $h_{\text{cool}} \in \{10, 20, 30, 40, 50, 60\}$ ($\Sigma_{\text{tot}}/q \in [0.25, 0.75]$ 전 구간 커버)
- **비교 알고리즘 7종**:
  1. `B1: Euclidean-Linear`
  2. `B2: Euclidean-Stepwise`
  3. `B3: Euclidean-Dual-SW` (`2604.03903` SOTA)
  4. `P1: Torus-Score Dual-SW` (역행렬 제거, 기하학 단독 분리)
  5. `P2: Torus-Forward-Peeling` ($K_{\text{cand}}=16$, 1-Swap $\bar{R}$-Polish 포함)
  6. `P3: Joint-Torus-Opt` (Adam `lr=0.05`, 120 steps, cosine schedule, $\lambda_{\text{bin}}: 0 \to 0.05$ 후반 40스텝 어닐링)
  7. `P4: Torus-Hybrid` (`P3` 초기화 → `P2` + 1-Swap Polish)
  - *추가 아블레이션 2종*: (i) **`P2-UnknownH`** ($h_{\text{cool}}$ 미지 상태 자동 정지), (ii) **`P3-2Harmonic`** ($r=1,2$ 2차 고조파 Wrapped-Gaussian).
- **반복 시드**: 각 셀당 **20개의 독립 합성 희소 벡터** (`seed = 0..19` — `2604.03903` Table 5와 동일한 20-instance 평가 프로토콜).
- **기록 지표 (CSV 스키마)**:
  `setting, secret_type, k, log2_q, sigma_cool_ratio, sigma_e_ratio, h_cool, m, method, secret_id, exact_recovery (0/1), hamming_error, f1_score, R_bar_init, R_bar_final, snr_step0_ratio, wall_time_sec`
- **Blackwell 96GB 실행 예산**:
  - `m = 4M, k = 222` 행렬은 float32 기준 **3.55 GB VRAM** (96GB에 20배 이상 여유!).
  - 단일 셀(20 secrets × 7 methods) 소요 시간: `m <= 2M` 약 **1–2분**, `m = 10M` 약 **8–12분**.
  - **Exp 1 전체 완주 예상 시간: ~1.5–2.5시간**!
- **실행 명령어**:
  ```bash
  python -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp1_main --device cuda:0
  python -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp1_unknown_h --device cuda:0
  ```

---

### Exp 2: `ORA` 준직교 샘플 조합 증강 정량 감사 (`2604.03903` Appendix B 검증)
- **목적 (RQ2)**: 원문 Appendix B의 미분석 아이디어를 정밀 검증 — 기본 샘플 $m_0$개에서 정수 희소 직교 블록 조합($w=2$ 쌍 합/차, $w=4$ Hadamard)으로 $m_{\text{aug}} = 4 m_0$개를 만들었을 때, **분산 증가($\gamma \to w\gamma$) 손실 vs 샘플 수 증가 이득**의 정확한 분기점을 실측.
- **파라미터 그리드**:
  - Setting A($k=222, \log_2 q=20$) 및 저잡음 설정($\sigma_\epsilon \in \{0.30, 0.50, 0.70, 0.90\} \cdot q/\sqrt{12}$)
  - $m_0 \in \{250\text{K}, 500\text{K}, 1\text{M}\}$, 증강 배율 $\in \{1\times \text{(원본)}, 4\times (w=2), 4\times (w=4)\}$, 비교 기준 `4x Fresh Independent` (이상적 상한)
  - 20 secrets/cell, 비교 알고리즘: `B3 (Euclidean-Dual-SW)` vs `P2 (Torus-Forward-Peeling)` vs `P4 (Torus-Hybrid)`.
- **소요 시간**: ~30분.
- **실행 명령어**:
  ```bash
  python -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp2_ora_audit --device cuda:0
  ```

---

### Exp 3: 구조적 확장 — Ring-LWE & 소규모 실전 BKZ 교차검증
- **목적 (RQ1–RQ2 일반화)**:
  - **Exp 3A (Ring-LWE)**: $R_q = \mathbb{Z}_q[X]/(X^n + 1)$, $n \in \{128, 256\}$, $\log_2 q = 20$에서 반순환(negacyclic) 블록 축소 샘플(Cool 영역 분산 매칭 + 행 간 반순환 상관 보존)을 생성해 `B3` vs `P2/P4` 비교 (20 secrets/cell).
  - **Exp 3B (실전 소규모 BKZ 교차검증, `fpylll` 가용 시)**: $n = 64, 96$, $\log_2 q = 14\text{–}16$, $\sigma_0 = 3.0$에서 실제 `fpylll` BKZ($\beta = 20$)로 축소된 $(RA, Rb)$ 샘플($m = 50\text{K}\text{–}200\text{K}$)을 만들어 합성 데이터 결과와 **완벽히 일관된 Torus 우위**가 실제 BKZ에서도 나타나는지 교차검증(10 secrets).
- **소요 시간**: Exp 3A ~25분, Exp 3B (CPU 멀티프로세싱 16–32코어) ~1–2시간.
- **실행 명령어**:
  ```bash
  python -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp3_ring_lwe --device cuda:0
  python -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp3_real_bkz --workers 16
  ```

---

## 5.3 Pillar 2 상세 실험 설계 (Exp 4 ~ Exp 7 — Grokking XAI & 화이트박스 어트리뷰션)

모든 Pillar 2 실험은 `configs/pillar2_grokking_xai.yaml`로 제어합니다.

### Exp 4: 핵심 Grokking 현미경 — 비축소 합성 LWE ($n=64, \log_2 q=20$, `2604.03903` Sec. 4 Table 2 정밀 해부)
- **목적 (RQ3)**: `2604.03903` Sec. 4가 *"the cleanest possible setting, no side effects due to BKZ"* 로 지정한 정확히 동일한 세팅에서, **반복률 $R$이 Grokking 3단계(원점 평형 → Support 어텐션/맥스풀링 응집 → 푸리에 회로 형성)를 어떻게 촉발하는지** 고해상도로 해부합니다.
- **정확한 파라미터 그리드**:
  - $n = 64$, $\log_2 q = 20$ ($q = 1,048,583$), $c = 64$ (전체 비축소), $\sigma_\epsilon \in \{0.0\text{ (무잡음)}, 3.0\text{ (표준 가우시안 잡음)}\}$
  - 해밍 무게: $h \in \{3, 4, 5\}$ (이진 희소 벡터; 각 $(h, R)$당 **3개 독립 벡터 × 2개 초기화 시드 = 6 runs**)
  - **총 학습 스텝 예산 고정 비교 (Charton–Kempe / `2604.03903` 핵심 대조!)**:
    - 총 학습 관측 샘플 수 $D_{\text{total}} = 20\text{M}$ 고정 (batch size 1,024 → 총 19,531 스텝, Blackwell 96GB에서 1 run당 **~2–4분**!!):
    - **반복률 스위프**: $R \in \{1\text{ (20M 고유)}, 4\text{ (5M×4)}, 10\text{ (2M×10)}, 20\text{ (1M×20)}, 50\text{ (400K×50)}\}$
    - *(추가로 $h=4, 5$의 초고반복 과적합 경계 확인을 위해 $R=100$ [200K×100] 1점 추가 — 과도한 반복이 순수 암기로 붕괴하는 역-U자 상전이 확인!)*
  - **모델 아키텍처**: 4-layer Encoder Transformer, $d = 256$, $n_{\text{heads}} = 4$, `ffn_dim = 1024`, GELU, `dropout = 0.0`, AdamW (`lr = 3e-4`, `weight_decay = 1e-2` vs `0.0` 아블레이션!), `alpha = beta = 0.1`, `bf16` autocast 또는 순수 `fp32` (Blackwell FP32 125 TFLOPS이므로 **수치 오차 없는 순수 FP32 권장!**).
- **체크포인트 & XAI 프로브 로깅 주기**:
  - 매 **500 스텝**(총 40개 타임스텝)마다 고정 검증셋($N_{\text{val}} = 4,096$) 및 고정 학습 부분셋($N_{\text{tr}} = 4,096$)에서 **M1–M6 전체 측정**:
    - `train_loss`, `val_loss`, `train_coherence`, `val_coherence`, `mean_radius_r` (M1)
    - 레이어별·헤드별 `support_attn_mass`, `enrichment_ratio`, `attn_entropy` (M2)
    - 좌표별 `grad_attr`, `maxpool_freq`, `support_rank_auc_wb`, `support_rank_auc_bb` (M3, M6)
    - 부분집합 크기 $|S'| \in \{1, 2, \dots, h\}$별 레이어 1–4 잔차 스트림의 1D DFT $k=1,2,3$ 고조파 에너지 (M4)
    - 최종 체크포인트 및 전이 직후 체크포인트에서 **Restricted Loss / Excluded Loss / Head Ablation** 수행 (M5).
- **소요 시간**: 약 36–54 runs × 3–5분 = **~2.5–4시간** (Blackwell 96GB에서 2–4개 run 병렬 실행 시 **~1.5시간**!).
- **실행 명령어**:
  ```bash
  python -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_unreduced_grokking --device cuda:0
  ```

---

### Exp 5: `2604.03903` 2대 미스터리 정밀 해부 — 모델 스케일 정체(Fig. 1) & Cool-bit 간섭 역설(p. 5)
- **Exp 5A (Mystery 2 — 모델 스케일 정체 해부)**:
  - 고정 조건: $n=64, h=4, D_{\text{total}}=20\text{M}$, 두 체제 대조: **$R=1$ (비반복)** vs **$R=20$ (반복)**.
  - 모델 크기 3종: `Small` ($L=2, d=128$, ~0.4M params), `Base` ($L=4, d=256$, ~3.2M params), `Large` ($L=8, d=512$, ~25.5M params).
  - 측정: 초기 5,000 스텝의 **미니배치 그래디언트 SNR** ($\|\mathbb{E}[g]\|_2 / \sqrt{\mathrm{Var}(g)}$), Support 어텐션 응집 속도, 최종 `val_coherence` 비교 → *"왜 $R=1$에서는 Large 모델이 오히려 그래디언트 잡음 분산만 키우고, $R=20$에서는 유한 샘플 상관으로 대칭 깨짐이 일어나는가"* 실증!
- **Exp 5B (Mystery 3 — Cool-bit 간섭 역설 해부)**:
  - 합성 BKZ 축소 LWE ($n=128, \log_2 q = 20$, $c=32$ cruel, $k=96$ cool, $\sigma_{\text{cool}} = 0.23\, q/\sqrt{12}$, $\sigma_\epsilon = 0.80\, q/\sqrt{12}$), Cruel 활성 비트 고정 $h_{\text{cruel}} = 4$.
  - **Cool 활성 비트 수 스위프**: $h_{\text{cool}} \in \{0, 10, 20, 30, 40\}$ (즉, 유효 원형 결맞음 $e^{-\gamma}$를 인위적으로 통제!) + `Cool/Cruel Emb3` ON vs OFF 아블레이션.
  - 측정: $h_{\text{cool}}$ 증가(유효 원형 결맞음 감소)에 따라 **Phase 2 Cruel-Support 어텐션 응집 스텝 $t_{\text{attn}}$** 과 **Grokking 스텝 $t_{\text{grok}}$** 가 정확히 $\propto e^{+2\gamma}$에 비례해 지연되는지 검증!
- **소요 시간**: Exp 5A (~1.5시간) + Exp 5B (~2시간) = **~3.5시간**.
- **실행 명령어**:
  ```bash
  python -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp5_mysteries --device cuda:0
  ```

---

### Exp 6: XAI 어트리뷰션 충실도 — 화이트박스 어트리뷰션 랭커 vs. 블랙박스 섭동 스코어러 (RQ4)
- **목적**: `Exp 4`와 `Exp 5B`에서 저장된 **모든 학습 체크포인트(에포크별)** 에 대해:
  1. `2604.03903` 표준 **블랙박스 섭동 스코어러** $g_{\text{BB}}(j) = \mathbb{E}_{a \in D_{\text{val}}'}[\|T(a) - T(a + \frac{q}{2}e_j)\|_2]$ ($N_{\text{probe}} = 1,000$, 총 $1000 \times c$ 순전파).
  2. **제안 화이트박스 XAI 어트리뷰션 스코어러** 4종 (단 1회 배치 순전파+역전파, $N_{\text{probe}} = 1,000$):
     - `WB-Grad`: 입력 각도 그래디언트 노름 $I_{\text{grad}}(j)$
     - `WB-Attn`: 레이어 평균 키-어텐션 유입량 $\sum_\ell \bar{P}^{(\ell)}_{:, j}$
     - `WB-Pool`: Max-Pooling 선택 빈도 $I_{\text{pool}}(j)$
     - `WB-Combined`: 위 3종의 z-score 합산
  3. **평가 지표**: (i) Cruel 활성 좌표 Top-$k$ Recall & AUC-ROC 곡선(스텝 $t$의 함수), (ii) `2604.03903` Sec. 7과 동일한 **조합 열거 순위 $A$**(랭킹 기반 후보 조합 열거에서 참 $S_{\text{cruel}}$이 등장하는 순위), (iii) **최초 식별 스텝 $t_{\text{identify}}$ ($A \le 15,000$ 최초 달성 시점)**, (iv) **스코어링 벽시계 시간(속도 배수)**.
- **소요 시간**: 체크포인트 사후 평가이므로 **~30분**.
- **실행 명령어**:
  ```bash
  python -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp6_wb_vs_bb --device cuda:0
  ```

---

### Exp 7: 종단간(End-to-End) 통합 벤치마크 비교 (`n=128/256`, 합성 Cruel + Cool 추정 마진 평가)
- **목적**: 두 축(Pillar 1 + Pillar 2)을 결합해, **`2604.03903` 기준 파이프라인(BB Perturbation Scorer + Euclidean Dual-SW)** vs. **제안 통합 파이프라인(WB XAI Attribution + Torus-Hybrid Estimator)** 의 합성 벤치마크 정확 추정률·필요 에포크·필요 Cool 샘플 수·총 계산 시간을 직접 대조.
- **설정**: 합성 BKZ 축소 LWE $n=128, \log_2 q = 20$ ($c=24, k=104, h_{\text{cruel}}=4, h_{\text{cool}} \in \{25, 35\}$, 10개 합성 벡터) + $n=256, \log_2 q = 20$ 대표 케이스 3개 합성 벡터.
- **소요 시간**: ~2–3시간.
- **실행 명령어**:
  ```bash
  python -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp7_end_to_end --device cuda:0
  ```

---

## 5.4 96시간 (Day 1 ~ Day 4) 시간 단위 실행 타임라인 & 가드레일

| 일차 | 시간 블록 | 실행 작업 | 완료 체크포인트 (필수 산출물) |
| :--- | :--- | :--- | :--- |
| **Day 1** | **0–4h** | GPU 서버 환경 세팅(`uv sync`), `lwe_data.py` & `cool_solvers.py` 구현 + 단위 테스트(`pytest`) 4종 통과 | 정리 3.2 $\pi^2/6$ SNR 수치 일치 & 무잡음 100% 복구 확인 |
| | **4–10h** | **Exp 1 (핵심 대결: Setting A/B/C, 이진+삼진)** 실행 및 결과 검증 | `results/pillar1/exp1_*.csv` 완성 — **Day 1에 Pillar 1 핵심 승부표 확보!** |
| | **10–14h** | **Exp 2 (`ORA` 증강 감사) + Exp 3A (Ring-LWE)** 실행 (+ 가능 시 Exp 3B 실전 BKZ 백그라운드 실행) | `results/pillar1/exp2_*.csv`, `exp3_*.csv` 완성 |
| **Day 2** | **14–20h** | `transformer_lwe.py` & `grokking_probes.py` 구현 + $h=3$ 무잡음 3분 수렴 단위 테스트 통과 | 각도 임베딩/원점 반경 $r^*=0.549$/푸리에 프로브 버그 0 확인 |
| | **20–28h** | **Exp 4 (비축소 LWE $n=64, h=3,4,5$, 반복률 $R=1..100$ Grokking 현미경)** 실행 | `results/pillar2/exp4_*.json` 완성 — **Day 2에 Pillar 2 핵심 Grokking 궤적 확보!** |
| | **28–34h** | **Exp 5A (모델 스케일 정체) + Exp 5B (Cool-bit 간섭 역설)** 실행 | 3대 미스터리 정량 데이터 완성 |
| **Day 3** | **34–38h** | **Exp 6 (화이트박스 XAI 어트리뷰션 vs. 블랙박스 섭동 스코어러)** 실행 및 속도·조기식별 비교 | `results/pillar2/exp6_*.csv` 완성 |
| | **38–44h** | **Exp 7 (종단간 통합 파이프라인 데모)** 실행 + 부족한 시드/경계값 보강 실험 | 전체 핵심 표·곡선 데이터 100% 동결 |
| | **44–54h** | `plot_figures.py`로 **논문급 6대 Figure** 제작 + [docs/06_result_interpretation.md](06_result_interpretation.md) 기준 이상치/반전 교차 검증 | 6대 Figure (`fig1`~`fig6`) + LaTeX 결과표 자동 생성 |
| **Day 4** | **54–84h** | 최종 보고서/논문 초고 작성(Abstract, Intro, Theory, Method, Experiments, Discussion) + 코드·시드 재현성 점검 | 완성 원고 + 재현 가능 Git 태그(`v1.0-submission`) |
| | **84–96h** | 버퍼 타임 (12시간): 추가 아블레이션, 수식/표 교정, 최종 검수 | 최종 제출 완료 |

### 실전 실패 방지 5대 가드레일 (Guardrails)
1. **수치 정밀도 가드레일 (Pillar 1)**: `q = 2^20` 이상에서 각도 `2 * pi * b / q`를 `float32`로 직접 계산하면 큰 정수에서 위상 정밀도 손실이 생길 수 있으므로, **반드시 `b`를 먼저 $[-q/2, q/2)$로 중심화한 뒤 `float64`에서 `(2*pi/q) * b`를 계산하고 `float32`로 캐스팅**합니다!
2. **메모리 OOM 가드레일**: `m = 10M, k = 222`에서 중간 행렬 `cos(theta - phi)`를 한 번에 만들면 `10M × 16 × 4B = 640MB`뿐이지만, 전체 $k=222$에 대해 한꺼번에 `cos`를 취하면 9GB를 씁니다. 따라서 **스크리닝은 항상 행렬-벡터 곱 `A.T @ sin(theta)` ($O(mk)$, 추가 메모리 0)** 로 하고, `cos` 검증은 상위 $K_{\text{cand}}=16$개 열에 대해서만 청크 처리합니다.
3. **트랜스포머 발산/원점 고착 가드레일 (Pillar 2)**: 만약 $h=4, R=20$에서 20M 스텝 동안 $\bar{r}(t)$가 계속 `0.549`에만 머문다면, 즉시 (i) `lr`을 `1e-4`와 `5e-4`로, (ii) `weight_decay`를 `0.0`과 `1e-2`로, (iii) `batch_size`를 `256`과 `1024`로 30분짜리 미니 그리드를 돌려 Grokking 임계점을 먼저 확인합니다. (`2604.03903` 원문 기본값: `batch_size=256`, `Adam`, `alpha=beta=0.1`!)
4. **모듈러 $q$ 소수 vs 2의 거듭제곱 주의**: `q = 2^20`처럼 짝수이면 `q/2`가 정확히 정수여서 블랙박스 섭동 $a + \frac{q}{2}e_j$가 정확히 $\pi$ 회전이 됩니다. 소수 $q$를 쓸 때는 $\lfloor q/2 \rfloor$를 사용하고 일관되게 기록합니다.
5. **체크포인트 용량 가드레일**: 모든 스텝의 전체 모델 가중치 저장 대신, **XAI 스칼라/행렬 통계 JSON은 매 500스텝 저장**, 전체 가중치 `.pt`는 **주요 5개 스냅샷(초기 · 반경 이탈 직전 · Grokking 중간 · 수렴 직후 · 최종)** 만 저장해 디스크 폭발을 방지합니다.
