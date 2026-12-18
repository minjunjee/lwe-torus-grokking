# 1. 연구 배경 및 문제의식 (Research Background & Motivation)

## 1.1 포스트양자 암호(PQC)와 희소/소형 비밀키 LWE의 보안 논쟁

양자 컴퓨터의 Shor 알고리즘이 RSA와 ECC를 다항 시간에 해독함에 따라, 전 세계 암호 표준은 격자(Lattice) 기반 난제인 **LWE(Learning With Errors)** 중심으로 재편되고 있습니다. NIST 표준인 ML-KEM(Kyber), ML-DSA(Dilithium)뿐 아니라, 동형암호(FHE: CKKS, BFV, BGV, TFHE) 실무 구현에서는 연산 효율과 부트스트래핑 잡음 한계를 개선하기 위해 균일 비밀키 대신 **이진($s \in \{0, 1\}^n$)·삼진($s \in \{-1, 0, +1\}^n$) 희소(sparse) 비밀키**를 폭넓게 사용합니다.

이러한 희소·소형 비밀키 LWE의 구체적 안전성을 평가하기 위해, Meta FAIR와 학계는 2022년 **SALSA**를 시작으로 **PICANTE(CCS 2023) → VERDE(NeurIPS 2023) → FRESCA(2024) → Cool & Cruel(AFRICACRYPT 2024) → Benchmarking(IEEE S&P 2025)** 에 이르는 **머신러닝(트랜스포머) 기반 격자 암호해독** 패러다임을 구축해 왔습니다.

이 공격 패러다임의 핵심 구조는 **2단계 파이프라인**입니다:
1. **전처리 (BKZ 기저 축소)**: 도청한 $4n$개의 LWE 쌍 $(A, b = As + \epsilon \bmod q)$에서 부분행렬을 추출해 BKZ 2.0/flatter로 격자 축소를 수행합니다. 그 결과 변환된 벡터 $RA$의 앞쪽 $c$개 좌표는 여전히 균일 분포에 가까운 **Cruel 영역**, 뒤쪽 $n-c$개 좌표는 분산이 크게 줄어든 **Cool 영역**으로 분화됩니다.
2. **2단계 비밀키 복구 (ML + 통계 회귀)**:
   - **Stage A (Cruel-bit 복구)**: 각도 임베딩(angular embedding)을 갖춘 인코더 트랜스포머를 $(RA, Rb)$로 학습시켜, 모델 출력 민감도(perturbation distinguisher)로 $c$개의 cruel 비트를 후보 순위화합니다.
   - **Stage B (Cool-bit 복구)**: cruel 비트가 맞춰지면 그 기여를 뺀 잔차 $b_{\text{cool}} = (b - a_{\text{cruel}} \cdot s_{\text{cruel}}) \bmod q$에서 나머지 $n-c$개의 cool 비트를 선형/단계적 회귀로 복구합니다.

---

## 1.2 2026년 4월 최신 돌파구 (`arXiv:2604.03903`)와 남아 있는 결정적 빈틈

2025년까지의 모든 ML-LWE 공격은 **"최대 3개의 cruel 비트"** 벽에 막혀 있었습니다. 그런데 2026년 4월 **Alfarano, Saxena, Wenger, Charton, Lauter (`arXiv:2604.03903`)** 는 (i) 대규모 데이터셋과 **동일 샘플 반복 학습($R=1 \to 50$)**, (ii) **Cool/Cruel 이진 위치 임베딩**, (iii) **이중 단계적 회귀(Dual Stepwise Regression)** 를 도입해 이 한계를 **7–8개의 cruel 비트**($n=256, \log_2 q=20$에서 $h=70$; $n=512, \log_2 q=41$에서 $h=75$)까지 돌파했습니다.

그러나 `2604.03903` 논문 전문을 정밀 분석한 결과, 이 연구는 **두 축에서 중대하고 명백한 이론적·알고리즘적·해석적 빈틈**을 그대로 남겨 두었습니다:

### 빈틈 축 1 — Cool-bit 복구의 기하학적 불일치 (Euclidean $L_2$ vs. Torus $\mathbb{T} = \mathbb{R}/q\mathbb{Z}$)
- `2604.03903`의 핵심 알고리즘인 Dual Stepwise Regression(Algorithm 1)은 $\bmod q$ 위에서 정의된 모듈러 잔차 $b_{\text{cool}} \in [-q/2, q/2)$에 대해 **표준 실수 유클리드 최소제곱법($\arg\min_c \|y - Xc\|_2^2$)** 을 적용합니다.
- 저자들 스스로 Section 5(6쪽)에서 *"linear regression ignores the fact that the dot product is computed modulo $q$. As a result, it underestimates the contributions of non-zero bits in the secret (which can 'wrap' to zero when their sum exceeds $q$)"* 라고 치명적 결함을 시인했습니다.
- 나아가 Algorithm 1은 희소 비밀키에서 초반 150~200단계 동안 **0비트($s_j=0$)만 하나씩 제거**하므로, $b_{\text{primal}} = a_{\text{cool}} \cdot s_{\text{cool}} + \epsilon \bmod q$의 랩어라운드 분산 $\Sigma_{\text{tot}}^2 = h_{\text{cool}}\sigma_{\text{cool}}^2 + \sigma_\epsilon^2$이 **전혀 감소하지 않은 채** 막대한 샘플 수($2\text{M}\text{–}20\text{M}$)를 소모합니다.
- 또한 저자들은 BKZ 전처리에 **4,040만 CPU 시간**을 소비하면서도, Appendix B에 제시한 **준직교 블록 행렬 증강(`ORA, ORb`)** 을 전혀 분석하지 않았으며, 실제 PQC 표준에 쓰이는 **Ring-LWE** 구조도 검증하지 않았습니다.

### 빈틈 축 2 — 데이터 반복($R$) Grokking과 3대 경험적 미스터리의 블랙박스 상태
- `2604.03903`은 트랜스포머가 왜 반복 학습($R$)으로 3-cruel-bit 장벽을 넘는지 **기계적 해석(Mechanistic Interpretability / XAI)을 단 한 줄도 수행하지 않았습니다**. 그 결과 논문에는 세 가지 풀리지 않은 미스터리가 남아 있습니다:
  1. **반복 멱법칙 급변 (Table 13, Fig. 2)**: $R=1$일 때 시도 횟수 스케일링 지수 $\alpha_1 = 0.70$이지만 $R=50$이면 $\alpha_{50} = 1.95$로 약 3배 가팔라집니다.
  2. **모델 크기 스케일링 무효 (Fig. 1)**: $R=1$에서 모델 파라미터 수 $N$을 40배 가까이 키워도($d=256, L=4 \to d=1024, L=12$) 비밀키 복구 시도 횟수 $A$가 전혀 줄지 않습니다.
  3. **역설적 Cool-bit 간섭 현상 (Sec. 4 p. 5, Tables 3–4)**: 더 어렵다고 여겨진 `n=512, log2 q=28`(cruel 228개)이 오히려 더 쉽다고 여겨진 `n=256, log2 q=20`(cruel 34개)보다 **절반 이하의 샘플(20M vs 50M)** 로 4-cruel-bit 복구에 성공했습니다.
- 더불어, 기존 공격은 에포크마다 **블랙박스 섭동 구별자** $|T(a) - T(a + \frac{q}{2}e_i)|$를 수천 번 순전파해 cruel 비트를 순위화합니다. 만약 트랜스포머 내부의 어텐션·그래디언트·푸리에 회로(XAI 진행 척도)가 **테스트 손실이 내려가기 전 또는 블랙박스 구별자보다 먼저** 활성 cruel 좌표를 포착한다면, 해석가능성 연구가 곧장 **더 빠르고 적은 샘플의 화이트박스 암호해독 구별자**로 환원될 수 있습니다.

---

## 1.3 핵심 연구 질문 (Research Questions)

본 연구는 다음 4개의 명확하고 검증 가능한 연구 질문에 답합니다:

- **RQ1 (원환면 기하 회귀의 이론·실증적 우위)**: Cool-bit 복구에서 유클리드 $L_2$ 단계적 회귀를 원환면($\mathbb{T} = \mathbb{R}/q\mathbb{Z}$) 기반 **Von Mises 점수 · Active Forward-Peeling · Joint Continuous Torus Optimization** 으로 교체하면, 이론적 SNR 이득($\pi^2/6 \approx 1.645\times$ 및 활성 비트 제거 시 지수적 분산 붕괴)이 실제 고밀도 이진/삼진 LWE 및 Ring-LWE에서 **필요 샘플 수 감축과 최대 복구 해밍 무게($h_{\text{cool}}$) 확장**으로 직결되는가?
- **RQ2 (`ORA` 준직교 증강의 유효성과 한계)**: `2604.03903` Appendix B가 미분석으로 남긴 준직교 블록 변환 $O = \mathrm{diag}(\Omega_1, \Omega_2)$ (`ORA, ORb`)은 실제 소규모 BKZ 축소 샘플에서 통계적 독립성과 잡음 분포를 얼마나 보존하며, 원환면 Cool-bit 회귀 및 트랜스포머 학습의 샘플 효율을 실제로 끌어올리는가?
- **RQ3 (데이터 반복 $R$의 기계적 Grokking 회로 규명)**: 데이터 반복($R=1 \to 50$) 하에서 각도 임베딩 LWE 트랜스포머는 학습 과정 중 어떤 단계(원점 이탈 → Cruel Support 어텐션 응집 → 모듈러 덧셈/푸리에 고조파 회로 형성)를 거쳐 3-cruel-bit 장벽을 돌파하는가? 이 메커니즘은 **모델 스케일 정체(Fig. 1)** 와 **Cool-bit 간섭 역설(p. 5)** 을 정량적으로 설명할 수 있는가?
- **RQ4 (XAI-to-Attack 피드백)**: 트랜스포머 내부의 **기계적 어트리뷰션 지표(어텐션 질량 · 입력-그래디언트 노름 · 임베딩 투영)** 를 비밀키 좌표 랭킹에 사용하면, `2604.03903`의 블랙박스 섭동 구별자보다 **더 이른 에포크에, 더 적은 시도 횟수($A$)로** cruel 비트를 복구할 수 있는가?

---

## 1.4 왜 이 연구 구조가 4일 스프린트에서도 최강인가 (Two-Pillar Robustness)

1. **비이진(Non-Binary) 결과 구조**: "새로운 암호가 깨지는가/안 깨지는가(All-or-Nothing)"에 거는 도박이 아니라, **이미 작동이 입증된 공격(`2604.03903`)의 명확한 수학적 결함을 고치고 내부 메커니즘을 해부**합니다.
2. **독립된 두 다리(Independent Pillars)**:
   - **다리 1 (Pillar 1 — Torus 회귀 & `ORA`/Ring-LWE)**: 트랜스포머 학습이 전혀 필요 없는 독립적인 통계·최적화 알고리즘이며, 수학적으로 랩어라운드 영역에서 우위가 보장됩니다.
   - **다리 2 (Pillar 2 — Repetition Grokking XAI & White-Box 구별자)**: $n=64, 128, 256$ 소규모 차원에서 빠르게 반복 실험할 수 있는 PyTorch/MI 스택이며, 회귀 개선 여부와 무관하게 독립적인 XAI 과학적 발견을 산출합니다.
3. **고속 이터레이션 친화성**: 커스텀 CUDA 커널이나 수천만 CPU 시간의 대규모 BKZ 대신, `2604.03903` 자체가 유효성을 입증한 **BKZ-매칭 합성 생성기(Appendix B)** + **소규모 실전 BKZ 교차검증** + **Blackwell Pro 6000(96GB) 고속 PyTorch 루프**를 사용해 4일 안에 수백 회의 정밀 아블레이션과 다중 시드 검증을 완주할 수 있습니다.
