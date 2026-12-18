# 2. 선행 연구 정밀 조사 (Prior Work Survey & Gap Matrix)

본 연구는 **(A) 머신러닝 기반 LWE 암호해독 계보**, **(B) 모듈러 연산 Grokking·데이터 반복·Mechanistic Interpretability**, **(C) 원형/원환면 통계(Directional/Circular Statistics)** 의 세 흐름이 정확히 교차하는 지점에 위치합니다.

---

## 2.1 머신러닝 기반 LWE 암호해독 계보 (2022–2026)

| 논문 | 학회/연도 | 핵심 기법 | 최대 돌파 성능 | 한계 및 후속 연구에 남긴 과제 |
| :--- | :--- | :--- | :--- | :--- |
| **SALSA** (Wenger et al.) | NeurIPS 2022 | 얕은 Seq2Seq 트랜스포머(공유 레이어) + 기본 섭동 구별자; 비축소 LWE | $n \le 128$, $h \le 3$ | 전수탐색 가능 영역, 도청 샘플 수백만 개 필요(비현실적) |
| **PICANTE** (Li et al.) | ACM CCS 2023 | **$4n$개 도청 샘플 → BKZ 전처리**로 400만 축소 샘플 생성 + 통계 검증 테스트 | $n=256, \log_2 q=23, h=31$; $n=350, h=60$ | 이진 비밀키 한정, 대규모 BKZ 계산 비용 |
| **VERDE** (Li et al.) | NeurIPS 2023 | 개선된 축소·구별자, 삼진/소형 비밀키 확장; *"모듈러 합이 $q$의 배수를 넘으면 학습 실패"* 이론 제시 | $n=512, \log_2 q=41, h=63$ (삼진 포함) | 랩어라운드 횟수가 많은 cruel 비트 $>3$개 시 붕괴 |
| **FRESCA** (Stevens et al.) | ePrint 2024/150 | **인코더 전용(Encoder-only) 트랜스포머 + 각도 임베딩(Angular Embedding)** $(\cos\frac{2\pi a_i}{q}, \sin\frac{2\pi a_i}{q})$ + 맥스풀링 | $n=1024, \log_2 q=50$ (희소 비밀키) | 여전히 cruel 영역 활성 비트 $\le 3$개 한계 |
| **Cool & Cruel (C&C)** (Nolte et al.) | AFRICACRYPT 2024 | BKZ 축소 좌표가 **Cruel(비축소 앞 $c$열) vs Cool(축소 뒤 $n-c$열)** 로 분리됨을 발견; 비-ML 전수탐색+추측 공격 | 소차원·희소 비밀키에서 SALSA 능가 | Cruel 비트 수에 대해 지수적 복잡도; Cool 복구에 많은 샘플 필요 |
| **Benchmarking ML-LWE** (Wenger et al.) | IEEE S&P 2025 | SALSA·C&C·고전 격자공격(uSVP/Dual) 체계적 비교; Cool-bit **일괄 선형회귀(Linear Regression)** 도입 | $n=256, 512, 1024$ 통합 벤치마크 | ML 공격의 3-cruel-bit 상한 재확인; 고밀도 cool-bit에서 선형회귀 붕괴 |
| **Saxena et al.** | ICML 2025 | 무잡음 모듈러 덧셈에서 **원점 붕괴 방지 손실 정규화** $\alpha(r^2 + 1/r^2)$ + 희소 커리큘럼 학습 | 다수 정수의 무잡음 모듈러 덧셈 학습 | LWE 잡음 환경·대규모 비밀키 복구 미적용 |
| **Alfarano et al. (`2604.03903`) — 본 연구 기준선** | arXiv 2026.04 (Meta FAIR/Duke) | ① **대규모 데이터 + 반복 학습($R=1\to 50$)**<br>② **Cool/Cruel 이진 위치 임베딩 (`Emb3`)**<br>③ **이중 단계적 회귀 (Dual Stepwise Regression, Alg. 1)**<br>④ 경험적 반복 멱법칙 $\ln(A_R)=C_R-\alpha_R\ln(D)$ | **7–8 cruel bits** 돌파!<br>$n=256, \log_2 q=20$: $h=70$ (이진), $h=55$ (삼진)<br>$n=512, \log_2 q=41$: $h=75$ | **① Alg. 1이 유클리드 $L_2$라 $\bmod q$ 랩어라운드 무시 & 후진 0-제거로 분산 미감소**<br>**② 반복 학습($R$)·스케일 정체·Cool 간섭의 XAI/기계적 원인 전무**<br>**③ App. B `ORA` 증강 및 Ring/Module-LWE 미분석** |

---

## 2.2 선행 기준 논문 (`arXiv:2604.03903`)의 정확한 수치 베이스라인 정리

재현 및 공정 비교를 위해 `2604.03903` 원문에서 확인한 핵심 파라미터와 벤치마크 수치를 고정합니다:

### A. 4대 BKZ 축소 통계 (`2604.03903` Appendix A, Table 14)

| 설정 $(n, \log_2 q)$ | BKZ 데이터 크기 | 소모 CPU 시간 | Cruel 크기 $c$ | Cool 크기 $n-c$ | $\sigma_{\text{cool}}$ | 비대각 상관 $\rho$ | 축소 후 잡음 $\sigma_\epsilon$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $(256, 12)$ | 4M | 0.1M | 143 | 113 | $0.30\, q/\sqrt{12}$ | 0.18% | $0.88\, q/\sqrt{12}$ |
| $(256, 20)$ | 400M | **40.4M** | 34 | 222 | $0.23\, q/\sqrt{12}$ | 1.05% | $0.90\, q/\sqrt{12}$ |
| $(512, 28)$ | 60M | 1.0M | 224 | 288 | $0.19\, q/\sqrt{12}$ | 0.12% | $0.70\, q/\sqrt{12}$ |
| $(512, 41)$ | 4M | 0.1M | 46 | 466 | $0.15\, q/\sqrt{12}$ | 0.18% | $0.80\, q/\sqrt{12}$ |

> **핵심 참고 (Appendix B, p. 12)**: 원문은 축소된 열들의 비대각 상관 $\rho \le 1.05\%$로 사실상 비상관임을 확인하고, 앞 $c$열을 $\mathrm{Unif}(\mathbb{Z}_q)$, 뒤 $n-c$열을 중심 이산 가우시안 $\mathcal{N}_{\mathbb{Z}}(0, \sigma_{\text{cool}}^2)$, 잡음을 $\mathcal{N}_{\mathbb{Z}}(0, \sigma_\epsilon^2)$으로 생성한 **합성 축소 데이터**가 실제 BKZ 축소 데이터와 **동일한 비밀키 복구율**을 보임을 Tables 7–10에서 입증했습니다.

### B. Cool-bit 복구 기준 성능 (`2604.03903` Table 5 & Table 18, $n=256, \log_2 q=20$, 20개 비밀키 중 성공 수)

| Cool bits (Total $h$) | Linear (2M / 20M) | Stepwise (2M / 20M) | Dual Stepwise (2M / 20M) | 비고 (우리의 타깃 구간!) |
| :---: | :---: | :---: | :---: | :--- |
| 26 (30) | 2 / 13 | 3 / 20 | 13 / 20 | 2M 저샘플 영역 개선 여지 큼 |
| 32 (37) | 0 / 5 | 0 / 20 | 5 / 20 | 2M에서 Dual도 25%만 성공 |
| 38 (44) | 0 / 1 | 0 / 11 | 1 / 20 | 2M에서 Dual 사실상 붕괴(5%) |
| 45 (52) | 0 / 0 | 0 / 3 | 0 / 18 | 2M 0%, 20M에서도 실패 시작 |
| 52 (60) | 0 / 0 | 0 / 1 | 0 / 14 | **$\Sigma_{\text{tot}} = 0.545q > q/2$: 극심한 랩어라운드 붕괴 구간!** |

### C. 트랜스포머 아키텍처 & 학습 설정 (`2604.03903` Sec. 3, App. D)
- **구조**: 4-layer Encoder-only Transformer, $d=256$ (큰 $q$) 또는 $d=512$ (작은 $q$), 헤드 차원 $d/h_{\text{heads}} = 64$ (즉 $d=256 \Rightarrow 4$ heads).
- **입력 임베딩**: $\mathrm{Emb}(a_i) = W_{\text{ang}} [\cos\frac{2\pi a_i}{q}, \sin\frac{2\pi a_i}{q}]^\top + E_{\text{pos}}[i] + E_{\text{cc}}[\mathbb{1}_{i \le c}] \in \mathbb{R}^d$.
- **출력 디코딩**: 시퀀스 차원 $n$에 대해 **Max-Pooling** 후 선형층 $\mathbb{R}^d \to \mathbb{R}^2$로 $(x, y)$ 예측.
- **손실 함수**: $\mathcal{L}(x, y; b) = (x - \cos\frac{2\pi b}{q})^2 + (y - \sin\frac{2\pi b}{q})^2 + \alpha r^2 + \frac{\beta}{r^2}$ ($r^2 = x^2 + y^2$, 기본 $\alpha = \beta = 0.1$).
- **최적화**: Adam, batch size 256 (GPU 여유 시 학습률 조정하며 확장 가능).

---

## 2.3 Grokking · 데이터 반복 · Mechanistic Interpretability 선행 연구

1. **Nanda, Chan, Lieberum, Smith, & Steinhardt (ICLR 2023 Oral)** — *"Progress measures for grokking via mechanistic interpretability"*
   - 모듈러 덧셈 $(a+b)\bmod p$ 트랜스포머가 암기(memorization) → 회로 형성(circuit formation) → 정리(cleanup)의 **3단계 연속 전이**를 거치며, 내부적으로 이산 푸리에 변환(DFT)과 삼각함수 항등식 $\cos(\omega(a+b)) = \cos\omega a \cos\omega b - \sin\omega a \sin\omega b$를 구현함을 역설계했습니다.
   - **제한점**: 2개 입력 $(a, b)$의 **무잡음, 이산 원-핫 토큰, 작은 소수 $p=113$** 모델에만 적용되었으며, $n=64\text{–}256$ 차원 중 미지의 $h$개 활성 좌표를 찾아야 하고 **연속 각도 임베딩 + 잡음 + 맥스풀링**을 쓰는 LWE 트랜스포머에는 한 번도 적용된 적이 없습니다.
2. **Zhong, Liu, Tegmark, & Andreas (NeurIPS 2023 Oral)** — *"The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks"*
   - 모듈러 덧셈에서 트랜스포머가 항상 단일 회로만 배우지 않고, 어텐션 기반 회전 회로(**Clock**)와 대칭 합산·비선형 MLP 기반 회로(**Pizza**) 등 복수의 알고리즘적 상(phase)을 형성함을 보였습니다.
   - **본 연구와의 연결**: LWE 트랜스포머는 입력이 이미 $(\cos\frac{2\pi a_i}{q}, \sin\frac{2\pi a_i}{q})$로 주어지고 최종 집계가 **Max-Pooling**이므로, 활성 좌표들을 어텐션으로 라우팅하는 **Support-Gated Clock 회로**인지, MLP가 대칭 다항식/절댓값으로 뭉치는 **Pizza형 회로**인지를 구분하는 것이 핵심 과학적 질문입니다!
3. **Charton & Kempe (arXiv:2410.07041, 2024)** — *"Emergent properties with repeated examples"*
   - 고정된 학습 스텝 예산에서 단일 사용(single-use) 대규모 데이터보다 **더 작은 데이터셋을 반복($R$회) 학습**하는 것이 모듈러 곱셈($\bmod 67$)·GCD·고유값 등에서 창발적 일반화를 촉발함을 발견했습니다. `2604.03903`의 반복 학습 전략의 직접적 영감원이나, 왜 LWE에서 반복률 $R$이 멱법칙 지수 $\alpha_R$을 3배 가까이 키우는지의 **회로 수준 메커니즘**은 미해결입니다.

---

## 2.4 원형 통계(Circular/Directional Statistics) 및 위상 회귀 선행 연구

- **Mardia & Jupp (2000)** (*Directional Statistics*), **Fisher & Lee (1992)**, **Lee (2010)** (*Circular Data Analysis*): 원 $\mathbb{S}^1 \cong \mathbb{T} = \mathbb{R}/q\mathbb{Z}$ 위의 각도 관측치 $\theta_i$와 선형 공변량 $a_i$ 사이의 관계를 모델링할 때, 유클리드 잔차 $(\theta_i - a_i^\top c)^2$는 분지 절단(branch cut, $\pm\pi$)에서 불연속 편향을 일으키므로 **Von Mises 분포 $\mathcal{VM}(\mu_i, \kappa)$** 또는 **Wrapped Gaussian 분포**의 로그 우도 $\sum_i \cos(\theta_i - a_i^\top c)$를 최대화해야 합니다.
- **암호학 내 연결 (Dual Lattice Distinguisher / Characteristic Function)**: 격자 쌍대 공격(Dual Attack)의 LWE 구별자는 본질적으로 짧은 쌍대 벡터 $v$에 대해 $\frac{1}{m}\sum_i \cos(\frac{2\pi \langle v, a_i \rangle - 2\pi b_i}{q})$의 실수부(특성함수)를 평가합니다. 즉, 우리가 Pillar 1에서 도입하는 **원환면 복소/Von Mises 회귀**는 통계학의 원형 MLE와 격자 암호해독의 쌍대 특성함수(Characteristic Function) 이론을 Cool-bit 비밀키 복구 단계에서 정확히 결합하는 것입니다!

---

## 2.5 선행 연구 대비 본 연구의 빈틈 대조표

| 차원 | `2604.03903` (2026 SOTA) | Nanda / Zhong (Grokking MI) | **본 연구 (`lwe-torus-grokking`)** |
| :--- | :--- | :--- | :--- |
| **Cool-bit 회귀 손실** | 유클리드 $L_2$ (랩어라운드 무시) | 해당 없음 | **원환면($\mathbb{T}$) Von Mises / Wrapped-Gaussian MLE** |
| **단계적 탐색 방향** | 후진 0-비트 제거 (초반 분산 불변) | 해당 없음 | **Forward Active-Peeling ($\bar{R}$ 오라클) + Joint Torus Opt** |
| **이론적 SNR 분석** | 경험적 표 비교만 제시 | 해당 없음 | **Stein 보조정리 기반 $\frac{\pi^2}{6}\approx 1.645\times$ 우위 + 지수 붕괴 증명** |
| **증강 & 구조적 LWE** | `ORA` 미분석, 비구조 LWE만 | 해당 없음 | **`ORA` 준직교 증강 정량 검증 + Ring-LWE 순환 확장** |
| **반복 학습($R$) 해석** | 경험적 멱법칙(Table 13)만 보고 | 무잡음 2-입력 $(a+b)\bmod p$ | **잡음·다차원($n=64\text{–}256$) LWE 트랜스포머 Grokking 회로 해부** |
| **XAI → 공격 환원** | 블랙박스 섭동 구별자만 사용 | 순수 해석(공격 없음) | **화이트박스 어트리뷰션(Attention+Grad) 조기 Cruel-bit 구별자** |
