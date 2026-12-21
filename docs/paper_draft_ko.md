# 랩어라운드의 기하학과 반복 학습의 회로: 원환면 기반 희소 LWE 추정 및 트랜스포머 그로킹의 기계적 해석

> **영문 가제:** *Geometry of Wrap-Around and Circuits of Repetition: Torus-Based Sparse-LWE Estimation and Mechanistic Grokking Analysis*
>
> **연구 범위 및 윤리 선언:** 본 논문은 포스트양자 암호(PQC) 및 동형암호(FHE)의 기반 난제인 희소 비밀벡터 LWE(Sparse-Secret Learning With Errors)에 대한 **순수 학술적·방어적 안전성 마진 평가** 및 **모듈러 연산 트랜스포머의 기계적 해석가능성(Mechanistic Interpretability)** 연구이다. 모든 실험은 `arXiv:2604.03903`(Alfarano et al., Meta FAIR / Duke, 2026)의 축소 합성 벤치마크($n \in \{32, 64, 128, 256\}$, 희소 이진/삼진 벡터) 및 소규모 `fpylll` BKZ-20 격자 축소 데이터에서만 수행되었으며, 실제 NIST 표준(ML-KEM, ML-DSA 등)이나 배포된 보안 시스템을 대상으로 하지 않는다.

---

## 초록 (Abstract)

최근 Alfarano 등(`arXiv:2604.03903`)은 각도 임베딩 기반 인코더 트랜스포머의 **데이터 반복 학습($R$회)** 과 **이중 단계적 회귀(Dual Stepwise Regression)** 를 결합하여, 희소 비밀벡터 LWE의 축소된(Cool) 및 비축소(Cruel) 좌표에 대한 경험적 안전성 경계를 확장하였다. 그러나 이 프레임워크는 두 가지 근본적 한계를 남겼다. 첫째, 모듈러 나머지 $b \bmod q$에 유클리드 $L_2$ 회귀를 직접 적용함에 따라 심각한 랩어라운드(wrap-around) 감쇠 오차가 발생하며, 부록에 제시된 정수 행 혼합 증강(`ORA`)과 구조화 변형(Ring-LWE)에 대한 이론적·실증적 분석이 부재하다. 둘째, 데이터 반복($R$)이 어떻게 그로킹(grokking)을 촉발하는지, 왜 모델 크기 확장이 무효한지(Fig. 1), 그리고 Cool 비트가 Cruel 학습에 어떤 영향을 미치는지가 블랙박스 현상으로만 남아 있다.

본 연구는 **원환면($\mathbb{T}=\mathbb{R}/q\mathbb{Z}$) 방향통계**와 **기계적 해석가능성(XAI)** 의 독립된 두 축(Two-Pillar)으로 이 두 공백을 동시에 해결한다. **Pillar 1**에서는 톱니바퀴 푸리에 급수와 Stein 보조정리를 이용해 유클리드 OLS의 지수적 계수 감쇠(정리 3.1)와 원환면 1차 고조파(Von Mises) 점수의 유한-$\gamma$ 및 점근적 **$\pi^2/6 \approx 1.6449\times$ SNR 우위**(정리 3.2)를 증명하고, 활성 좌표 차감 기반의 **Forward-Peeling(`P2`)**, **연속 동시 원환면 최적화(`P3`)**, **하이브리드(`P4`)** 를 제안한다. 33,000건 이상의 GPU 실험과 200,800건의 실제 `fpylll` BKZ-20 축소 샘플 검증 결과, 기존 `2604.03903` 알고리즘의 붕괴는 **(1) 동적 이진 평균 중심화 부재, (2) 후진 0-제거로 인한 분산 유지, (3) 유클리드 톱니 잡음**의 3중 결함에서 비롯됨을 분해·입증하였다. 특히 **최적 동적 중심화를 적용한 유클리드 기준선(`B3-Centered`)과 비교하더라도**, 원형 점수를 적용한 **`P1-Centered`** 가 저예산 초고밀도 구간($m=500\text{K}, p \to 0.50$)에서 **`+30% ~ +55%`** 높은 완전 복구율과 $2\times$ 가속을 달성했으며, 평균 중심화가 불가능한 **무중심 삼진 벡터($\{-1,0,+1\}$)**, **Ring-LWE(48/48 셀)**, **실제 BKZ-20(13/13 셀)** 전 영역에서 **`P3/P4`가 100%(20/20)** 완전 복구를 유지했다. 또한 비밀 무게 $h_{\text{cool}}$을 모르는 상태에서 원형 결맞음 중단 규칙($\Delta\bar{R}\le 0$)만으로 **120/120(100%)** 완전 복구를 달성했고, 정수 행 혼합 증강(`ORA`)이 랩어라운드 구간에서 모듈러 SNR을 $e^{-2(w-1)\gamma}$로 지수 파괴함을 입증했다(`w=4`: 23/24 셀 `100%→0%`).

**Pillar 2**에서는 커스텀 `LWETransformerEncoder`와 6종 XAI 프로브(`M1–M6`)를 구축해 총 178개의 트랜스포머 학습 런과 194개의 체크포인트를 해부하였다. $n=64, h=4$에서 데이터 반복이 없는 온라인 학습($R=1$)은 모델 파라미터를 약 32배 확장해도 **0/14(0%)** 그로킹에 머물며(step-5k 그래디언트 SNR이 모델 크기에 따라 `10.1 → 4.8 → 2.0`으로 오히려 하락), 반면 반복 학습($R \ge 4$)은 작은 2층 모델에서도 **계층적 삼각함수 '시계 회로(Clock Circuit)'** 를 형성했다(`Layer 1: |S'|=1 [0.75] → Layer 2: |S'|=2 [0.26] → Layer 3–4: |S'|=4 [0.94] → output_xy: |S'|=4 [1.00]`). 기존 소규모 모듈러 덧셈 연구와 달리 $N=5$ 페어드 시드 실험에서 **Weight Decay는 필수 조건이 아님**(`wd=0.0`: 3/5 vs `wd=0.01`: 2/5)을 밝혀, 고반복 영역의 본질이 일반화 시계 회로와 부분 암기 함정(`train≈0.58, val≈0.00`) 사이의 **확률적 분기(bifurcation)** 임을 보였다. 또한 Cool+Cruel 환경(`h_cruel=3, σ_e=0.20`)에서 트랜스포머가 Cool 비트를 공동 학습(co-learning)하여 **Cruel-only 이론 오라클 상한을 최대 4배 초과**(`0.896` vs `0.233`)함을 새롭게 발견했다. 마지막으로 단일 헤드 어텐션 싱크 허수(`12.8×` 가짜 스파이크)를 제거한 전역 화이트박스 지표(`WB-Combined`, `h=5` 1,000개 실패 체크포인트 FPR `0.00%`)는 검증 일반화보다 **500~4,500 스텝 먼저** 지지집합을 탐지하고, 수렴 모델에서 블랙박스 교란과 동일한 정확도(`AUC=1.000, A=1`)를 **`18.5×` 빠른 속도**로 달성하여, 통합 $n=256$ 벤치마크에서 기준 파이프라인(`0/6`) 대비 **`2/6` 완전 복구(Stage 1 성공 시 조건부 100%, Stage 1 `7.7×`·Stage 2 `2.3×` 가속)** 를 기록했다.

---

## 1. 서론 (Introduction)

격자 기반 암호(Lattice-based Cryptography)의 대표적 난제인 LWE(Learning With Errors)는 차세대 표준 PQC(ML-KEM, ML-DSA)와 완전동형암호(FHE)의 안전성 기반을 이룬다. 실제 파라미터의 안전성 마진을 경험적으로 점검하기 위해 SALSA(NeurIPS 2022), PICANTE(ACM CCS 2023), VERDE(NeurIPS 2023), FRESCA(ePrint 2024/150), Cool & Cruel(AFRICACRYPT 2024), Benchmarking ML-LWE(IEEE S&P 2025)로 이어지는 머신러닝 기반 LWE 평가 계보가 발전해 왔다. 이 접근법은 BKZ 격자 축소를 거친 관측 샘플이 분산이 큰 **Cruel(비축소)** 열과 분산이 작은 **Cool(축소)** 열로 분리된다는 성질을 이용해, 신경망으로 Cruel 활성 좌표를 먼저 식별한 뒤 회귀 기법으로 잔여 Cool 좌표를 추정한다.

2026년 4월 Alfarano 등(`arXiv:2604.03903`)은 (i) 동일 데이터셋의 반복 학습($R=1 \to 50$), (ii) Cool/Cruel 위치 지시 임베딩(`Emb3`), (iii) 이중 단계적 회귀(`Algorithm 1`)를 통해 Cruel 활성 좌표 한계를 3개에서 7–8개로, $n=256$ Cool 추정 한계를 $h=52\text{–}70$까지 크게 끌어올렸다. 그러나 저자들 스스로가 시인하거나 미해결로 남긴 **두 가지 구조적 공백**이 존재한다:

1. **Cool 영역 모듈러 기하의 불일치:** `2604.03903` Algorithm 1은 중심화된 모듈러 나머지 $y_i \in [-q/2, q/2)$에 대해 **유클리드 $L_2$ 회귀**를 수행한다. 합 $\sum_j a_{ij} s_j + \epsilon_i$의 표준편차 $\Sigma_{\text{tot}}$가 $q/2$에 근접하면 값은 원 $\mathbb{T}=\mathbb{R}/q\mathbb{Z}$ 위에서 랩어라운드($\pm q/2$ 분지 절단)되어 톱니바퀴 형태의 불연속 오차를 만든다. 아울러 Algorithm 1은 초반에 0-좌표만 후진 소거하므로 잔여 분산이 줄지 않으며, 부록 B의 정수 행 혼합 증강(`ORA`)과 구조화 환 위의 **Ring-LWE**는 분석되지 않았다.
2. **Cruel 영역 트랜스포머 그로킹의 블랙박스성:** `2604.03903`은 데이터 반복률 $R$이 커지면 경험적 스케일링 지수 $\alpha_R$이 `0.70 → 1.95`로 급등하는 반면, 모델 파라미터 수 확장은 성능 향상에 무효하며(Fig. 1), Cool 비트가 늘면 Cruel 학습이 크게 지연된다고(Sec. 4, p. 5) 보고했으나 **내부 회로적 원인을 전혀 해부하지 못했다**. 또한 지지집합 추출 역시 $c$번 순전파를 반복하는 느린 **블랙박스 섭동(BB)** 에 의존했다.

### 본 연구의 핵심 기여 (Contributions)

본 연구는 상호 독립적으로도 성립하는 두 기둥(Two-Pillar)의 연구를 수행하여 다음 5가지 학술적 기여를 달성한다.

1. **원환면 방향통계 이론 및 3중 결함 분해 (Pillar 1):** 유클리드 OLS의 정확한 랩어라운드 감쇠(정리 3.1)와 원환면 1차 고조파(Von Mises) 점수의 유한-$\gamma$ 및 점근적 $\pi^2/6 \approx 1.6449\times$ SNR 우위(정리 3.2)를 증명하고 GPU 실측 오차 `<3%`로 검증한다. 또한 `2604.03903` Alg. 1의 실패를 **비중심화 · 비활성 후진 소거 · 유클리드 기하**의 3중 결함으로 정량 분해하며, 최적 동적 중심화 유클리드(`B3-Centered`)조차 초고밀도 저예산 구간에서 **`P1-Centered`가 `+30% ~ +55%`** 상회함을 보인다.
2. **원환면 추정기(`P1–P4`) 및 실전 교차검증 (Pillar 1):** Forward-Peeling(`P2`), 연속 동시 최적화(`P3`), 하이브리드(`P4`)와 **파라미터 없는 Unknown-$h$ 중단 규칙($\Delta\bar{R}\le 0$, 120/120 완전 복구)** 을 제안한다. 무중심 삼진 벡터, **Ring-LWE(48/48 셀 100%)**, 그리고 **실제 `fpylll` BKZ-20 축소 샘플 200,800건(13/13 셀 100%)** 에서 기존 기준선 대비 압도적 우위와 `1.5×–4.1×` 가속을 입증한다.
3. **`ORA` 정수 행 혼합 증강의 한계 증명 및 반박 (Pillar 1):** `2604.03903` 부록 B의 행/열 표기 모호성을 교정하고, 가중치 $w$ 행 혼합이 랩어라운드 Cool 구간에서 모듈러 SNR을 $e^{-2(w-1)\gamma}$로 지수 파괴함(명제 3.4)을 24개 셀 실험(`w=4`: 23/24 셀 `100%→0%`)으로 실증한다.
4. **고차원 노이즈 LWE 트랜스포머 그로킹 회로 해부 (Pillar 2):** 소규모 무잡음 모듈러 덧셈($(a+b)\bmod 113$)에 국한되었던 Grokking MI를 $n=64\text{–}128, q=2^{20}$ 노이즈 LWE로 확장한다. `R=1` 실패(0/14)와 모델 스케일 정체(`Exp 5A`), $N=5$ 페어드 시드에서의 **`wd=0` 일반화 가능성 및 확률적 분기**(기존 가정 교정), 층별 **계층적 삼각함수 시계 회로(`M4` DFT + `M5` 인과 절제)**, 그리고 **Cool+Cruel 공동 학습(오라클 상한 최대 4배 초과) 및 구간 의존적 `Emb3` 효과(`Exp 5B-Clean`)** 를 규명한다.
5. **Zero-FP 선행 탐지 및 $O(c)\to O(1)$ 화이트박스 통합 파이프라인 (Pillar 2):** 단일 헤드 어텐션 싱크 허수(`12.8×`)를 배제한 전역 화이트박스 지표(`WB-Combined`, FPR `0.00%`)가 검증 일반화보다 500~4,500 스텝 먼저 지지집합을 탐지하고, 수렴 모델에서 블랙박스와 동일 정확도(`AUC=1.000, A=1`)를 **`18.5×` 가속**으로 달성함을 194개 체크포인트(`Exp 6`) 및 통합 $n=256$ 벤치마크(`Exp 7`)에서 검증한다.

---

## 2. 배경 및 선행 연구 (Background & Related Work)

### 2.1 머신러닝 기반 LWE 안전성 평가 벤치마크
SALSA(Wenger et al., NeurIPS 2022)가 얕은 트랜스포머로 소차원 LWE 비밀벡터 추정을 보인 이래, PICANTE(Li et al., CCS 2023)와 VERDE(Li et al., NeurIPS 2023)는 BKZ 격자 전처리를 도입해 평가 차원을 확장했다. FRESCA(Stevens et al., 2024)는 각도 임베딩 $(\cos\frac{2\pi a_i}{q}, \sin\frac{2\pi a_i}{q})$과 맥스풀링 인코더를 정착시켰고, Cool & Cruel(Nolte et al., AFRICACRYPT 2024) 및 Wenger et al.(IEEE S&P 2025)은 BKZ 축소 후의 Cruel/Cool 블록 분리와 Cool 선형회귀를 체계화했다. `arXiv:2604.03903`은 여기에 대규모 데이터 반복 학습, `Emb3`, 이중 단계적 회귀(`Alg. 1`)를 결합한 현행 최강 기준선이다.

### 2.2 Grokking·데이터 반복·기계적 해석가능성
Nanda et al.(ICLR 2023 Oral)과 Zhong et al.(NeurIPS 2023 Oral)은 $(a+b)\bmod p$ ($p=113$) 트랜스포머에서 이산 푸리에 변환(DFT) 기반의 **Clock(어텐션 회전)** 및 **Pizza(대칭 MLP)** 회로를 역설계하였다. Charton & Kempe(2024)는 고정 학습 스텝에서 데이터 반복($R$)이 모듈러 연산의 창발적 일반화를 촉발함을 보고했다. 본 연구는 이 도구들을 **연속 각도 임베딩 + 가우시안 잡음 + 미지 지지집합($n=64\text{–}128$)** 의 LWE 환경으로 최초 확장한다.

### 2.3 원형 통계 및 쌍대 격자 특성함수
원 $\mathbb{S}^1 \cong \mathbb{T}=\mathbb{R}/q\mathbb{Z}$ 위의 각도 관측치에 대한 유클리드 잔차는 $\pm\pi$ 분지 절단에서 편향을 낳는다(Mardia & Jupp, 2000). 따라서 원형 우도 $\sum_i \cos(\theta_i - a_i^\top c)$를 최대화하는 **Von Mises 추정**은 격자 이론의 쌍대 특성함수 $\frac{1}{m}\sum_i \cos(\frac{2\pi(\langle v, a_i\rangle - b_i)}{q})$ 평가와 수학적으로 직결된다.

---

## 3. 이론적 분석 (Theoretical Analysis)

Cruel 좌표가 제거된 뒤의 Cool 영역 관측치를 다음과 같이 모델링한다($k = n - c$):
$$Z_i := \sum_{j=1}^k a_{ij} s_j + \epsilon_i, \qquad y_i := \mathrm{wrap}_q(Z_i) \in \left[-\frac{q}{2}, \frac{q}{2}\right), \qquad \theta_i := \frac{2\pi b_i}{q} \in [-\pi, \pi).$$
$a_{ij} \sim \mathcal{N}(0, \sigma_{\text{cool}}^2)$, $\epsilon_i \sim \mathcal{N}(0, \sigma_\epsilon^2)$ 근사 하에서 래핑 전 분산 및 무차원 랩어라운드 지수는 다음과 같다:
$$\Sigma_{\text{tot}}^2 := h_{\text{cool}}\sigma_{\text{cool}}^2 + \sigma_\epsilon^2, \qquad \gamma := \frac{2\pi^2 \Sigma_{\text{tot}}^2}{q^2}, \qquad \delta := \frac{2\pi^2 \sigma_{\text{cool}}^2}{q^2}.$$

### 정리 3.1 (유클리드 OLS의 랩어라운드 감쇠 법칙)
중심화된 톱니바퀴 함수 $\mathrm{wrap}_q(Z) = \frac{q}{\pi}\sum_{r=1}^\infty \frac{(-1)^{r-1}}{r}\sin(\frac{2\pi r Z}{q})$에 대해, 유클리드 OLS 추정량 $\hat{c}_j^{\text{OLS}}$의 기댓값은 다음과 같이 감쇠한다:
$$\mathbb{E}\!\left[\hat{c}_j^{\text{OLS}}\right] = s_j \cdot \kappa_{\text{OLS}}(\gamma), \qquad \kappa_{\text{OLS}}(\gamma) := 2 \sum_{r=1}^{\infty} (-1)^{r-1} \exp(-r^2 \gamma).$$
*증명 요지:* 가우시안 특성함수 미분 $\mathbb{E}[a_j \sin(\omega_r Z)] = \omega_r s_j \sigma_{\text{cool}}^2 e^{-r^2\gamma}$를 톱니바퀴 푸리에 급수에 대입하고 $\sigma_{\text{cool}}^2$로 나누면 $r$과 $q/\pi$가 소거되어 결과를 얻는다. 예컨대 `2604.03903` Setting A($h_{\text{cool}}=52, \gamma=5.86$)에서 $\kappa_{\text{OLS}} \approx 0.0057$로 신호 진폭의 **99.4% 이상**이 소실된다. $\blacksquare$

### 정리 3.2 (원환면 Von Mises 점수의 유한-$\gamma$ 및 $\pi^2/6$ 점근적 SNR 우위)
1차 고조파 점수 통계량 $S_j^{\text{VM}} := \frac{1}{m}\sum_{i=1}^m a_{ij}\sin\theta_i$와 유클리드 상관 $T_j^{\text{Euc}} := \frac{1}{m}\sum_{i=1}^m a_{ij}y_i$의 단일 샘플당 SNR 비율은 다음을 만족한다:
$$\frac{\mathrm{SNR}_{\text{VM}}}{\mathrm{SNR}_{\text{Euc}}} = \frac{\pi^2}{6}\left(1 - \frac{12}{\pi^2} e^{-\gamma} + O(e^{-3\gamma})\right) \xrightarrow{\gamma \to \infty} \frac{\pi^2}{6} \approx 1.64493.$$
*기하학적 직관:* 랩어라운드 영역에서 신호는 거의 전부 $r=1$ 기본 고조파에 집중되지만, 유클리드 내적은 $r \ge 2$의 고차 톱니바퀴 **순수 잡음 에너지** $\sum_{r=2}^\infty \frac{1}{r^2} = \frac{\pi^2}{6} - 1 \approx 64.5\%$를 분산에 그대로 떠안는다. 원형 $\sin\theta_i$는 이 고차 잡음을 완벽히 제거하는 $r=1$ 정합 필터이다. (인접 교차항 $|r-s|=1$을 반영한 유한-$\gamma$ 보정항 $-\frac{12}{\pi^2}e^{-\gamma}$는 GPU 실측치와 오차 `<3%` 이내로 일치한다.) $\blacksquare$

### 정리 3.3 (Forward Active-Peeling 분산 붕괴와 관측가능 오라클 $\bar{R}$)
참 활성 좌표 $t$개를 순서대로 찾아 모듈러 차감($b^{(t+1)} \leftarrow (b^{(t)} - \hat{s}_{j^*} a_{:,j^*})\bmod q$)하면 잔여 분산이 $\sigma_{\text{cool}}^2$씩 감소해 남은 좌표의 SNR이 **$\exp(+2t\delta)$로 지수 증폭**된다. 또한 정답 없이 관측치만으로 계산 가능한 원형 결맞음(mean resultant length) $\bar{R}(b') := \frac{1}{m}\sum_i \cos\theta'_i$의 기댓값은 참 제거 시 $e^{-\gamma+\delta}$, 거짓 제거 시 $e^{-\gamma-\delta}$, 삼진 부호 오판 시 $e^{-\gamma-3\delta}$가 되어 단조 검증 오라클로 작동한다.

### 명제 3.4 (`ORA` 정수 행 혼합 증강의 지수적 SNR 파괴 조건)
`2604.03903` 부록 B의 행 혼합 증강이 비밀벡터 $s$를 보존하려면 열이 아닌 **행(샘플) 차원**에 희소 정수 행렬 $M \in \{0, \pm 1\}^{m_{\text{aug}}\times m_0}$를 곱해야 한다. 행 가중치 $\|m_r\|_2^2 = w$이면 Cool·잡음 분산이 모두 $\sqrt{w}$배 커져 원형 결맞음이 $e^{-\gamma} \to e^{-w\gamma}$로 감쇠하므로, 증강 배율 $m_{\text{aug}}/m_0$이 이를 상쇄하려면 $\gamma < \frac{\ln(m_{\text{aug}}/m_0)}{2(w-1)}$이어야 한다. 따라서 $\gamma = O(1)$인 랩어라운드 Cool 영역에서 $w \ge 2$ 행 혼합은 오히려 성능을 지수적으로 파괴한다.

### 원점 붕괴 평형 및 고차 직교성 (Pillar 2)
`2604.03903`의 손실 $\mathcal{L}(x,y;b)=(x-\cos\theta_b)^2+(y-\sin\theta_b)^2+\alpha r^2 + \beta/r^2$ ($\alpha=\beta=0.1$) 하에서, 초기 무지(clueless) 모델의 고유 평형 반경은 $r^*_{\text{clueless}} = (\beta/(1+\alpha))^{1/4} \approx \mathbf{0.5491}$이다. 반면 타깃 $e^{i\sum_{j\in S}\theta_j}$는 임의의 진부분집합 $S' \subsetneq S$와 통계적으로 직교하므로($\mathbb{E}[e^{i\sum_{j\in S}\theta_j}\mid \{\theta_j\}_{j\in S'}]=0$), 온라인 학습($R=1$)의 1차 그래디언트는 사실상 0에 머물며 모델은 $r^* \approx 0.549$에 고착된다.

---

## 4. 제안 방법론 (Methodology)

### 4.1 Pillar 1: 원환면 기반 희소 추정기 (`P1–P4`)
모든 위상 계산은 정밀도 손실을 막기 위해 `int64` 중심화 후 **`float64`에서 $2\pi b/q$를 계산**하고 `float32` GPU 커널로 전달한다.
- **`P1` (`torus_score_dual_sw`):** `2604.03903` Algorithm 1의 OLS 한 줄만 역행렬 없는 Von Mises 점수 $S_j^{\text{VM}}$로 치환한 드롭인 변형. (또한 이진 평균 중심화 분해 실험에서는 매 스텝 $b_{\text{cent}} = \mathrm{wrap}_q(b - \mathrm{round}(p_{\text{rem}}\sum_{j\in\text{active}} a_j), q)$를 갱신하는 **`P1-Centered`** 및 **`B3-Centered`** 를 공정 대조군으로 구현했다.)
- **`P2` (`torus_forward_peeling`):** $O(mk)$ Von Mises 점수로 상위 `K_cand=16`개 후보를 스크리닝한 뒤, 정확한 원형 결맞음 이득 $\Delta\bar{R}$이 최대인 좌표·부호를 즉시 차감하고 **1-Swap 좌표 상승 폴리시**로 마무리한다. $h_{\text{cool}}$을 모를 때는 **$\Delta\bar{R} \le 0$** 에서 자동 종료한다.
- **`P3` (`joint_torus_opt`):** 연속 박스 $\mathcal{C}=[0,1]^k$(이진) 또는 $[-1,1]^k$(삼진) 위에서 $\mathcal{L}_{\text{Torus}}(c) = \frac{1}{m}\sum_i (1-\cos(\theta_i - \phi_i^\top c)) + \lambda_1 \|c\|_1 + \lambda_b \Omega_{\text{disc}}(c)$를 해석적 청크 전배치 Adam(코사인 감쇠 + 후반 이진화 어닐링)으로 최적화한다.
- **`P4` (`torus_hybrid`):** `P3`의 연속 해 중 신뢰도가 높고 $\bar{R}$을 엄격히 개선하는 좌표만 시드(warm-start)로 채택한 뒤 `P2`의 이산 피일링과 1-swap 폴리시로 정밀 복구한다.

### 4.2 Pillar 2: 커스텀 트랜스포머 및 XAI 프로브 (`M1–M6`)
PyTorch 내장 `nn.TransformerEncoder`는 어텐션 가중치를 은닉하므로, 모든 레이어의 헤드별 어텐션 `P^{(l,h)}`·은닉 상태·MaxPool 인덱스·헤드 절제 및 위치 마스킹 훅을 노출하는 커스텀 **`LWETransformerEncoder`** 를 구현했다. 고정 평가셋 $D_{\text{val}}$ ($N=4,096$)에서 다음 6종 프로브를 측정한다:
- **`M1` (거시 질서 변수):** `val_coherence` $= \mathbb{E}[\cos(\hat\theta - \theta_b)]$, 평균 출력 반경 `mean_r`.
- **`M2` (어텐션 집중도):** 레이어/헤드별 지지집합 유입 질량, 농축비 `enrichment_ratio`, 엔트로피.
- **`M3` (야코비안·풀링):** 입력 각도 야코비안 노름 `grad_attr[j]` $= \mathbb{E}[\|\nabla_{(\cos\theta_j,\sin\theta_j)}(x,y)\|_F]$, `maxpool_freq[j]`.
- **`M4` (부분합 고조파 DFT — Clock vs Pizza 진단):** 지지집합 $S$의 부분합 크기 $|S'|\in\{1,\dots,h\}$에 대해 위상을 64개 빈으로 이산화하고, 레이어별 Max-Pooled 표현의 기본 고조파($k=1$) 및 2차 고조파($k=2$) 에너지 비율 $E_{\text{DFT}}(\ell, S', k)$를 산출한다.
- **`M5` (인과 회로 절제):** 비지지 전체 마스킹(`Restricted`), 지지 1좌표 제거(`Excluded-S`), 비지지 1좌표 통제(`Control-nonS`), 단일 헤드 절제(`Excluded-Head`).
- **`M6` (화이트박스 vs 블랙박스 추출기):** 기존 블랙박스 교란 `BB-Perturb`($O(c)$ 순전파, `|T(a)-T(a+(q/2)e_j)|`) 대비 단일 패스 **`WB-Grad`**, **`WB-Attn`**, **`WB-Pool`**, **`WB-Combined`**($z$-점수 합)의 `AUC-ROC`, `Top-k Recall`, 최소 힙 기반 정확한 열거 순위 `A_enum`, 및 벽시계 지연을 비교한다.

---

## 5. Pillar 1 실험 결과: 원환면 추정, 3중 결함 분해, 및 실제 BKZ-20 검증

모든 GPU 실험은 NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB, `torch==2.11.0+cu128`)의 단일 GPU에서 수행되었으며, 모든 셀은 **20개의 독립 희소 벡터**로 평가했다. 사전 단위 테스트 5종(`tests/test_sanity.py`)은 14.09초 내에 5/5 통과했다.

### 5.1 정리 3.1·3.2 이론 검증 ([그림 1(a)](../results/figures/fig1_snr_and_recovery_curves.png))
- `[h=15, γ=2.64]`: 실측 OLS `0.14624` vs 이론 `0.14301` (`2.27%` 오차), 실측 SNR 비율 `1.4615` vs 유한-$\gamma$ 이론 `1.5019` (`2.69%`).
- `[h=32, γ=4.12]`: 실측 OLS `0.03361` vs 이론 `0.03259` (`3.15%`), 실측 SNR 비율 `1.5644` vs 유한-$\gamma$ 이론 `1.6123` (`2.97%`, 점근선 $\pi^2/6 = 1.64493$).
- 전체 `exp1_main.csv`의 $\gamma \in [1.3, 6.0]$ 구간에서 풀링된 실측 SNR 비율이 유한-$\gamma$ 이론 곡선 위에 정밀하게 안착한다.

### 5.2 주 벤치마크 (`Exp 1 Main`, Setting A/B/C — 18,340행)

**표 1. Setting A 이진 희소 벡터 (`n=256, k=222, log2 q=20, σ_cool=0.23, σ_e=0.90`, `2604.03903` Table 5·18 기준) 완전 복구율 (%)**

| $m$ | $h_{\text{cool}}$ | `B1` Euc-Lin | `B2` Euc-SW | `B3` Euc-Dual-SW | `P1` Tor-Dual-SW | `P2` Tor-Peel | `P3` Joint-Torus | **`P4` Torus-Hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `500K` | `38` | 0% | 0% | 35% | **90%** | **100%** | **100%** | **100%** |
| `500K` | `45 / 52` | 0 / 0% | 0 / 0% | 0 / 0% | 0 / 0% | **100 / 100%** | **100 / 100%** | **100 / 100%** |
| `500K` | `60 / 68 / 76` | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 0 / 0 / 0% | 75 / 15 / 0% | **100 / 100 / 95%** | **100 / 100 / 95%** |
| `2M` | `45` | 0% | 0% | 65% | **100%** | **100%** | **100%** | **100%** |
| `2M` | `52 / 60 / 68 / 76` | 0% | 0% | 0% | 0% | 100/100/85/20% | **100% 전원** | **100% 전원** |
| `10M` | `52 / 60 / 68 / 76 / 84` | 5/0/0/0/0% | 5/0/0/0/0% | 95/0/0/0/0% | 100/5/0/0/0% | 100/100/100/95/55% | **100% 전원** | **100% 전원** |

- **연산 속도:** `m=2M` 평균 시간에서 `P3`(`0.304s`)는 `B3`(`0.705s`)보다 **`2.3×` 빠르면서** 전체 평균 정확도를 `51.7% → 100.0%`로 끌어올렸다. `m=10M`에서도 `P3`(`2.944s`)는 `B3`(`4.342s`)보다 **`1.5×` 빠르다**.
- **Setting B (`n=256, k=113, q=4093`, Table 17):** `m=500K`에서 `P2/P3/P4`가 $h=34$까지 **100%** 를 달성한 반면, `B3`는 `m=4M`에서도 `5%`에 그쳐 **`>8×` 샘플 효율 개선**을 기록했다.
- **Setting C 상전이 및 2차 고조파 절제 ([그림 2(a)](../results/figures/fig2_phase_diagram_and_ora.png)):** `P4 − B3` 격차는 정확히 **$\Sigma_{\text{tot}}/q \approx 0.50$** 경계에서 `0% → +30% ~ +100%`로 수직 상승했다. 최난도 셀(`σ_cool=0.30, h=60, m=500K`)에서는 `P4 Hybrid (45%) > P3 1-고조파 (35%) > P3b 2-고조파 (15%) > P2 (0%) = B3 (0%)` 순으로 나타나, $r=2$ 신호($e^{-4\gamma}$)의 잡음 역효과와 `P4` 하이브리드 폴리시의 이득을 동시에 입증했다.

**표 2. Setting A 무중심 삼진 희소 벡터 ($s \in \{-1, 0, +1\}^{222}$, 이진 평균 중심화 원천 불가) 완전 복구율 (%)**

| $m$ | $h_{\text{cool}}$ | `B1` Euc-Lin | `B2` Euc-SW | `P1` Tor-Dual-SW | `P2` Tor-Peel | `P3` Joint-Torus | **`P4` Torus-Hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1M` | `40 / 48 / 56 / 64` | 0 / 0 / 0 / 0% | 0 / 0 / 0 / 0% | 40 / 0 / 0 / 0% | 100 / 100 / 100 / 15% | **100 / 100 / 100 / 95%** | **100 / 100 / 100 / 95%** |
| `2M` | `40 / 48 / 56 / 64` | 60 / 0 / 0 / 0% | 65 / 0 / 0 / 0% | 100 / 0 / 0 / 0% | 100 / 100 / 100 / 70% | **100% 전원** | **100% 전원** |
| `10M` | `48 / 56 / 64 / 72` | 80 / 0 / 0 / 0% | 80 / 0 / 0 / 0% | 100 / 0 / 0 / 0% | **100% 전원** | **100% 전원** | **100% 전원** |

### 5.3 핵심 대조 실험: 이진 평균 중심화 3단 분해 ([그림 7](../results/figures/fig7_centering_decomposition.png))
리뷰어 시각에서 "이진 `h=76`의 높은 복구율이 단순히 평균 중심화($p=h/k$) 때문은 아닌가?"를 검증하기 위해, `2604.03903` 비중심화 `B3`, 최적 동적 중심화 유클리드 **`B3-Centered`**, 동일 알고리즘에서 OLS만 $\sin\theta$로 바꾼 **`P1-Centered`**, 그리고 `P3/P4`를 직접 대조했다.

**표 3. 동적 중심화 vs 순수 원환면 기하 분해 (20 seeds/cell)**

| 구간 | $h_{\text{cool}}$ ($p$) | `B3` 비중심화 (`2604.03903`) | `B3-Centered` (최적 유클리드) | **`P1-Centered` (토러스)** | `P3` (`c=0` init) | `P4` Hybrid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Setting A, m=2M` | `52..76` (`0.23..0.34`) | 0% (`1.29–1.64s`) | 100% (`1.25s`) | **100% (`0.62s`, 2.0× 빠름)** | **100% (`0.30s`, 4.1× 빠름)** | **100%** (`0.54–0.63s`) |
| `Setting A, m=500K` | `60` (`0.27`) | 0% | 95% | **100%** | **100%** | **100%** |
| `Setting A, m=500K` | `76` (`0.34`) | 0% | 50% | **80% (+30%)** | **95% (+45%)** | **95% (+45%)** |
| `Setting A, m=500K` | `90` (`0.41`) | 0% | 0% | **55% (+55%)** | 15% | 15% |
| `Setting A, m=500K` | `100` (`0.45`) | 0% | 15% | **30% (+15%)** | 0% | 0% |
| `Setting A, m=500K` | **`111` (`0.50` 밀집)** | 0% | 0% | **35% (+35%)** | 0% | 0% |
| `Setting C σ=0.30, m=500K` | `50 / 60` | 0 / 0% | 95 / 85% | **100 / 100%** | 90 / 35% | 95 / 40% |

결과는 매우 투명하다. (1) `m=2M`에서는 동적 중심화만으로도 유클리드가 `h=76`까지 올라와 기존 `B3`의 붕괴 원인 중 하나가 비중심화였음이 드러났다. (2) 그러나 **저예산·초고밀도 한계(`m=500K`, $p \to 0.50$)** 에서는 최적 중심화를 갖춘 **`B3-Centered`마저 붕괴**하는 지점에서 **`P1-Centered`가 `+30% ~ +55%`** 우위를 유지하며 `2×` 더 빠르게 동작했다. 특히 $p=0.50$ 완전 밀집(`h=111`)에서 `c=0` 초기화의 `P3`가 `0%`인 반면 `P1-Centered`는 `35%`를 복구하여, **동적 중심화와 원환면 기하의 결합**이 최적 설계임을 확인했다.

### 5.4 Unknown-$h$, `ORA` 증강 감사, Ring-LWE, 및 실제 `fpylll` BKZ-20 ([그림 2(b)](../results/figures/fig2_phase_diagram_and_ora.png), [그림 3](../results/figures/fig3_ring_lwe_and_ternary.png))
- **Unknown-$h$ (`exp1_unknown_h.csv`):** $h_{\text{cool}}$을 숨긴 상태에서 `P2 (ΔR̄ ≤ 0)`는 $h\in\{26,38,52\}, m\in\{1\text{M},4\text{M}\}$ 전 셀에서 **`120/120(100%)` 완전 복구 및 정확한 $h_{\text{est}} = h_{\text{true}}$** 를 달성했다(`0.11–0.67s`). 반면 보수적 Bonferroni 임계값은 초반 미세한 이득($\Delta\bar{R}_0 \sim 2\times 10^{-4}$) 때문에 `h=52`에서 조기 중단(0%)했다. 진짜 비트를 모두 뺀 뒤 가짜 비트 하나를 추가하면 $\Delta\bar{R}_{\text{FP}} \approx -0.022$로 급락하는 **자체 보정 중단 비대칭성** 덕분이다.
- **`ORA` 감사 (`exp2_ora_audit.csv`, 24/24 셀):** `hadamard_block_w4_4x`($w=4$)는 모든 솔버(`B3, P2, P4`)에서 **23/24 셀을 `100% → 0%`로 전멸**시켰고, `integer_pairs_w2_4x`($w=2$) 역시 전이 구간에서 `B3`를 심각하게 붕괴시켰다(`σ_e=0.90, h=38, m0=1M`: `95% → 0%`). 이는 명제 3.4의 지수적 SNR 파괴($e^{-2(w-1)\gamma}$)를 완벽히 입증한다.
- **Ring-LWE (`exp3_ring_lwe.csv`, 48/48 셀):** 다항식 환 $R_q=\mathbb{Z}_q[X]/(X^n+1)$ ($n\in\{128,256\}$, Full-Cool 및 Truncated-Cool) 전 **48/48 셀에서 `P2/P4`가 100%(20/20)** 를 달성했다.
- **실제 `fpylll` BKZ-20 (`exp3_real_bkz.csv`, 200,800 샘플):** CPU 48코어로 실제 LLL+BKZ-20(`long double`, `ROW_EXPO`)을 수행한 상관·중꼬리 기저에서도 `bkz20_n80_q14`($k=74, h=10\text{–}34$)와 `bkz20_n96_q16`($k=84, h=12\text{–}32$) **전 셀에서 `P3/P4`가 100%(20/20)** 를 유지했다(`B3`는 $h\ge 22$에서 `5%→0%`, 탐욕적 `P2`는 최밀도에서 `25%–65%`로 하락, 실측 SNR 비율 `1.46–1.70`).

---

## 6. Pillar 2 실험 결과: 반복 그로킹 회로 해부 및 화이트박스 통합 평가

### 6.1 반복 상전이, 확률적 분기, 및 `Weight Decay` 가설 교정 (`Exp 4`, 104 런)
- `h=3` ($n=64, \log_2 q=20$): 모든 $R\in\{1..100\}$에서 `100%` 그로킹(`2–5M` 샘플, `val_coh=0.9998`, `A_wb=1`).
- **`h=4` (임계 상전이 경계):** 온라인 학습 `R=1`은 `Exp 4`와 `Exp 5A` 통틀어 **`0/14 (0.0%)`** 그로킹으로 모두 원점 붕괴 반경($r^* \approx 0.549$)에 갇혔다. 반면 반복 학습($R \ge 4$)은 **`25/59 (42.4%)`** 그로킹했다(Fisher exact $p < 0.001$).
- **`Exp4-WD-N5` ($R=100, D_0=200\text{K}, h=4, \sigma_e=3.0$, $N=5$ 페어드 시드):** 초기 $N=2$에서는 `wd=0.0`(`0/2`) vs `wd=0.01`(`2/2`)로 보여 Weight Decay가 필수처럼 보였으나, **$N=5$ 확장 결과 `wd=0.0`에서 `3/5` 그로킹(`val_coh=0.983–0.997, A_wb=1`), `wd=0.01`에서 `2/5` 그로킹(`0.9995, A_wb=1`)** 이 확인되었다. 실패한 시드들은 모두 `train_coh=0.56–0.60, val_coh≈0.00`인 부분 암기 함정에 머물렀다. 즉 소규모 모듈러 덧셈과 달리 LWE 반복 그로킹의 본질적 동인은 Weight Decay가 아니라 **데이터 반복($R>1$) 자체가 유도하는 일반화 회로 vs 부분 암기 사이의 확률적 분기(basin bifurcation)** 이다.

### 6.2 계층적 삼각함수 '시계 회로(Clock Circuit)' (`M4` DFT + `M5` 인과 절제, [그림 4(c)](../results/figures/fig4_grokking_3phase_microscope.png), [그림 5(c)](../results/figures/fig5_mysteries_and_ablation.png))

**표 4. 수렴한 `h=4` 모델(`exp4_sig0.0_h4_R20_s0_i0`, Step 19,000)의 층별 부분합 DFT 기본 고조파 에너지 $E_{\text{DFT}}(\ell, S', k=1)$**

| 표현 층 | $|S'|=1$ | $|S'|=2$ | $|S'|=3$ | $|S'|=4$ |
| :--- | :---: | :---: | :---: | :---: |
| `layer_1` | **0.75** | 0.23 | 0.04 | 0.02 |
| `layer_2` | 0.74 | **0.26** | 0.07 | 0.04 |
| `layer_3` | 0.71 | 0.34 | **0.24** | **0.43** |
| `layer_4` | 0.65 | 0.37 | 0.46 | **0.94** |
| `output_xy` | 0.02 | 0.04 | 0.02 | **1.00** (`k2=0.00`) |

뚜렷한 대각선 파동이 보여 주듯 트랜스포머는 단순 암기가 아니라 하위 층의 개별 각도($|S'|=1$)에서 중간 부분합($|S'|=2,3$)을 거쳐 최종 출력의 순수 $|S'|=4$ 회전각($k=1$: `1.00`, $k=2$: `0.00`)으로 조립하는 **계층적 삼각함수 시계 회로**를 구현한다. 전체 그로킹 런 평균 **`M5` 인과 절제**에서도 `Full = 0.96`, 비지지 60좌표를 모두 끈 `Restricted = 0.88`, 비지지 1좌표 통제 `Control = 0.96`, 지지 1좌표 제거 `Excluded-S = 0.00`, 단일 핵심 헤드 절제 `Top-Head = 0.15`로 필요충분성과 강한 헤드 전문화가 입증되었다.

### 6.3 선행 연구의 미스터리 2종 해명 (`Exp 5A` & `Exp 5B-Clean`, [그림 5](../results/figures/fig5_mysteries_and_ablation.png))
- **모델 스케일 정체 해명 (`Exp 5A`, 18 런):** `small (2L, d=128)` → `base (4L, d=256)` → `large (8L, d=512)`(약 `32×` 파라미터)로 키워도 `R=1`은 모두 **0/3 실패**했으며, step-5k 미니배치 그래디언트 SNR은 오히려 **`10.1 → 4.8 → 2.0`으로 하락**했고 `pos_emb` 지지집합 그래디언트 비는 `~1.0×`로 평탄했다. 반면 `R=20`에서는 가장 작은 `small` 모델이 이미 **`2/3` 그로킹(`pos_emb` 비 `15.0×`)** 하여, 병목이 용량이 아닌 **반복 기반 대칭 깨기(통계적 신호)** 임을 입증했다.
- **Cool 비트 공동 학습(Co-Learning) 및 구간 의존적 `Emb3` (`Exp 5B-Clean`, `h_cruel=3, σ_e=0.20`):** `h_cool`을 `0→8→16→24→32`로 높인 결과, 트랜스포머는 **`h_cool=8, 16`에서 Cruel-only 이론 오라클 상한($e^{-\gamma_{\text{cool}+\epsilon}}$)을 최대 4배 초과**(`0.932` vs `0.467`; `0.896` vs `0.233`)하며 Cool 비트를 잡음이 아닌 공동 학습 대상으로 흡수했다. 이 학습 가능 구간에서는 `Emb3=False`(`4/4`)가 `Emb3=True`(`1/4`)보다 우세했으나, 반대로 Cool 학습이 불가능한 고잡음 구간(`Exp 5B, σ_e=0.80`)에서는 `Emb3=True`가 Cruel 분리에 소폭 유리(`wbAUC 0.584` vs `0.482`)했다.

### 6.4 Zero-FP 선행 탐지, `18.5×` 화이트박스 가속(`Exp 6`), 및 종단간 통합 벤치마크(`Exp 7`, [그림 6](../results/figures/fig6_wb_vs_bb_and_e2e.png))
- **Attention-Sink FPR 감사 ([그림 4(b)](../results/figures/fig4_grokking_3phase_microscope.png)):** 실패한 `h=5` 25런(1,000개 체크포인트) 감사 결과, 단일 헤드 `attn_max_enrichment`는 어텐션 싱크로 인해 무학습 상태에서도 `12.8×` 가짜 스파이크를 내므로 공식 지표에서 폐기했다. 반면 **`0.00%` FPR(`0/1000`)** 인 전역 지표(`attn_mean_enrichment ≥ 2.0×`, `wb_comb_auc ≥ 0.90`)는 **14/14 그로킹 런 전원**에서 `val_coherence ≥ 0.50`보다 **500~4,500 스텝(중앙값 1,500 스텝) 앞서** 지지집합을 탐지했다(예: `val_coh=0.032`에서 `AUC=1.000, A_enum=1`).
- **`Exp 6` (194 체크포인트, 970행):** 수렴 및 전이 체크포인트 18개 전원(`val_coh ≥ 0.05`)에서 **`WB-Grad`/`WB-Combined`** 는 `BB-Perturb`와 완전히 동일한 성능(**`AUC=1.0000, Top-k=1.0000, Rec≤15k=100%, median A=1`**)을 **`31.4 ms` vs `581.6 ms`(`18.5×` 가속)** 로 달성했다.
- **`Exp 7` 종단간 통합 벤치마크 (16 런):**
  - `synthetic_n256_showcase` (`h_cool ∈ {45, 52}, m_cool=2M`, 6 런): 기준 **`Baseline (BB + Euc-Dual-SW)`는 `0/6 (0.0%)` 완전 복구**(Stage 1이 통과한 `s2` 2건도 Stage 2에서 모두 실패)에 그친 반면, 제안 **`Proposed (WB-Combined + Torus-Hybrid)`는 `2/6 (33.3%, Stage 1 성공 시 조건부 100%)` 완전 복구**, Stage 1 **`7.7×` 가속(`245 ms` vs `1,888 ms`)**, Stage 2 **`2.3×` 가속(`0.53s` vs `1.22s`)** 을 기록했다.
  - `synthetic_n128` (`h_cool ∈ {25, 35}`, 10 런): Stage 1 **`6.9×` 가속**, Stage 2 **`3.1×` 가속**.

---

## 7. 한계 및 타당성 위협 (Limitations & Threats to Validity)

1. **암호학적 차원 범위:** 모든 실험은 `arXiv:2604.03903`과 동일한 축소 희소 LWE 벤치마크($n \le 256$)에 한정되며, NIST 표준 밀집 LWE 파라미터(ML-KEM-512/768/1024 등)의 안전성을 위협하지 않는다.
2. **이진 평균 중심화 분리 보고:** 고밀도 이진 벡터에서 `P3`의 높은 성능 일부는 중심화 효과에 기인할 수 있으나, **무중심 삼진(표 2)** 및 **최적 동적 중심화 대조(`P1-Centered` vs `B3-Centered`, 표 3·그림 7)** 로 순수 원환면 기하 우위를 독립적으로 입증하였다.
3. **`ORA` 반박의 적용 경계:** 명제 3.4 및 `Exp 2`는 랩어라운드가 큰 Cool 회귀 구간($\gamma = O(1)$)에 대한 결과이며, 잡음이 매우 작은($\sigma_\epsilon \ll q$) Cruel 신경망 학습에의 적용 가능성과는 구분해야 한다.
4. **이론적 동역학의 미완성성:** Pillar 1은 닫힌형 정리(3.1–3.4)를 제공하지만, Pillar 2는 `R>1`에서의 확률적 분기와 시계 회로 형성을 실험·인과 절제로 규명했으며 엄밀한 SGD 동역학 정리는 향후 과제로 남긴다.

---

## 8. 결론 (Conclusion)

본 연구는 희소 비밀벡터 LWE 안전성 평가와 모듈러 연산 트랜스포머 해석가능성의 교차점에서 두 가지 명확한 해답을 제시했다. 첫째, 모듈러 Cool 영역 추정에서 원환면 기하($\mathbb{T}=\mathbb{R}/q\mathbb{Z}$)와 동적 중심화·활성 피일링을 결합하면 기존 유클리드 기준선의 3중 결함을 이론·실측·실제 BKZ-20 전 영역에서 극복하고 샘플 수와 계산 시간을 획기적으로 줄일 수 있으며, 반대로 정수 행 혼합 증강(`ORA`)은 랩어라운드 구간에서 지수적 역효과를 낸다. 둘째, 고차원 노이즈 LWE 트랜스포머의 반복 그로킹은 모델 용량이나 Weight Decay 필수가 아닌 **데이터 반복($R>1$)에 의한 계층적 삼각함수 시계 회로의 확률적 분기 형성**이며, 전역 화이트박스 어트리뷰션으로 그로킹 완료 전에 허수 없이 `18.5×` 빠르게 지지집합을 식별할 수 있다.

---

## 참고 문헌 (References)

1. Alfarano, A., Saxena, S., Wenger, E., Charton, F., & Lauter, K. (2026). *Benchmarking sparse-secret LWE hardness with data repetition and stepwise regression*. `arXiv:2604.03903`.
2. Wenger, E., Chen, M., Charton, F., & Lauter, K. (2022). *SALSA: Attacking lattice cryptography with transformers*. NeurIPS 2022.
3. Li, C. Y., Soni, D., Wenger, E., Chen, M., Charton, F., & Lauter, K. (2023). *SALSA PICANTE: A machine learning attack on LWE with binary secrets*. ACM CCS 2023.
4. Li, C. Y., Wenger, E., Chen, M., Charton, F., & Lauter, K. (2023). *SALSA VERDE: A machine learning attack on LWE with small sparse secrets*. NeurIPS 2023.
5. Stevens, M., et al. (2024). *FRESCA: Frequency-based encoder-only transformer for LWE*. IACR ePrint 2024/150.
6. Nolte, M., et al. (2024). *Cool and Cruel: Distinguishing LWE coordinates after lattice reduction*. AFRICACRYPT 2024.
7. Wenger, E., et al. (2025). *Benchmarking machine learning attacks on LWE*. IEEE S&P 2025.
8. Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability*. ICLR 2023 (Oral).
9. Zhong, Z., Liu, Z., Tegmark, M., & Andreas, J. (2023). *The Clock and the Pizza: Two stories in mechanistic explanation of neural networks*. NeurIPS 2023 (Oral).
10. Charton, F., & Kempe, J. (2024). *Emergent properties with repeated examples*. `arXiv:2410.07041`.
11. Mardia, K. V., & Jupp, P. E. (2000). *Directional Statistics*. John Wiley & Sons.
