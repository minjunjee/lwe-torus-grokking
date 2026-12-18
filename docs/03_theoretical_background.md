# 3. 이론적 배경 및 수학적 증명 (Theoretical Background & Proofs)

본 문서는 Pillar 1(원환면 Cool-bit 회귀)과 Pillar 2(반복 학습 Grokking XAI)의 모든 알고리즘과 실험 가설을 뒷받침하는 **엄밀한 수학적 정식화와 증명**을 수록합니다.

---

## 3.1 LWE, Ring-LWE 및 BKZ 축소 후 Cool/Cruel 통계 모델

### 정의 3.1 (LWE 및 축소 LWE)
차원 $n \in \mathbb{N}$, 모듈러스 $q \ge 2$, 비밀키 $s \in \mathcal{S}^n$ ($\mathcal{S} = \{0, 1\}$ 이진 또는 $\{-1, 0, +1\}$ 삼진, 해밍 무게 $h = \|s\|_0$)에 대해 LWE 샘플은
$$a_i \sim \mathrm{Unif}(\mathbb{Z}_q^n), \qquad b_i \equiv \langle a_i, s \rangle + \epsilon_i \pmod{q}$$
으로 생성됩니다($\epsilon_i \sim \mathcal{D}_{\mathbb{Z}, \sigma_0}$, 통상 $\sigma_0 \approx 3.0\text{–}3.2$).

도청된 $4n$개 샘플에서 부분행렬 $A \in \mathbb{Z}_q^{m \times n}$를 추출해 임베딩 격자 $\Lambda = \begin{bmatrix} q I_m & 0 \\ A & \omega I_n \end{bmatrix}$에 BKZ 축소를 수행하면 정수 선형변환 행렬 $R$을 얻고, 변환된 축소 샘플 $(a'_i, b'_i) = ((RA)_i, (Rb)_i \bmod q)$는 동일한 비밀키 $s$를 만족하면서 다음 블록 구조를 가집니다(`2604.03903` Appendix A–B):
- **Cruel 영역** ($j \in \{1, \dots, c\}$): $a'_{ij} \approx \mathrm{Unif}([-q/2, q/2))$, 분산 $\approx q^2/12$.
- **Cool 영역** ($j \in \{c+1, \dots, n\}$, 크기 $k = n-c$): $a'_{ij} \approx \mathcal{N}_{\mathbb{Z}}(0, \sigma_{\text{cool}}^2)$, 여기서 $\sigma_{\text{cool}} = \alpha_{\text{cool}} \frac{q}{\sqrt{12}}$ ($\alpha_{\text{cool}} \in [0.15, 0.30]$).
- **증폭된 잡음**: $\epsilon'_i = (R\epsilon)_i \approx \mathcal{N}_{\mathbb{Z}}(0, \sigma_\epsilon^2)$, 여기서 $\sigma_\epsilon = \alpha_\epsilon \frac{q}{\sqrt{12}}$ ($\alpha_\epsilon \in [0.70, 0.90]$).
- **열 비상관성**: 서로 다른 열 간 평균 절대 상관 $\rho \le 1.05\%$.

### 정의 3.2 (Ring-LWE 구조화 변형)
다항식 환 $R_q = \mathbb{Z}_q[X]/(X^n + 1)$ ($n$은 2의 거듭제곱)에서 비밀 다항식 $s(X) \in R_q$와 공개 다항식 $a(X) \in R_q$의 곱 $a(X)s(X) + \epsilon(X) \bmod (X^n + 1, q)$는 **반순환(negacyclic) 행렬** $\mathrm{rot}(a) \in \mathbb{Z}_q^{n \times n}$의 행들로 표현됩니다.
- 단일 Ring-LWE 샘플 1쌍 $(a(X), b(X))$이 $n$개의 LWE 방정식을 제공하며, 특히 **Cool-bit 단계**에서 행렬 $A_{\text{cool}}$의 행들 간 반순환 대칭성(또는 회전된 비밀키 $X^r s(X)$에 대한 불변성)이 존재합니다.

---

## 3.2 Pillar 1 핵심 이론: 유클리드 $L_2$의 랩어라운드 붕괴와 원환면($\mathbb{T}$)의 $\frac{\pi^2}{6}$ SNR 우위

Cruel 비트 $s_{\text{cruel}}$을 알고 제거한 뒤의 Cool 영역 문제를 고려합니다($k = n - c$):
$$Z_i := \sum_{j=1}^k a_{ij} s_j + \epsilon_i \in \mathbb{R}, \qquad y_i := \mathrm{wrap}_q(Z_i) \in \left[-\frac{q}{2}, \frac{q}{2}\right),$$
여기서 $\mathrm{wrap}_q(z) := ((z + q/2) \bmod q) - q/2$는 중심화된 모듈러 나머지입니다.
$a_{ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{cool}}^2)$, $\epsilon_i \sim \mathcal{N}(0, \sigma_\epsilon^2)$로 근사하면, 래핑 전 전체 합 $Z_i$는 다음 분산을 갖는 중심 가우시안을 따릅니다:
$$\Sigma_{\text{tot}}^2 := h_{\text{cool}} \sigma_{\text{cool}}^2 + \sigma_\epsilon^2, \qquad \gamma := \frac{2\pi^2 \Sigma_{\text{tot}}^2}{q^2}, \qquad \delta := \frac{2\pi^2 \sigma_{\text{cool}}^2}{q^2}.$$

### 정리 3.1 (유클리드 OLS 계수의 정확한 랩어라운드 감쇠 법칙)
중심화된 톱니바퀴 함수 $\mathrm{wrap}_q(Z)$에 대해 유클리드 상관(및 비상관 극한에서의 OLS 추정량 $\hat{c}_j^{\text{OLS}} = \frac{\mathbb{E}[a_j y]}{\mathbb{E}[a_j^2]}$)의 정확한 기댓값은 다음과 같다:
$$\mathbb{E}\!\left[\hat{c}_j^{\text{OLS}}\right] = s_j \cdot \kappa_{\text{OLS}}(\gamma), \qquad \kappa_{\text{OLS}}(\gamma) := 2 \sum_{r=1}^{\infty} (-1)^{r-1} \exp(-r^2 \gamma).$$

#### 증명
중심화된 톱니바퀴 함수 $\mathrm{wrap}_q(Z)$의 정확한 푸리에 급수 전개는 ($Z \notin (q/2 + q\mathbb{Z})$에서)
$$\mathrm{wrap}_q(Z) = \frac{q}{\pi} \sum_{r=1}^{\infty} \frac{(-1)^{r-1}}{r} \sin\!\left(\frac{2\pi r Z}{q}\right)$$
이다. 고정된 $r \ge 1$과 $\omega_r := \frac{2\pi r}{q}$에 대해, $Z = s_j a_j + Z_{-j}$ ($a_j \perp Z_{-j}$)로 분해하면:
$$\mathbb{E}\!\left[a_j \sin(\omega_r Z)\right] = \mathrm{Im}\!\left(\mathbb{E}\!\left[e^{i\omega_r Z_{-j}}\right] \cdot \mathbb{E}\!\left[a_j e^{i\omega_r s_j a_j}\right]\right).$$
가우시안 특성함수 $\mathbb{E}[e^{i t a_j}] = e^{-\frac{1}{2} t^2 \sigma_{\text{cool}}^2}$를 $t$에 대해 미분하면 $\mathbb{E}[a_j e^{i t a_j}] = i t \sigma_{\text{cool}}^2 e^{-\frac{1}{2} t^2 \sigma_{\text{cool}}^2}$이고, $\mathbb{E}[e^{i \omega_r Z_{-j}}] = e^{-\frac{1}{2}\omega_r^2 (\Sigma_{\text{tot}}^2 - s_j^2 \sigma_{\text{cool}}^2)}$이므로 두 지수가 정확히 합쳐져
$$\mathbb{E}\!\left[a_j \sin(\omega_r Z)\right] = \omega_r s_j \sigma_{\text{cool}}^2 \exp\!\left(-\frac{1}{2}\omega_r^2 \Sigma_{\text{tot}}^2\right) = \frac{2\pi r}{q} s_j \sigma_{\text{cool}}^2 e^{-r^2 \gamma}$$
를 얻는다. (이는 Stein 보조정리 $\mathbb{E}[a_j g(Z)] = \mathrm{Cov}(a_j, Z)\mathbb{E}[g'(Z)]$와 정확히 일치한다.) 이제 푸리에 급수의 각 항에 $\frac{q}{\pi} \frac{(-1)^{r-1}}{r}$을 곱해 합하면 $r$과 $q/\pi$가 소거되어
$$\mathbb{E}[a_j y] = s_j \sigma_{\text{cool}}^2 \cdot 2 \sum_{r=1}^{\infty} (-1)^{r-1} e^{-r^2 \gamma}$$
가 성립한다. 양변을 $\mathbb{E}[a_j^2] = \sigma_{\text{cool}}^2$로 나누면 증명이 완료된다. $\blacksquare$

> **수치적 의미 (`2604.03903` Table 5, $n=256, \log_2 q=20$ 적용)**:
> $\sigma_{\text{cool}} = 0.0664 q$, $\sigma_\epsilon = 0.2598 q$에서 $h_{\text{cool}} = 52$이면 $\Sigma_{\text{tot}} = 0.545 q$, $\gamma = 5.86$, 따라서 $\kappa_{\text{OLS}}(\gamma) \approx 2 e^{-5.86} \approx \mathbf{0.0057}$로 **신호 진폭이 99.4% 이상 소멸**합니다!

---

### 정리 3.2 (원환면 Von Mises 점수의 $\frac{\pi^2}{6} \approx 1.645\times$ 점근적 SNR 우위)
각도 관측치 $\theta_i := \frac{2\pi b_i}{q} \in [-\pi, \pi)$에 대한 원환면 1차 고조파(Von Mises) 우도 $\mathcal{L}_{\text{Torus}}(c) := \frac{1}{m}\sum_{i=1}^m \cos\!\left(\frac{2\pi (b_i - a_i^\top c)}{q}\right)$의 원점($c=0$) 그래디언트(Von Mises 점수 통계량)를
$$S_j^{\text{VM}} := \frac{1}{m} \sum_{i=1}^m a_{ij} \sin\!\left(\frac{2\pi b_i}{q}\right)$$
로 정의하자. 랩어라운드 영역($\gamma \gtrsim 2$, 즉 $\Sigma_{\text{tot}} \gtrsim 0.32 q$)에서 단일 샘플당 신호대잡음비 $\mathrm{SNR}(T) := \frac{(\mathbb{E}[T \mid s_j=1])^2}{\mathrm{Var}(T \mid s_j=0)}$는 다음을 만족한다:
1. **유클리드 상관 통계량** $T_j^{\text{Euc}} = \frac{1}{m}\sum_i a_{ij} y_i$:
   $$\mathrm{SNR}_{\text{Euc}} = \frac{(2\sigma_{\text{cool}}^2 e^{-\gamma})^2}{\sigma_{\text{cool}}^2 (q^2/12)} \left(1 + O(e^{-3\gamma})\right) = \frac{48 \sigma_{\text{cool}}^2}{q^2} e^{-2\gamma} \left(1 + O(e^{-3\gamma})\right).$$
2. **원환면 Von Mises 점수 통계량** $S_j^{\text{VM}}$:
   $$\mathrm{SNR}_{\text{VM}} = \frac{\left(\frac{2\pi}{q}\sigma_{\text{cool}}^2 e^{-\gamma}\right)^2}{\frac{1}{2}\sigma_{\text{cool}}^2} \left(1 + O(e^{-4\gamma})\right) = \frac{8\pi^2 \sigma_{\text{cool}}^2}{q^2} e^{-2\gamma} \left(1 + O(e^{-4\gamma})\right).$$
3. **정확한 점근적 SNR 비율**:
   $$\lim_{\gamma \to \infty} \frac{\mathrm{SNR}_{\text{VM}}}{\mathrm{SNR}_{\text{Euc}}} = \frac{8\pi^2}{48} = \frac{\pi^2}{6} \approx \mathbf{1.64493}.$$
   즉, 동일한 신뢰수준에서 단일 비트 판별에 필요한 LWE 샘플 수가 **약 39.2%($1 - 6/\pi^2$) 이론적으로 감소**하며, 별도의 $(X^\top X)^{-1}$ 역행렬 계산으로 인한 유한 샘플 분산 증폭도 발생하지 않는다.

#### 증명
정리 3.1의 증명 중 $r=1$ 항에서 즉시 $\mathbb{E}[a_{ij} \sin(\frac{2\pi b_i}{q})] = \frac{2\pi}{q} s_j \sigma_{\text{cool}}^2 e^{-\gamma}$를 얻는다.
$s_j = 0$일 때 $a_{ij}$와 $b_i$는 독립이므로, $\mathrm{Var}(a_{ij} \sin\theta_i) = \mathbb{E}[a_{ij}^2] \mathbb{E}[\sin^2\theta_i] = \sigma_{\text{cool}}^2 \cdot \frac{1}{2}(1 - \mathbb{E}[\cos(2\theta_i)]) = \frac{1}{2}\sigma_{\text{cool}}^2 (1 - e^{-4\gamma})$.
반면 유클리드 통계량은 $s_j=0$일 때 $\mathrm{Var}(a_{ij} y_i) = \sigma_{\text{cool}}^2 \mathbb{E}[y_i^2]$. 톱니바퀴 푸리에 급수의 Parseval 항등식에서
$$\mathbb{E}[y_i^2] = \frac{q^2}{\pi^2} \sum_{r=1}^{\infty} \frac{1}{r^2} \mathbb{E}\!\left[\sin^2(\omega_r Z_i)\right] = \frac{q^2}{2\pi^2} \sum_{r=1}^{\infty} \frac{1 - e^{-4r^2\gamma}}{r^2} \xrightarrow{\gamma \to \infty} \frac{q^2}{2\pi^2} \cdot \frac{\pi^2}{6} = \frac{q^2}{12}$$
이다. 두 표현식의 비를 취하면 $\frac{8\pi^2 / q^2}{48 / q^2} = \frac{\pi^2}{6}$이 정확히 도출된다. $\blacksquare$

> **직관적 기하 해석**: 왜 유클리드 $y_i$가 원환면 $\sin\theta_i$보다 정확히 $\pi^2/6$배 손해를 보는가?
> 톱니바퀴 함수 $y_i = \frac{q}{\pi}(\sin\theta_i - \frac{1}{2}\sin 2\theta_i + \frac{1}{3}\sin 3\theta_i - \cdots)$는 랩어라운드 영역에서 신호가 **전부 $r=1$ 기본 고조파**에 몰려 있음에도($r \ge 2$ 신호는 $e^{-r^2\gamma}$로 사실상 $0$), 유클리드 내적은 고차 고조파 $r \ge 2$의 **순수 잡음 에너지** $\sum_{r=2}^\infty \frac{1}{r^2} = \frac{\pi^2}{6} - 1 \approx 64.5\%$를 그대로 분산에 떠안기 때문입니다! 원환면 $\sin\theta_i$는 $r=1$ 매칭 필터(matched filter)로서 불필요한 고차 톱니바퀴 잡음을 완벽히 제거합니다.

---

### 정리 3.3 (Forward Active-Peeling의 지수적 분산 붕괴 & 관측가능 원형 결맞음 오라클)
`2604.03903` Algorithm 1의 **후진 0-비트 제거(Backward Elimination)** 는 초반 $k - 2h_{\text{cool}}$ 단계 동안 $s_j = 0$인 열만 제거하므로 잔차 벡터 $b_{\text{primal}}$과 랩어라운드 분산 $\Sigma_{\text{tot}}^2$가 전혀 변하지 않는다.
반면, 각 단계에서 **활성 비트($s_{j^*} = \pm 1$)를 먼저 찾아 모듈러 차감**하는 **Torus Forward-Peeling** ($b^{(t+1)} \leftarrow (b^{(t)} - \hat{s}_{j^*} a_{:, j^*}) \bmod q$)을 적용하면:
1. **지수적 SNR 눈덩이 효과 (Variance-Collapse Cascade)**: 참 활성 비트 $t$개를 성공적으로 제거한 후 잔여 분산은 $\Sigma_t^2 = (h_{\text{cool}} - t)\sigma_{\text{cool}}^2 + \sigma_\epsilon^2$로 줄어, 남은 모든 활성 비트의 SNR이 매 단계마다 **곱셈 인자 $\exp(+2\delta) = \exp\!\left(+\frac{4\pi^2 \sigma_{\text{cool}}^2}{q^2}\right)$** 만큼 지수적으로 증폭된다:
   $$\mathrm{SNR}_{\text{VM}}(t) = \mathrm{SNR}_{\text{VM}}(0) \cdot \exp(2 t \delta).$$
   예컨대 $n=256, \log_2 q=20$ ($\delta = 0.087$)에서 단 15개 활성 비트만 벗겨내도 남은 비트들의 SNR은 $e^{30 \times 0.087} \approx \mathbf{13.6\times}$ 상승한다!
2. **관측가능 원형 결맞음 검증 오라클 (Observable Circular Coherence Oracle)**: 임의의 후보 차감 $b' = (b - \hat{s}_j a_{:,j}) \bmod q$에 대해 경험적 원형 결맞음(mean resultant length)을
   $$\bar{R}(b') := \frac{1}{m} \sum_{i=1}^m \cos\!\left(\frac{2\pi b'_i}{q}\right)$$
   로 정의하면, 기댓값은
   $$\mathbb{E}[\bar{R}(b')] = \begin{cases} e^{-\gamma} \cdot e^{+\delta} > e^{-\gamma} & \text{if } \hat{s}_j = s_j \in \{\pm 1\} \text{ (참 활성 비트 제거)} \\ e^{-\gamma} \cdot e^{-\delta} < e^{-\gamma} & \text{if } s_j = 0 \text{ (거짓 0-비트 오제거)} \\ e^{-\gamma} \cdot e^{-3\delta} \ll e^{-\gamma} & \text{if } \hat{s}_j = -s_j \text{ (삼진 부호 오판)} \end{cases}$$
   를 만족한다. 따라서 $\Delta \bar{R}_j(\hat{s}_j) := \bar{R}(b - \hat{s}_j a_{:,j}) - \bar{R}(b)$는 **비밀키 없이 데이터만으로** 각 후보 비트의 정오(및 삼진 부호)를 검증하는 단조 목적함수 역할을 한다.

### 명제 3.4 (Joint Continuous Torus Optimization의 이중 영역 지배성)
연속 완화 목적함수
$$\max_{c \in \mathcal{C}} \ \mathcal{L}_{\text{Torus}}(c) = \frac{1}{m} \sum_{i=1}^m \cos\!\left(\frac{2\pi (b_i - a_i^\top c)}{q}\right) - \lambda_{\text{sp}} \Omega(c)$$
($\mathcal{C} = [0, 1]^k$ 이진 또는 $[-1, 1]^k$ 삼진, $\Omega(c)$는 희소/이진 유도 정규화)는 다음 두 극한을 동시에 지배한다:
1. **저랩어라운드 영역 ($\|b - Ac\|_\infty \ll q/2$)**: 테일러 전개 $1 - \cos(2\pi r / q) = \frac{2\pi^2}{q^2} r^2 + O(r^4/q^4)$에 의해 정확히 **최적 동시(Joint) 유클리드 최소제곱법**으로 수렴한다.
2. **고랩어라운드 영역 ($\Sigma_{\text{tot}} \gtrsim 0.35 q$)**: 유클리드 OLS는 비랩어라운드 예측 $a_i^\top c$가 $y_i$의 분지 절단을 따라갈 수 없어 $\gamma$ 감쇠에 영구히 갇히지만, $\mathcal{L}_{\text{Torus}}(c)$는 $c \to s$로 접근함에 따라 잔차 $b_i - a_i^\top c$의 **모듈러 위상이 자동으로 언래핑(unwrapping)** 되어 국소 곡률(Hessian)이 $e^{-\gamma}$에서 $e^{-\gamma_\epsilon}$으로 최대 **수십~수백 배 선명해진다**.

---

## 3.3 `ORA` 준직교 블록 증강 (`2604.03903` Appendix B)의 수학적 성질

실제 BKZ 축소 샘플 $(A_{\text{red}}, b_{\text{red}}) = (RA, Rb) \in \mathbb{Z}_q^{m_0 \times n} \times \mathbb{Z}_q^{m_0}$로부터 블록 대각 행렬 $O = \mathrm{diag}(\Omega_1, \Omega_2)$를 왼쪽에 곱해 증강 샘플을 만들 때 — **잠깐, 원문 Appendix B Eq. (1)의 차원 표기를 주의 깊게 바로잡아야 합니다!**
- `2604.03903` p. 12는 $O = \mathrm{diag}(\Omega_1, \Omega_2)$에서 $\Omega_1 \in \mathbb{R}^{c\times c}$, $\Omega_2 \in \mathbb{R}^{(n-c)\times (n-c)}$라고 적었으나, 행렬곱 $O(RA)$가 비밀키 $s$를 보존하려면 $O$는 **샘플(행) 차원**에 작용하는 **정수 행렬** $M \in \mathbb{Z}^{m_{\text{aug}} \times m_0}$이어야 합니다! (열 차원에 곱하면 비밀키 $s$가 바뀌어 버림!)
- 즉, **실제로 비밀키 $s$를 보존하는 유효한 준직교 샘플 조합 증강**은:
  1. 각 행이 작은 정수 계수 $\{0, \pm 1\}$ (또는 희소 직교 블록, 예: 크기 $d_b = 2, 4$의 Hadamard/부호-직교 조합 $M_b \in \{\pm 1\}^{d_b \times d_b}$)를 갖는 희소 행렬 $M$으로 행들을 선형결합 $(M A_{\text{red}}, M b_{\text{red}} \bmod q)$하는 것입니다!
  2. 이 경우 행 결합 가중치 $\|m_r\|_2^2 = w$이면 Cool 분산과 잡음 분산이 모두 $\sqrt{w}$배 커집니다($\sigma'_{\text{cool}} = \sqrt{w}\sigma_{\text{cool}}$, $\sigma'_\epsilon = \sqrt{w}\sigma_\epsilon$).
  3. **결정적 이론 통찰**: $w=2$ (두 행의 합/차 $a_1 \pm a_2$)만 써도 $\Sigma_{\text{tot}}^2$가 **2배**가 되어 $\gamma \to 2\gamma$, 즉 $e^{-2\gamma}$ SNR이 **제곱으로 급감**할 수 있습니다! 단, **모듈러 분산이 아직 작아 $\gamma$가 작은 영역**이나 **트랜스포머의 Cruel-bit 일반화 증강**에서는 중복 없는 새 조합을 공짜로 공급하는 효과가 분산 증가 페널티를 이길 수 있습니다.
  - 바로 이것이 `2604.03903` Appendix B의 미분석 아이디어를 **엄밀하게 비판·정량 검증**하는 최고의 학술적 포인트입니다! (심지어 원문 Eq. (1)의 행/열 차원 혼동과 정수성 제약까지 명확히 교정할 수 있습니다!)

---

## 3.4 Pillar 2 이론적 배경: 각도 임베딩 LWE 트랜스포머의 반복 학습($R$) Grokking 메커니즘

### 1. 원점 붕괴 평형(Origin-Collapse Equilibrium, `2604.03903` App. D)
모델이 아직 모듈러 내적을 배우지 못한 무지(clueless) 단계에서 예측 벡터 $P = (r\cos\hat\theta, r\sin\hat\theta)$의 기댓값 손실은
$$L_{\text{clueless}}(r) = 1 + (1 + \alpha)r^2 + \frac{\beta}{r^2}$$
이며, 고유 최솟값은 $r^*_{\text{clueless}} = \left(\frac{\beta}{1+\alpha}\right)^{1/4}$입니다. 기본값 $\alpha = \beta = 0.1$에서
$$r^*_{\text{clueless}} = \left(\frac{0.1}{1.1}\right)^{1/4} \approx \mathbf{0.5491}.$$
반면 모델이 정답 각도를 오차 $\varepsilon$ 이내로 학습(grokking)하기 시작하면 손실에 $-2r \frac{\sin\varepsilon}{\varepsilon}$ 항이 켜지면서 **평균 예측 반경 $\bar{r}(t)$가 $0.549 \to 0.90+$ 로 급격히 도약**합니다. 따라서 $\bar{r}(t)$는 학습 진행을 추적하는 1차 거시적 물리량(order parameter)이 됩니다.

### 2. 다중 좌표 모듈러 덧셈의 Degree-$h$ 삼각 다항식 병목
입력은 $i = 1, \dots, n$에 대해 $u_i = (\cos\theta_i, \sin\theta_i)$ ($\theta_i = \frac{2\pi a_i}{q}$)로 주어지고, 목표는
$$\cos\!\left(\sum_{j \in S} \theta_j + \theta_\epsilon\right) = \mathrm{Re}\!\left(e^{i\theta_\epsilon} \prod_{j \in S} (\cos\theta_j + i\sin\theta_j)\right)$$
를 예측하는 것입니다($|S| = h$ 활성 비트).
- **왜 $R=1$ (단일 사용 데이터)에서는 $h \ge 4$일 때 모델 크기 $N$을 키워도 학습이 정체되는가 (Mystery 2 가설)?**
  각도 $\theta_j \sim \mathrm{Unif}[-\pi, \pi)$가 독립일 때, 타깃 $e^{i\sum_{j \in S} \theta_j}$는 부분집합 $S' \subsetneq S$의 어떤 함수와도 **정확히 직교(0 상관)** 합니다 ($\mathbb{E}[e^{i\sum_{j \in S}\theta_j} \mid \{\theta_j\}_{j \in S'}] = 0$, 즉 **유한체 패리티/XOR 학습의 통계적 쿼리[SQ] 평탄성**과 본질적으로 동형!).
  - 따라서 $R=1$ 온라인 SGD에서는 미니배치마다 새로운 무작위 위상이 들어와 1차 그래디언트의 기대 신호가 0에 가까워지고, 파라미터 수 $N$을 키울수록 오히려 그래디언트 분산만 커집니다.
  - 반면 고정 데이터셋 $D_0$를 **$R$회 반복 학습**하면, 유한 샘플 $D_0$ 내에 존재하는 **미세한 경험적 상관(finite-sample correlation)** 과 **부분 암기(memorization)** 가 대칭성을 깨고(symmetry breaking) 먼저 활성 좌표 집합 $S$로 어텐션 가중치를 끌어당긴 뒤, 가중치 감쇠(weight decay) 및 정규화 압력 하에서 **일반화되는 삼각 곱셈/각도 합산 회로(Clock/Pizza)로 상전이(grokking)** 합니다!
- **왜 Cool 비트가 많을수록 Cruel 비트 학습이 느려지는가 (Mystery 3 가설)?**
  Cool 비트의 합 $\theta_{\text{cool}} = \frac{2\pi}{q}\sum_{j \in S_{\text{cool}}} a_j s_j$는 Cruel 비트 관점에서 **추가 가우시안 위상 잡음**으로 작용해, Cruel 타깃의 유효 원형 결맞음을 $\exp\!\left(-\frac{2\pi^2}{q^2}(h_{\text{cool}}\sigma_{\text{cool}}^2 + \sigma_\epsilon^2)\right)$만큼 감쇠시킵니다. 실제로 `2604.03903` Table 14의 수치를 대입하면, `n=256, log2 q=20`이 `n=512, log2 q=28`보다 $\sigma_\epsilon$ 자체가 더 크고($0.90$ vs $0.70$), cool 영역 밀도까지 높을 때 유효 원형 결맞음이 낮아져 Phase 2(Cruel Support 어텐션 응집)가 지연됩니다!
