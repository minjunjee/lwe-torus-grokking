# 4. 핵심 아이디어 및 방법론 (Core Ideas & Methodology)

본 문서는 두 독립된 학술 축(Pillar 1: 원환면 Cool 좌표 추정 알고리즘 & `ORA`/Ring-LWE 마진 분석, Pillar 2: 데이터 반복 Grokking 기계적 해석 & 화이트박스 어트리뷰션)의 **5가지 핵심 아이디어와 구현 직결 의사코드**를 정의합니다.

---

## 4.1 Pillar 1: 원환면($\mathbb{T} = \mathbb{R}/q\mathbb{Z}$) Cool 좌표 희소 추정 알고리즘 4종

입력: 축소 Cool 행렬 $A \in \mathbb{Z}^{m \times k}$ (중심화 $[-q/2, q/2)$), 잔차 벡터 $b \in \mathbb{Z}^m$ (중심화 $[-q/2, q/2)$), 모듈러스 $q$, 목표 해밍 무게 $h_{\text{cool}}$ (또는 미지 시 $\bar{R}$ 자동 정지 조건), 벡터 유형 `secret_type` $\in \{\text{binary}, \text{ternary}\}$.
표기: $\theta_i = \frac{2\pi b_i}{q}$, $\phi_{ij} = \frac{2\pi a_{ij}}{q}$.

### 비교 기준선 (Baselines — `arXiv:2604.03903` 정확 재현)
- **B1 (`Euclidean-Linear`)**: $\hat{c} = (A^\top A)^{-1} A^\top b$ 후 상위 $h_{\text{cool}}$개(이진) 또는 $|\hat{c}_j|$ 상위 $h_{\text{cool}}$개 부호(삼진) 선택.
- **B2 (`Euclidean-Stepwise`)**: `2604.03903` Alg. 1 (`use_dual_algo = False`).
- **B3 (`Euclidean-Dual-SW`)**: `2604.03903` Alg. 1 (`use_dual_algo = True`) — **2026년 최신 기준선**.

---

### 아이디어 1: `Torus-Score Dual Stepwise` (역행렬 없는 1:1 드롭인 대체)
- **핵심 아이디어**: `2604.03903` Alg. 1의 골격은 100% 유지하되, 매 단계의 유클리드 최소제곱법 `coef = argmin ||y - Xc||_2^2`만 **정리 3.2의 원환면 Von Mises 점수**로 교체합니다.
  $$S_j^{\text{VM}}(b) := \frac{1}{m} \sum_{i=1}^{m} \tilde{a}_{ij} \sin\!\left(\frac{2\pi b_i}{q}\right), \qquad \tilde{a}_{ij} := \frac{a_{ij}}{\hat{\sigma}_j}$$
  (열별 표준편차 $\hat{\sigma}_j$로 정규화해 BKZ 열 간 미세 분산 차이 보정; 순수 단일 행렬-벡터 곱 `A.T @ sin(2pi*b/q)`으로 $O(mk)$ — **역행렬 $(X^\top X)^{-1}$ 완전 제거**).
- **학술적 의의**: 알고리즘 구조 변화 없이 **오직 손실 기하학(유클리드 → 원환면)만으로** 정리 3.2의 $\frac{\pi^2}{6} \approx 1.645\times$ SNR 이득을 완벽하게 분리(ablation) 검증합니다.

---

### 아이디어 2: `Torus Forward-Peeling` (활성 좌표 선제거 + 원형 결맞음 오라클 $\bar{R}$)
- **핵심 아이디어**: 정리 3.3에 따라 0좌표가 아니라 **가장 확실한 활성 좌표($s_{j^*} = \pm 1$)를 먼저 찾아 즉시 모듈러 차감**합니다. 매 단계마다 잔여 분산이 $\sigma_{\text{cool}}^2$만큼 줄어 남은 좌표 SNR이 $e^{+2\delta}$배씩 지수적으로 상승합니다.
- **초기 오제거 방지 메커니즘 (Two-Stage Exact Verification + 1-Swap Polish)**:
  1. 각 단계에서 Von Mises 점수 $S_j^{\text{VM}}(b)$로 상위 $K_{\text{cand}}$개(예: $K_{\text{cand}} = 16$) 후보 열을 빠르게 선별합니다($O(mk)$ GPU GEMV 1회).
  2. 선별된 $K_{\text{cand}}$개 후보 각각에 대해 **정확한 원형 결맞음 증가량(Exact Circular Coherence Gain)** 을 GPU에서 병렬 계산합니다:
     $$\Delta \bar{R}_j(\sigma) := \frac{1}{m} \sum_{i=1}^{m} \left[\cos\!\left(\frac{2\pi (b_i - \sigma a_{ij})}{q}\right) - \cos\!\left(\frac{2\pi b_i}{q}\right)\right], \qquad \sigma \in \begin{cases}\{+1\} & (\text{binary}) \\ \{+1, -1\} & (\text{ternary})\end{cases}$$
  3. $\max_{j, \sigma} \Delta \bar{R}_j(\sigma)$가 최대인 $(j^*, \sigma^*)$를 선택해 $b \leftarrow (b - \sigma^* a_{:, j^*}) \bmod q$ 업데이트합니다.
  4. **자가 치유 리파인먼트(Cyclic Swap / Drop-Add Polish)**: $h_{\text{cool}}$개 선택 완료 후(또는 $h_{\text{cool}}$ 미지일 때 $\max \Delta \bar{R} \le \tau_{\text{stop}}$ 도달 시), 현재 추정치 $\hat{s}$의 잔차에서 (a) 제거 시 $\bar{R}$이 오르는 거짓 양성을 빼고, (b) 추가 시 $\bar{R}$이 오르는 거짓 음성을 넣는 **단조 $\bar{R}$-상승 1-스왑 좌표 상승(Coordinate Ascent)** 을 수렴할 때까지(보통 1–3회) 반복합니다.

```python
# Algorithm 2: Torus Forward-Peeling with Circular Coherence Oracle & 1-Swap Polish
def torus_forward_peeling(A, b, q, h_cool=None, secret_type="binary", K_cand=16, max_polish=5):
    # A: (m, k) float32/int64 on GPU, centered in [-q/2, q/2)
    # b: (m,)   float32/int64 on GPU, centered in [-q/2, q/2)
    m, k = A.shape
    scale = 2.0 * pi / q
    phi_A = (A.double() * scale).float()   # Guardrail: float64 angle scaling first
    col_std = A.float().std(dim=0).clamp_min(1e-8)
    s_hat = zeros(k, dtype=int8)
    theta_cur = (b.double() * scale).float()
    R_cur = cos(theta_cur).mean()
    signs = [+1] if secret_type == "binary" else [+1, -1]

    max_steps = h_cool if h_cool is not None else k
    for step in range(max_steps):
        # 1. O(mk) fast screening via Von Mises score (inactive cols only)
        inactive = (s_hat == 0)
        sin_theta = sin(theta_cur)
        vm_scores = (A[:, inactive].float().T @ sin_theta) / (m * col_std[inactive])
        rank_score = vm_scores if secret_type == "binary" else vm_scores.abs()
        top_local = topk(rank_score, min(K_cand, inactive.sum())).indices
        cand_cols = where(inactive)[0][top_local]

        # 2. Exact circular coherence gain Delta R_bar on top K_cand candidates
        best_gain, best_j, best_sig = -inf, -1, 0
        for j in cand_cols:
            for sig in signs:
                R_new = cos(theta_cur - sig * phi_A[:, j]).mean()
                gain = R_new - R_cur
                if gain > best_gain:
                    best_gain, best_j, best_sig = gain, j, sig

        # Optional automatic stopping when h_cool is UNKNOWN
        if h_cool is None and best_gain <= 0.0:
            break

        # 3. Peel active coordinate mod q -> variance collapses by sigma_cool^2
        s_hat[best_j] = best_sig
        theta_cur = theta_cur - best_sig * phi_A[:, best_j]
        R_cur = R_cur + best_gain

    # 4. Monotone Coordinate-Ascent Swap/Drop-Add Polish
    for _ in range(max_polish):
        improved = False
        for j in where(s_hat != 0)[0]:
            old_sig = s_hat[j]
            theta_without = theta_cur + old_sig * phi_A[:, j]
            R_drop = cos(theta_without).mean()
            if h_cool is None and R_drop > R_cur + 1e-7:
                s_hat[j] = 0; theta_cur = theta_without; R_cur = R_drop; improved = True
            elif h_cool is not None:
                sin_w = sin(theta_without)
                inactive = (s_hat == 0)
                vm_w = (A[:, inactive].float().T @ sin_w) / (m * col_std[inactive])
                cand2 = where(inactive)[0][topk(vm_w if secret_type=="binary" else vm_w.abs(), min(8, inactive.sum())).indices]
                for j2 in cand2:
                    for sig2 in signs:
                        R_swap = cos(theta_without - sig2 * phi_A[:, j2]).mean()
                        if R_swap > R_cur + 1e-7:
                            s_hat[j] = 0; s_hat[j2] = sig2
                            theta_cur = theta_without - sig2 * phi_A[:, j2]
                            R_cur = R_swap; improved = True
                            break
                    if improved:
                        break
        if not improved:
            break
    return s_hat, R_cur
```

> **주목할 부수 기여 (`h_cool` 미지 상황 지원)**: `2604.03903` Alg. 1은 정확한 해밍 무게 $h_{\text{cool}}$을 사전에 알아야 종료할 수 있지만, **Torus Forward-Peeling은 $\Delta\bar{R} \le 0$ (또는 Bonferroni 임계값) 조건만으로 $h_{\text{cool}}$을 모르는 상태에서도 자동 종료 및 해밍 무게 추정**까지 가능합니다.

---

### 아이디어 3: `Joint Continuous Torus Optimization` & `Torus-Hybrid` (동시 위상 언래핑)
- **핵심 아이디어**: 명제 3.4에 따라 연속 변수 $c \in [0, 1]^k$ (이진) 또는 $c \in [-1, 1]^k$ (삼진)에 대해 **전체 $k$개 좌표를 동시에 최적화**하여 랩어라운드를 한꺼번에 언래핑합니다:
  $$\min_{c \in \mathcal{C}} \ \mathcal{J}(c) = \frac{1}{m} \sum_{i=1}^{m} \left[1 - \cos\!\left(\frac{2\pi (b_i - a_i^\top c)}{q}\right)\right] + \lambda_1 \|c\|_1 + \lambda_{\text{bin}} \sum_{j=1}^k \psi_{\text{disc}}(c_j)$$
  - 여기서 $\psi_{\text{disc}}(c_j) = c_j^2 (1 - c_j)^2$ (이진) 또는 $c_j^2 (1 - c_j^2)^2$ (삼진)는 **후반부 어닐링($\lambda_{\text{bin}}: 0 \to 0.05$)** 으로 연속 해를 정확히 $\{0, 1\}$ 또는 $\{-1, 0, +1\}$로 투영합니다.
  - **최적화기**: GPU에서 미니배치(`batch_size = 131072` 또는 $m \le 2\text{M}$일 때 full-batch) **Cosine-annealed Adam** 으로 120 스텝(수 초) 수렴.
  - **다중 고조파 Wrapped-Gaussian 변형 (Ablation)**: 저/중간 랩어라운드 영역에서 $r=1$ 코사인 대신 $\sum_{r=1}^{2} w_r [1 - \cos(\frac{2\pi r (b_i - a_i^\top c)}{q})]$를 비교해 고차 고조파 이득 여부 검증.
- **`Torus-Hybrid` (통합 추정 파이프라인)**:
  1. `Joint Continuous Torus Optimization`으로 $c^{(0)}=0 \to \hat{c}$ 수렴(수 초) →
  2. $\hat{c}$의 상위 신뢰 좌표(예: $|\hat{c}_j| > 0.65$)로 초기화 →
  3. **`Torus Forward-Peeling` + 1-Swap $\bar{R}$-Polish** 로 이산 추정치 $\hat{s}$를 마무리.

---

### 아이디어 4: `ORA` 샘플 조합 증강 정밀 감사 & Ring-LWE 마진 분석
1. **`ORA` 증강의 수학적 교정 및 상전이 감사 (`2604.03903` App. B 검증)**:
   - 원문 App. B Eq. (1)의 행/열 차원 표기를 바로잡고, $s$를 보존하는 **정수 희소 조합 증강** $(M A_{\text{red}}, M b_{\text{red}} \bmod q)$ ($w=2$ 쌍 합/차, $w=4$ Hadamard 블록)의 **샘플 수 증가 이득 vs. 분산 $\sqrt{w}$ 증폭($\gamma \to w\gamma$) 손실** 상전이 경계($\gamma_{\text{crit}}$)를 이론·실증적으로 규명합니다.
2. **Ring-LWE Cool 좌표 마진 분석**:
   - $R_q = \mathbb{Z}_q[X]/(X^n + 1)$에서 생성된 반순환(negacyclic) 행렬 블록에 대해 유클리드 Dual Stepwise vs. **Torus Forward-Peeling / Torus-Hybrid** 를 비교하여, **비구조 LWE뿐 아니라 Ring-LWE 구조에서도 원환면 기하 추정의 일관된 통계적 거동**을 평가합니다.

---

## 4.2 Pillar 2: 데이터 반복($R$) Grokking의 기계적 해석(XAI) & 화이트박스 어트리뷰션

### 타깃 모델 (`2604.03903` Sec. 3 정확 구현)
- Custom Encoder-only Transformer ($L \in \{2, 4, 6\}$, $d \in \{128, 256, 512\}$, $n_{\text{heads}} = d / 64$, GELU, 명시적 어텐션 가중치 반환).
- 입력: $\mathrm{Emb}(a_i) = W_{\text{ang}} [\cos\frac{2\pi a_i}{q}, \sin\frac{2\pi a_i}{q}]^\top + E_{\text{pos}}[i] + E_{\text{cc}}[\mathbb{1}_{i \le c}]$.
- 집계 및 출력: $\mathrm{MaxPool}_{i=1..n}(H_L) \in \mathbb{R}^d \xrightarrow{W_{\text{out}}} (\hat{x}, \hat{y}) \in \mathbb{R}^2$.
- 손실: $\mathcal{L} = (\hat{x} - \cos\theta_b)^2 + (\hat{y} - \sin\theta_b)^2 + \alpha(\hat{x}^2 + \hat{y}^2) + \frac{\beta}{\hat{x}^2 + \hat{y}^2 + 10^{-8}}$ ($\alpha = \beta = 0.1$).

### 아이디어 5: 6대 기계적 Grokking 진행 척도(Progress Measures) + 화이트박스 지지집합 어트리뷰션

학습 도중 밀집 체크포인트(매 500 스텝)마다 고정 검증셋 $D_{\text{val}}$ ($N_{\text{val}} = 4,096$) 위에서 아래 **6개 정량적 XAI 척도**를 동시 기록합니다:

| # | XAI 진행 척도 | 수식 / 계산 방법 | 측정하는 내부 메커니즘 |
| :-: | :--- | :--- | :--- |
| **M1** | **예측 반경 & 각도 결맞음** $(\bar{r}(t), \bar{\mathcal{C}}_{\text{val}}(t))$ | $\bar{r} = \mathbb{E}[\sqrt{\hat{x}^2+\hat{y}^2}]$, $\bar{\mathcal{C}} = \mathbb{E}[\cos(\hat\theta - \theta_b)]$ | 원점 붕괴 평형($r^*=0.549$) 이탈 시점과 일반화 상전이(Grokking)의 정확한 스텝 포착 |
| **M2** | **Support 어텐션 집중도** $\mathcal{M}_{\text{attn}}^{(\ell, h)}(S)$ | 레이어 $\ell$, 헤드 $h$의 어텐션 가중치 행렬 $P^{(\ell, h)} \in \mathbb{R}^{n \times n}$에서 **키(key)가 참 활성 좌표 $j \in S$를 가리키는 평균 질량** $\frac{1}{n}\sum_{i=1}^n \sum_{j \in S} P^{(\ell, h)}_{i, j}$ (및 랜덤 기준선 $|S|/n$ 대비 배수 **Support Enrichment Ratio**) | **Phase 2(Support Localization)** 발생 시점 측정: 검증 손실이 떨어지기 *전*에 어텐션이 이미 $S$에 응집하는지 확인 |
| **M3** | **좌표별 입력-그래디언트 & 맥스풀링 지배도** $I_{\text{grad}}(j), I_{\text{pool}}(j)$ | $I_{\text{grad}}(j) = \mathbb{E}\!\left[\left\|\frac{\partial (\hat{x}, \hat{y})}{\partial (\cos\theta_j, \sin\theta_j)}\right\|_F\right]$, $I_{\text{pool}}(j) = \frac{1}{d}\sum_{u=1}^d \mathbb{P}(\arg\max_i H_{L, i, u} = j)$ | Max-Pooling 병목을 통과해 최종 예측에 실제로 기여하는 좌표 $j$들의 희소화(sparsification) 추적 |
| **M4** | **부분합 푸리에 고조파 스펙트럼 (Clock vs. Pizza 진단)** $E_{\text{DFT}}(S', k)$ | 참 활성 부분집합 $S' \subseteq S$의 모듈러 부분합 $\Sigma_{S'} = \sum_{j \in S'} a_j \bmod q$에 대해, 각 레이어 잔차 스트림 $H_\ell$ 및 출력 $(\hat{x}, \hat{y})$를 **이산 각도 빈($B=64$)** 으로 이산화 후 1D DFT 에너지 $\sum_{k \in \{1,2,3\}} |\widehat{H}_\ell(k)|^2$ 계산 | 모델이 $h$-좌표 모듈러 합을 **계층적 부분합(1→2→4좌표 트리)** 으로 조립하는지(Clock), 대칭 비선형 MLP/MaxPool로 처리하는지(Pizza) 판별 |
| **M5** | **인과 절제: Restricted Loss & Excluded Loss** (Nanda et al. 2023 일반화) | ① **Support-Only Restricted**: $j \notin S$ 입력을 0으로 마스킹했을 때의 손실<br>② **Support-Ablated Excluded**: $j \in S$ 중 1개 좌표 또는 상위 Support 헤드 $h^*$를 절제했을 때의 손실 상승분 | 발견된 어텐션/MLP 회로가 단순 상관이 아니라 **인과적으로 필요충분(causally necessary & sufficient)** 함을 증명 |
| **M6** | **화이트박스 XAI 어트리뷰션 vs. 블랙박스 섭동 스코어러** | ① **블랙박스(`2604.03903`)**: $g_{\text{BB}}(j) = \mathbb{E}[\|T(a) - T(a + \frac{q}{2}e_j)\|_2]$ (좌표 $c$개당 $1,000$ 순전파)<br>② **화이트박스 XAI(제안)**: $g_{\text{WB}}(j) = \mathrm{zscore}(I_{\text{grad}}(j)) + \mathrm{zscore}(I_{\text{pool}}(j)) + \mathrm{zscore}(\mathcal{M}_{\text{attn}}(j))$ (**단 1회 배치 순전파+역전파로 전체 $n$개 좌표 동시 산출**)<br>→ 두 랭킹의 **Top-$k$ Recall**, **AUC-ROC**, 및 **조합 순위 $A$** 비교 | **XAI 어트리뷰션의 정량적 충실도(faithfulness) 및 연산 효율** 검증: 더 이른 에포크에서 $c\times$ 적은 연산으로 참 지지집합 $S$를 정확히 순위화하는지 측정 |
