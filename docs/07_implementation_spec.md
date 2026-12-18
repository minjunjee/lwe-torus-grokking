# 7. AI 세션용 무모호성 구현 사양서 (Zero-Ambiguity Implementation Specification)

본 문서는 이전 대화 기록이나 원본 PDF(`arXiv:2604.03903`)가 없는 콜드 스타트 AI 세션이 **`src/`와 `tests/`를 단 하나의 해석 여지 없이 100% 정확하게 구현**할 수 있도록 모든 원문 의사코드, 수학 생성식, PyTorch 인터페이스, 단위 테스트 기준치, 출력 스키마를 명문화한 계약서입니다.

---

## 1. 기준선 원문 의사코드: `arXiv:2604.03903` Algorithm 1 (Verbatim)

아래는 Alfarano et al. (`arXiv:2604.03903`, Appendix E, p. 15)의 **Linear Secret Backward Reduction** 원문을 그대로 옮긴 것입니다. `B2 (euclidean_stepwise)`와 `B3 (euclidean_dual_stepwise)`는 반드시 아래 로직과 정확히 일치하게 구현합니다.

```text
Algorithm 1: Linear Secret Backward Reduction (Alfarano et al., 2026, p. 15)
Input: Matrix a_cool in Z_q^{m x cool} (centered in [-q/2, q/2)),
       vector b_cool in Z_q^m (centered in [-q/2, q/2)),
       int h_cool, flag use_dual_algo
Output: Secret guess g in {0, 1}^{cool}

g        <- zeros(cool)
active   <- ones(cool, dtype=bool)
b_primal <- b_cool.copy()
ones     <- h_cool
zeros    <- cool - h_cool

while (use_dual_algo and active.sum() > 0) or (not use_dual_algo and active.sum() > h_cool):
    use_dual <- (ones > zeros) and use_dual_algo
    # One-step regression (always centered mod q in [-q/2, q/2)!)
    if use_dual:
        # Sum of ACTIVE cool columns minus b_primal, wrapped mod q:
        # Note: in dual mode, remaining active bits flip s_j -> (1 - s_j)
        b <- wrap_q(a_cool[:, active].sum(axis=1) - b_primal, q)
    else:
        b <- b_primal
    X    <- a_cool[:, active]                  # (m, |active|)
    y    <- b                                  # (m,)
    coef <- argmin_c ||y - X c||_2^2           # OLS: solve (X^T X) c = X^T y in float64!
    coef <- coef / max(abs(coef))
    # Remove weakest feature
    j_local  <- argmin_j abs(coef[j])
    j_global <- global_index(active, j_local)
    active[j_global] <- False
    if use_dual:
        b_primal <- wrap_q(b_primal - a_cool[:, j_global], q)
        g[j_global] <- 1
        ones <- ones - 1
    else:
        zeros <- zeros - 1

if not use_dual_algo:
    g[active] <- 1
return g
```

### 구현 세부 유의사항 (필수 확인)
- **Dual 벡터의 합 범위**: `a_cool[:, active].sum(axis=1) - b_primal`은 반드시 **현재 `active` 열들의 합**으로 계산합니다 (이미 확정된 0열은 기여가 없고, 이미 확정된 1열은 `b_primal`에서 이미 차감되었으므로, 남은 `active` 열에 대해 $b_{\text{primal}} \equiv \sum_{j \in \text{active}} a_j s_j + \epsilon \implies \sum_{j \in \text{active}} a_j - b_{\text{primal}} \equiv \sum_{j \in \text{active}} a_j (1 - s_j) - \epsilon \pmod q$가 정확히 성립합니다!).
- **OLS 가속 (Cholesky / Normal Equations in `float64`)**: $m \le 10\text{M}$, $k \le 222$이므로 매 스텝 `XtX = X.T @ X` (크기 $k \times k$, GPU에서 < 5ms)와 `Xty = X.T @ y`를 계산한 뒤 `float64`에서 `torch.linalg.solve(XtX + 1e-8*I, Xty)`로 풀면 `lstsq` 대비 20배 이상 빠르고 수치적으로 동일합니다. (심지어 `XtX`는 전체 행렬의 부분행렬이므로 **최초 1회만 $A^\top A \in \mathbb{R}^{k \times k}$를 계산해 두고 슬라이싱 `XtX_full[active][:, active]`** 하면 222단계 전체가 수 초 만에 끝납니다!!)
- **삼진 희소 벡터($s \in \{-1, 0, +1\}^k$)에서의 기준선 `B2/B3` 확장**:
  - 삼진에서는 $1 - s_j$ 플립이 성립하지 않으므로, 삼진 `B2 (euclidean_stepwise)`는 `use_dual_algo = False`로 $k - h_{\text{cool}}$개 최약 `|coef_j|` 열을 제거한 뒤 남은 $h_{\text{cool}}$개 열에 `sgn(coef_j)`를 부여합니다.
  - 삼진 `B3 (euclidean_forward_dual)` 공정 비교군으로는 `|coef_j|`가 가장 **큰** 열의 부호 $\hat{s}_{j^*} = \mathrm{sgn}(\text{coef}_{j^*})$를 제거·차감하는 유클리드 전진 변형도 함께 기록할 수 있습니다.
- **P1 (`torus_score_dual_sw`) 정확 대응**: Algorithm 1의 `coef <- argmin_c ||y - X c||_2^2` 한 줄만 아래로 정확히 치환합니다:
  ```python
  theta = (b.to(torch.float64) * (2.0 * math.pi / q)).to(torch.float32)
  coef = (X.T @ torch.sin(theta)) / (m * col_std[active])
  ```

---

## 2. 데이터 생성기 정확 명세 (`src/lwe_data.py`)

### 2.1 중심 모듈러 래핑 (`wrap_q`)
모든 정수 연산은 `int64`로 수행합니다(특히 `q = 2^20`일 때 `a * s` 합이 `int32`를 넘을 수 있으므로 `int64` 필수):
```python
def wrap_q(x: torch.Tensor, q: int) -> torch.Tensor:
    # Maps integer tensor x into [-q // 2, q - q // 2 - 1]
    half = q // 2
    return ((x + half) % q) - half
```

### 2.2 Synthetic BKZ-Reduced LWE 생성기 (`2604.03903` Appendix B 정확 구현)
- 입력: `m`, `n`, `q`, `c_cruel`, `sigma_cool_ratio`, `sigma_e_ratio`, `secret` $s \in \{-1, 0, 1\}^n$.
- $\sigma_{\text{cool}} = \text{sigma\_cool\_ratio} \cdot \frac{q}{\sqrt{12}}$, $\sigma_\epsilon = \text{sigma\_e\_ratio} \cdot \frac{q}{\sqrt{12}}$.
- Cruel 열 (`0 : c_cruel`): `torch.randint(-q // 2, q - q // 2, (m, c_cruel), dtype=torch.int64)`.
- Cool 열 (`c_cruel : n`): `wrap_q(torch.round(torch.randn(m, n - c_cruel) * sigma_cool).to(torch.int64), q)`.
- 잡음 $\epsilon$: `wrap_q(torch.round(torch.randn(m) * sigma_e).to(torch.int64), q)`.
- 출력: `b = wrap_q(A @ s + eps, q)`.
- **Pillar 1 전용 메모리 절약**: Pillar 1은 이미 Cruel이 제거된 Cool 영역만 쓰므로 `A_cool` $(m, k)$와 `b_cool = wrap_q(A_cool @ s_cool + eps, q)`를 직접 생성합니다.

### 2.3 Ring-LWE 반순환 Cool 생성기 (`Exp 3A`)
다항식 환 $R_q = \mathbb{Z}_q[X]/(X^n + 1)$ ($n \in \{128, 256\}$)의 대수적 곱셈 구조를 그대로 보존합니다:
- 블록 수 $M_{\text{blk}} = \lceil m / n \rceil$에 대해, 각 블록 $r \in \{0, \dots, M_{\text{blk}}-1\}$마다 계수 벡터 $a^{(r)} \in \mathbb{Z}^n$를 $\mathcal{N}_{\mathbb{Z}}(0, \sigma_{\text{cool}}^2)$ (중심화)에서 독립 추출합니다.
- 반순환(negacyclic) 행렬 $\mathrm{rot}(a^{(r)}) \in \mathbb{Z}^{n \times n}$의 $(i, j)$ 원소:
  $$\mathrm{rot}(a^{(r)})_{i, j} = \begin{cases} +a^{(r)}_{i - j} & \text{if } i \ge j \\ -a^{(r)}_{n + i - j} & \text{if } i < j \end{cases}$$
- 각 블록에 대해 $b^{(r)} = \mathrm{wrap}_q(\mathrm{rot}(a^{(r)}) s + \epsilon^{(r)}, q)$를 계산하고, $M_{\text{blk}}$개 블록을 수직 적재해 상위 $m$행을 취합니다.
  - **검증 포인트**: Ring-LWE에서는 모든 좌표가 반순환 회전으로 동등하게 축소되므로 **Full-Cool ($k = n$)** 설정과 **Truncated-Cool ($k = \lfloor 0.85 n \rfloor$)** 설정 중 기본은 `Full-Cool (k = n)`으로 하고, `c_cruel_ratio > 0`이면 첫 `c`열을 제거한 잔여 블록을 함께 테스트합니다.

### 2.4 `ORA` 교정 정수 조합 증강 (`Exp 2`)
원본 Cool 샘플 $(A_0, b_0) \in \mathbb{Z}^{m_0 \times k} \times \mathbb{Z}^{m_0}$에서 총 $4 m_0$개 샘플 생성:
- `integer_pairs_w2_4x`: 원본 $m_0$행 유지 + $3 m_0$개 무작위 쌍 $(i_1, i_2)$ ($i_1 \ne i_2$)과 부호 $u \in \{-1, +1\}$에 대해 $a_{\text{new}} = \mathrm{wrap}_q(A_0[i_1] + u A_0[i_2], q)$, $b_{\text{new}} = \mathrm{wrap}_q(b_0[i_1] + u b_0[i_2], q)$ 생성.
- `hadamard_block_w4_4x`: $4 \times 4$ Walsh–Hadamard 행렬
  $$H_4 = \begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & -1 & 1 & -1 \\ 1 & 1 & -1 & -1 \\ 1 & -1 & -1 & 1 \end{bmatrix}$$
  을 사용해, 원본에서 무작위 4-튜플 블록 $m_0$개(각 블록이 4행 출력 → 총 $4 m_0$행)를 뽑아 $(H_4 A_{\text{blk}}, H_4 b_{\text{blk}}) \bmod q$ 생성. (모든 행이 희소 벡터 $s$를 정확히 보존)

---

## 3. 커스텀 `LWETransformerEncoder` 인터페이스 (`src/transformer_lwe.py`)

> **경고**: `torch.nn.TransformerEncoder` / `F.scaled_dot_product_attention`을 **절대 사용하지 마세요** (`attn_weights` 추출 불가). 아래 커스텀 구현을 사용합니다.

```python
class CustomMultiHeadAttention(nn.Module):
    # q, k, v = linear(x) -> reshape (B, H, n, d_k)
    # scores = (q @ k.transpose(-2, -1)) / sqrt(d_k)
    # attn = softmax(scores, dim=-1)                       # shape: (B, H, n, n)
    # if ablate_heads_layer is not None:
    #     zero out or mean-replace specified head indices h in this layer!
    # out = (attn @ v).transpose(1, 2).reshape(B, n, d)
    # return out_proj(out), attn

class CustomEncoderBlock(nn.Module):
    # Pre-LN (norm_first=True default; configurable for fallback ablation):
    # attn_out, attn_w = self.mha(self.ln1(x), ablate_heads=...)
    # x = x + attn_out
    # x = x + self.ffn(self.ln2(x))   # Linear(d, ffn_dim) -> GELU -> Linear(ffn_dim, d)
    # return x, attn_w

class LWETransformerEncoder(nn.Module):
    # Inputs:
    #   a_int: (B, n) int64 centered in [-q/2, q/2)
    #   q: int, c_cruel: int
    #   return_internals: bool = False
    #   ablate_heads: dict[int, list[int]] | None = None    # {layer_idx: [head_idx, ...]}
    #   mask_positions: Tensor(n,) bool | None = None       # True = zero out angular input at pos j
    #
    # Embedding (exact match to 2604.03903 Sec. 3):
    #   theta = (a_int.to(float64) * (2*pi/q)).to(float32)  # (B, n)
    #   ang = stack([cos(theta), sin(theta)], dim=-1)       # (B, n, 2)
    #   if mask_positions is not None:
    #       ang = ang.masked_fill(mask_positions[None, :, None], 0.0)
    #   if return_internals and ang.requires_grad: ang.retain_grad()
    #   x = self.ang_proj(ang) + self.pos_emb(arange(n))
    #   if self.use_cool_cruel_emb:
    #       cc_idx = (arange(n) >= c_cruel).long()          # 0 = cruel, 1 = cool
    #       x = x + self.cc_emb(cc_idx)
    #
    # Encoder Stack -> collect hidden_states[0..L] and attn_weights[0..L-1]
    # Pooled:
    #   x_norm = self.final_ln(x)
    #   pooled, pool_indices = x_norm.max(dim=1)            # pooled: (B, d), pool_indices: (B, d)
    #   xy = self.head(pooled)                              # (B, 2)
    # Return xy (or (xy, internals_dict) if return_internals=True)
```

### 손실 함수 (`compute_angular_loss`)
```python
def compute_angular_loss(xy: Tensor, b_int: Tensor, q: int, alpha: float = 0.1, beta: float = 0.1):
    theta_b = (b_int.to(torch.float64) * (2.0 * math.pi / q)).to(xy.dtype)
    target = torch.stack([torch.cos(theta_b), torch.sin(theta_b)], dim=-1)   # (B, 2)
    mse = ((xy - target) ** 2).sum(dim=-1).mean()                            # matches App. D: (x-x0)^2 + (y-y0)^2
    r2 = (xy ** 2).sum(dim=-1)                                               # (B,)
    penalty = (alpha * r2 + beta / (r2 + 1e-8)).mean()
    return mse + penalty, {"mse": mse.item(), "penalty": penalty.item(), "mean_r": r2.sqrt().mean().item()}
```

---

## 4. `attempts A` 정확 계산 공식 (`Exp 6` & `2604.03903` Sec. 7)

주어진 좌표 점수 벡터 $g \in \mathbb{R}^c$ (높을수록 활성 비트 $s_j = 1$일 가능성이 큼)와 참 Cruel 지지집합 $S_{\text{cruel}} \subset \{0, \dots, c-1\}$ ($k_{\text{cruel}} = |S_{\text{cruel}}|$)에 대해:

1. 점수 내림차순으로 정렬해 각 좌표 $j$의 1-based 순위 $r_j \in \{1, \dots, c\}$를 구합니다.
2. **지표 1 — `A_prefix` (Closed-Form Prefix Upper Bound)**:
   $$r_{\max} := \max_{j \in S_{\text{cruel}}} r_j, \qquad A_{\text{prefix}} := \binom{r_{\max}}{k_{\text{cruel}}}.$$
   (상위 $r_{\max}$개 좌표에서 $k_{\text{cruel}}$개를 고르는 모든 조합 수 — $O(1)$ 즉시 계산.)
3. **지표 2 — `A_enum` (Exact Rank-Sum Priority Enumeration Rank, `max_attempts = 15,000` 체크용)**:
   - 크기가 $k_{\text{cruel}}$인 부분집합 $T \subset \{1, \dots, c\}$의 비용을 $\mathrm{cost}(T) = \sum_{u \in T} u$ (동점 시 $\max(T)$ 오름차순)로 정의합니다.
   - 최소 힙(min-heap)으로 $\mathrm{cost}(T)$가 가장 작은 부분집합부터 최대 `cap = 100,000`개(또는 `15,000`개)를 열거하여, 참 순위 집합 $\{r_j : j \in S_{\text{cruel}}\}$가 등장하는 정확한 1-based 순번을 `A_enum`으로 기록합니다(`cap` 초과 시 `A_enum = -1` 또는 `A_prefix`로 상한 표기).
   - **복구 성공 판정 (`2604.03903` Sec. 3 정확 기준)**: `recovered_15k = (1 <= A_enum <= 15000)`.
4. **보조 지표**: `auc_roc` (이진 라벨 $s_{\text{cruel}}$ vs 점수 $g$), `top_k_recall` ($|S_{\text{cruel}} \cap \text{Top-}k_{\text{cruel}}(g)| / k_{\text{cruel}}$), `wall_time_ms`.

---

## 5. XAI 진행 척도 `M1`–`M6` 정확 구현 알고리즘 (`src/grokking_probes.py`)

모든 프로브는 고정 평가 배치 `D_val` ($N_{\text{val}} = 4,096$, `eval()` 모드)에서 계산합니다:

- **M1 (`mean_r`, `val_coherence`)**:
  - `pred_angle = atan2(xy[:, 1], xy[:, 0])`, `true_angle = wrap_angle(b_val)`.
  - `val_coherence = cos(pred_angle - true_angle).mean()`.
  - `mean_r = sqrt(xy[:, 0]^2 + xy[:, 1]^2).mean()`.
- **M2 (`support_attn_mass`, `enrichment_ratio`, `attn_entropy`)**:
  - 레이어 $\ell$, 헤드 $h$의 어텐션 `P = attn_weights[l][:, h, :, :]` `(B, n, n)`에 대해:
  - 좌표 $j$로의 유입 질량 `in_mass[j] = P[:, :, j].mean(dim=(0, 1))` ($\sum_j \text{in\_mass}[j] = 1$).
  - `support_attn_mass[l, h] = in_mass[S].sum()`.
  - `enrichment_ratio[l, h] = support_attn_mass[l, h] / (len(S) / n)` (`1.0` = 랜덤, `> 5.0` = 강한 Support 응집!).
  - `attn_entropy[l, h] = -(P * (P + 1e-12).log()).sum(dim=-1).mean()`.
- **M3 (`grad_attr`, `maxpool_freq`)**:
  - `ang_inputs.requires_grad_(True)`로 순전파 후, 스칼라 합 `xy[:, 0].sum()` 및 `xy[:, 1].sum()` 각각의 `torch.autograd.grad`를 구해 야코비안 프로베니우스 노름 `J_norm[b, j] = sqrt(||d x_b / d ang_{b,j}||^2 + ||d y_b / d ang_{b,j}||^2)`을 계산, 배치 평균 → `grad_attr[j]` `(n,)`.
  - `maxpool_freq[j] = (pool_indices == j).float().mean()` `(n,)` ($\sum_j \text{maxpool\_freq}[j] = 1$).
- **M4 (`partial_sum_dft` — Clock vs. Pizza 정량 진단)**:
  - $h \le 5$에 대해 참 지지집합 $S$의 부분집합 크기 $sz \in \{1, 2, \dots, h\}$별로 대표 부분집합 $S'$들을 선택 ($h \le 4$면 모든 $2^h - 1$개 비공집합 전부, $h = 5$면 크기별 최대 5개).
  - 각 부분집합 $S'$에 대해:
    1. 샘플별 부분합 위상 $\psi_i = \frac{2\pi}{q}\left(\sum_{j \in S'} a_{ij} \bmod q\right) \in [0, 2\pi)$를 계산하고, $B = 64$개 균등 빈 `bin_id = floor(psi_i / (2*pi) * B).clamp(0, B-1)`에 할당합니다.
    2. 각 레이어 $\ell \in \{1, \dots, L\}$의 Max-Pooled 표현 $u_{\ell, i} = \max_{pos} H_{\ell, i, pos} \in \mathbb{R}^d$ (및 최종 출력 `xy` $\in \mathbb{R}^2$)를 빈별로 평균내 행렬 $M \in \mathbb{R}^{B \times d}$를 구성합니다 (빈 샘플이 0개인 경우 인접 빈 선형보간).
    3. 빈 축(`dim=0`)을 따라 `F = torch.fft.rfft(M - M.mean(dim=0, keepdim=True), dim=0)` 계산.
    4. 주파수 $k \in \{1, 2, 3\}$의 정규화 고조파 에너지 비율:
       $$E_{\text{DFT}}(\ell, S', k) := \frac{\|F[k]\|_2^2}{\sum_{f=1}^{B/2} \|F[f]\|_2^2 + 10^{-12}}.$$
    - *해석*: $k=1$ (및 $k=2$)에 에너지가 집중되고, 레이어 $\ell=1\to 4$로 갈수록 크기 $|S'|=1 \to 2 \to \dots \to h$ 순서로 $E_{\text{DFT}}$가 켜지면 **계층적 Clock 회로**; 중간 부분합 없이 마지막 층 출력에서만 $S'=S$가 갑자기 켜지거나 비선형 고조파($k \ge 2$)가 우세하면 **Pizza/MLP 회로**!
- **M5 (`restricted_loss`, `excluded_loss`, `head_ablation`)**:
  - `Restricted`: `mask_positions = (~is_in_S)`로 비지지 좌표를 0으로 마스킹해 `val_coherence` & `loss` 측정.
  - `Excluded-Pos`: 각 $j \in S$ 하나씩 마스킹했을 때의 `val_coherence` 하락폭 평균.
  - `Excluded-Head`: 레이어별·헤드별 1개 헤드씩 0으로 절제(`ablate_heads={l: [h]}`)했을 때의 `val_coherence` 하락폭 행렬 `(L, H)` 기록.
- **M6 (`BB` vs `WB` 좌표 스코어러)**:
  - `bb_perturb`: $N_{\text{probe}} = 1,000$ 샘플에서 각 좌표 $j \in \{0, \dots, c-1\}$에 대해 `a_pert[:, j] = wrap_q(a[:, j] + q // 2, q)`를 순전파해 `g_BB[j] = (T(a) - T(a_pert)).norm(dim=-1).mean()`.
  - `wb_grad`, `wb_attn` ($\sum_{\ell, h} \text{in\_mass}_{\ell, h}[j]$), `wb_pool` (`maxpool_freq[j]`), `wb_combined = z(wb_grad) + z(wb_attn) + z(wb_pool)` (오직 `0..c-1` cruel 좌표 위에서 z-score 정규화).

---

## 6. 필수 사전 단위 테스트 5종 (`tests/test_sanity.py`) 통과 기준

전체 스윕(Exp 1–7) 실행 전 반드시 `pytest tests/test_sanity.py`가 **5/5 PASS** 해야 합니다:

| 테스트 함수명 | 검증 내용 | 정확한 PASS 기준 |
| :--- | :--- | :--- |
| `test_1_data_invariants` | `wrap_q` 범위, Ring-LWE 반순환 행렬 곱 vs 다항식 곱셈 일치, `ORA` ($w=2, w=4$) 선형관계 보존성 | 모든 오차 `== 0` (정확한 정수 항등식) |
| `test_2_theorem_3_1_and_3_2` | $k=50, h=15, q=2^{20}, \sigma_{\text{cool}}=0.23q/\sqrt{12}, \sigma_\epsilon=0.90q/\sqrt{12}, m=200\text{K}$에서 이론 정리 검증 | (i) 실측 $\hat{c}^{\text{OLS}}$ 평균이 이론치 $\kappa_{\text{OLS}}(\gamma)$의 `±8%` 이내<br>(ii) 실측 $\mathrm{SNR}_{\text{VM}} / \mathrm{SNR}_{\text{Euc}} \in [1.50, 1.80]$ (이론치 `1.6449`) |
| `test_3_noiseless_all_solvers` | $k=40, h=6, q=2^{16}, \sigma_\epsilon=0, m=5,000$ 이진 & 삼진에서 B1–B3, P1–P4 전원 검증 | **모든 7개 솔버 `exact_recovery == 1` (이진) 및 삼진 지원 솔버 `exact_recovery == 1`** |
| `test_4_transformer_hooks` | `LWETransformerEncoder` 출력/내부 텐서 shape, 어텐션 행합=1, `ablate_heads` 효과, 무작위 초기화 + 100스텝 원점 반경 | `abs(attn.sum(-1) - 1.0).max() < 1e-5`, `0.45 <= mean_r <= 0.65` (이론치 `0.549`) |
| `test_5_h3_fast_grokking` | $n=32, q=4096, h=3, \sigma_\epsilon=0, R=20, D_0=50\text{K}$, 1,500 스텝 학습 (`BS=512, lr=5e-4`) | 최종 `val_coherence > 0.75` 및 `wb_grad` Top-3 Recall `== 1.0` |

---

## 7. `Exp 4` Grokking 지연 시 자율 진단 미니-그리드 (Autonomous Fallback)

만약 `Exp 4`의 `h=4, R=20`이 `10M` 관측 샘플 동안 `mean_r`이 `0.549` 부근에 고착되면, 전체 스위프를 중단하고 아래 **30분 진단 미니-그리드(8 runs, `h=4, n=64, sigma_e=0.0, R=20, D_total=10M`)** 를 먼저 실행해 `val_coherence > 0.5`를 가장 빨리 돌파하는 조합으로 `configs/pillar2_grokking_xai.yaml`을 업데이트한 뒤 `RESEARCH_LOG.md`에 기록합니다:
- `batch_size`: `{256, 1024}` (`2604.03903` 원문은 `256`!)
- `lr`: `{1e-4, 3e-4, 5e-4}` (warmup 500 steps)
- `weight_decay`: `{0.0, 1e-2}`
- `norm_first`: `{True, False}`

---

## 8. 표준 출력 스키마 및 6대 논문 Figure 사양 (`src/plot_figures.py`)

### 출력 경로 규칙
- `results/summaries/exp1_main.csv`
- `results/summaries/exp1_unknown_h.csv`
- `results/summaries/exp2_ora_audit.csv`
- `results/summaries/exp3_ring_lwe.csv` & `exp3_real_bkz.csv`
- `results/summaries/exp4_grokking_trajectories.json`
- `results/summaries/exp5_mysteries.json`
- `results/summaries/exp6_wb_vs_bb.csv`
- `results/summaries/exp7_end_to_end.csv`

### 자동 생성할 6대 핵심 Figure (`results/figures/*.png` + `.pdf`)
1. `fig1_snr_and_recovery_curves`: (a) 정리 3.2 이론치 vs. 실측 $\mathrm{SNR}_{\text{VM}}/\mathrm{SNR}_{\text{Euc}} \to \pi^2/6$, (b) Setting A (`n=256, log2 q=20`) $h_{\text{cool}}$별 복구율(20 secrets) 대조 (`B1`–`B3` vs `P1`–`P4`).
2. `fig2_phase_diagram_and_ora`: (a) Setting C 랩어라운드 상전이 히트맵($\Sigma_{\text{tot}}/q$ 축 위 `P4 - B3` 성공률 격차), (b) Exp 2 `ORA` 증강 상전이 곡선($\sigma_\epsilon$별 $w=2, 4$ 이득/손실).
3. `fig3_ring_lwe_and_ternary`: (a) 삼진 희소 벡터 추정 비교, (b) Ring-LWE (`n=128, 256`) & 실전 `fpylll` BKZ 교차검증 막대그래프.
4. `fig4_grokking_3phase_microscope`: Exp 4 대표 run($h=4, R=20$ vs $R=1, 100$)의 학습 스텝 $t$별 **3단 스택 그래프** — 상: `train/val_coherence` & `mean_r`, 중: `Support Enrichment Ratio` (M2) & `grad_attr`/`maxpool_freq` (M3), 하: 부분합 크기별 레이어 1–4 DFT 고조파 에너지 $E_{\text{DFT}}$ 히트맵 (M4).
5. `fig5_mysteries_and_ablation`: (a) Exp 5A 모델 스케일별 초기 그래디언트 SNR($R=1$ vs $R=20$), (b) Exp 5B $h_{\text{cool}}$ 증가에 따른 Grokking 지연 & `Emb3` 효과, (c) M5 Restricted/Excluded 인과 절제 막대그래프.
6. `fig6_wb_vs_bb_and_e2e`: (a) Exp 6 학습 스텝별 `A_enum` 및 AUC 곡선(`BB` vs `WB-Grad/Attn/Pool/Combined`) + 속도 배수 주석, (b) Exp 7 종단간 합성 벤치마크 추정률 & 총 비용 대조.
