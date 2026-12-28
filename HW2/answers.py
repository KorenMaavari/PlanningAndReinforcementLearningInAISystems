q4a = r"""
**Model.** The depth field $f:G\to\mathbb{R}$ is fixed but **unknown** to the agent and is revealed only by sampling, so the problem is
a POMDP in which $f$ is a static hidden part of the state (equivalently, a Bayes-adaptive / belief MDP over $f$):
$\langle\mathcal S,\mathcal A,\mathcal P,\mathcal R,\Omega,\mathcal O,\beta_0\rangle$ with a finite budget.

- **State** $s_t=(p_t,e_t,H_t,f)$, where:
  - $p_t\in V$ is the position and $e_t\in\{0,\dots,E_0\}$ the remaining energy;
  - $H_t\subseteq G\times\mathbb R$ holds the sampled cells and their values, and $G(H_t)=\{g:(g,\cdot)\in H_t\}$;
  - $f$ is hidden.
  - Static and known through `task_info`: the map size, $r$, the movement size $m$, the energy costs $c_{mv},c_{s},c_{no}$, and the obstacle set $O\subseteq V$ (the union of the vehicle boxes). The obstacles are not given to the AL and RL explorers, but those two never move through obstacles: AL teleports, and RL learns collisions from experience.
- **Actions** $A=\{N,S,E,W,\texttt{SAMPLE},\texttt{NO\_OP}\}$. For the **active learner**, the action is "choose $g\in G$, teleport there and `SAMPLE`" (or `NO_OP`), i.e. $A_{AL}=G\cup\{\texttt{NO\_OP}\}$, with no movement cost.
- **Transitions** are deterministic given $f$ and come from HW1:
  - A move $a$ goes to $p+k^*\delta_a$, where $k^*\le m$ is the largest prefix of `generate_path` that stays in bounds and outside $O$. A collision occurs iff $k^*<m$.
  - $e_{t+1}=e_t-c(a)$.
  - `SAMPLE` adds $(\kappa(p_t),f(\kappa(p_t)))$ to $H$, where $\kappa(p)=r\lfloor p/r\rfloor$.
  - $f$ never changes.
- **Observations** are $o_t=(p_t,e_t,\mathbf 1[\kappa(p_t)\in G(H_t)],v_t,\max H_t,\min H_t)$, where $v_t=f(\kappa(p_t))$ after a `SAMPLE` and $+\infty$ otherwise. $\mathcal O$ is deterministic. $\beta_0$ is a prior over $f$: the agents use a GP prior for AL and the planner, and none for RL.
- **Objective (deepest cell):** maximize $J=-\min_{(g,v)\in H_T}v$, the depth of the best sample at the end of the episode. For RL this is shaped into a per-step reward (Q4(d)).
- **Budget / termination:**
  - planner and RL: the episode ends when $e_t=0$, when $e_t<c(a)$, or on a collision (`end_episode_on_collision`);
  - AL: at most $K$ fresh samples (`max_samples`), or when $G(H_t)=G$;
  - planner: also when its policy returns `NO_OP` (no affordable unsampled cell is left).
"""


q4b = r"""
**Surrogate.** A GP with RBF kernel $k(x,x')=\exp(-\|x-x'\|^2/2\ell^2)$, inputs scaled to $[0,1]$, outputs standardized, and noise $10^{-4}$. The length-scale
$\ell\in\{0.05,\dots,0.4\}$ is chosen by maximizing the marginal likelihood. This gives the posterior $\mu_t(g)$ and $\sigma_t(g)$. The incumbent is $y^*_t=\min H_t$ (standardized).

**Acquisition** (Expected Improvement for minimization, $\xi=0.1$):

$$\mathrm{EI}_t(g)=(y^*_t-\mu_t(g)-\xi)\,\Phi(z)+\sigma_t(g)\,\phi(z),\qquad z=\frac{y^*_t-\mu_t(g)-\xi}{\sigma_t(g)}$$

$$\mathrm{score}_t(g)=\mathrm{EI}_t(g)+10^{-6}\sigma_t(g)+10^{-12}$$

With $H_t=\emptyset$ the score is $1/(1+\|g-\text{centre}\|/d)$, so the first query is the most central cell.

```
select_candidate_queries(obs, k):
    if obs is the reset observation (E = E0, no value):  H <- {}        # new episode
    if obs.value is finite:  H <- H ∪ {(κ(obs.position), obs.value)}
    U <- G \ cells(H)
    if U = {}:  return []                                 # ends the episode
    fit GP on H (choose ℓ by max marginal likelihood)
    s(g) <- score(g) for all g in U
    C <- top-k cells of U by s;  cache s for C
    return C

get_query_score(g):
    return 0 if g ∈ cells(H) else cached s(g)  (computed from the GP if not cached)

explorer: g* <- argmax_{g in C} score(g); teleport to g*; SAMPLE if score > 0 else NO_OP
```

**Properties.**
1. **Validity:** every candidate is a sampling-grid corner $(ir,jr)\in G$ inside the map and has not been sampled. Every unsampled cell has a score $\ge10^{-12}>0$, so the explorer always issues a *fresh* `SAMPLE`: no budget is wasted on `NO_OP` or repeats.
2. **Budget / termination:** each step consumes exactly one fresh sample, so the episode ends after $\min(K,|G|)$ steps. When $G$ is exhausted the empty candidate list ends it.
3. **Monotone, anytime incumbent:** $\min H_{t+1}\le\min H_t$. Stopping at any time returns the best sample found so far.
4. **Runtime per decision:** $O(L n^3+|G|\,n^2+|G|\log|G|)$ with $n=|H_t|\le K$ and $L=6$ length-scales. That is under 1 ms for $|G|=121$, $K=15$.
5. **No regret in the limit:** with an unlimited budget every cell is eventually sampled (the score is positive on $U$), so the true minimum is found after at most $|G|$ samples.
"""


q4c = r"""
**Offline (`init_policy_fn`):** build the movement graph $\mathcal G=(N,E)$ by search from $p_0$:
- nodes: $N=\{p_0+m(i,j)\}\cap V$ reachable from $p_0$;
- edges: $(p\xrightarrow{a}p+m\delta_a)\in E$ iff every cell of `generate_path`$(p,p+m\delta_a)$ is in bounds and outside every obstacle box $O$.

Then install `SAMPLE` at $p_0$.

**Online (`update_policy_fn`, a receding-horizon replanner, after every step):**

```
on step (obs -> next_obs = (p, e, value)):
    if action = SAMPLE and value finite:  H <- H ∪ {(κ(p), value)}
    if terminated:  π(p) <- NO_OP;  return
    (dist, parent) <- BFS(𝒢, p)                          # shortest move counts
    T <- { g unsampled : ∃ node q with κ(q)=g, dist(q)·c_mv + c_s ≤ e }   # affordable
    if T = {}:  π(p) <- NO_OP;  return                    # stop
    for g in T:  q_g <- reachable node of cell g with minimal dist
                 cost(g) <- dist(q_g)·c_mv + c_s
    g* <- argmax_{g in T} score(g) / cost(g)^{1/2}        # GP-EI score of Q4(b)
    route <- BFS path p -> q_{g*}
    for (node, action) in route:  π(node) <- action
    π(q_{g*}) <- SAMPLE
```

The exponent $1/2$ trades information against travel: cheap nearby cells are preferred, but far, promising cells can still win.

**Soundness.**
- *Legal moves.* The env executes a move by walking the same `generate_path` cells and stops at the first cell that is out of bounds or occupied. An edge is in $E$ only if all of those cells are free, so executing $a$ at $p$ lands exactly on $p+m\delta_a$ with no collision. Obstacles are static, so this holds for the whole episode. Every installed move is an edge on a BFS path, hence legal (and never terminal under `end_episode_on_collision`).
- *Executable `SAMPLE`.* Let $d$ be the number of moves on the route. The target is chosen only if $d\,c_{mv}+c_s\le e_t$. Each move costs exactly $c_{mv}$, so on arrival the energy is $e_t-d\,c_{mv}\ge c_s$. Replanning at intermediate steps uses the true remaining energy, so the invariant "remaining energy ≥ cost of the remaining route" is preserved: by induction, each executed action is affordable.
- *Termination:* each step costs ≥ 1 energy, and `NO_OP` is installed when nothing is affordable, so the episode is finite.

**Completeness / optimality** (for the plan class "shortest route to one target, then sample"):
- BFS with unit edge costs is complete and returns minimum-move paths (Russell & Norvig, *AIMA*, Ch. 3; Cormen et al., *CLRS* §22.2). So the route to the chosen target is **energy-optimal**, and a target is found whenever *any* unsampled cell is reachable within budget.
- The planner therefore never stops while an affordable, reachable, unsampled cell exists. It eventually samples every reachable cell if the energy allows, and so finds the true deepest reachable cell given enough energy.
- The **order** of targets is greedy (one-step look-ahead with replanning). Choosing an optimal sampling tour under a budget is an orienteering problem, which is NP-hard (Golden et al., 1987), so it is not globally optimal.

**Runtime.**
- Graph construction: $O(|N|\cdot4\cdot m\cdot|O_v|)$, where $m$ is the movement size (cells per path) and $|O_v|$ the number of vehicle boxes, i.e. the obstacle-checking cost per cell.
- Per step: $O(|N|+|E|)$ for BFS, plus $O(Ln^3+|G|n^2)$ for the GP.
- With $|N|\le|G|=121$ this is about 10 ms offline and a few ms per step, far below the 5-minute cap.
"""


q4d = r"""
**State key:** $\phi(o)=(p,\ \texttt{sampled\_before})$, i.e. the position and whether its cell was already sampled.

**Reward:**

$$r=\begin{cases}-0.1 & a\neq\texttt{SAMPLE}\\-0.5 & \texttt{SAMPLE},\ \text{cell already sampled}\\1-\frac{v-\min H}{\max H-\min H} & \texttt{SAMPLE},\ \text{fresh cell (1 if }\max H=\min H)\end{cases}$$

A fresh sample therefore earns $1$ at the running deepest value, decreasing to $0$ at the running shallowest. The reward is scale-free.

```
params: α=0.2, γ=0.95, ε0=1, ε_min=0.05, λ=0.999, Q_init=1
for episode k = 0,1,...:
    ε_k <- max(ε_min, ε0 · λ^k)                         # epsilon_update_fn
    s <- φ(o_0)
    while not terminated:
        A(s) <- actions allowed by info.action_mask
        a <- uniform(A(s)) w.p. ε_k, else argmax_{a in A(s)} Q(s,a)  (random tie-break)
        execute a, observe r, o', done;   s' <- φ(o')
        for x in {s, s'} never seen:  Q(x,·) <- Q_init     # optimistic initialisation
        y <- r                                    if done
             r + γ · max_{a' in A(s')} Q(s',a')   otherwise
        Q(s,a) <- Q(s,a) + α (y − Q(s,a))                 # step_update_fn
        s <- s'
    (episode_update_fn: no-op)
```

**Convergence of tabular Q-learning** (Watkins & Dayan 1992; Jaakkola, Jordan & Singh 1994). $Q_t\to Q^*$ with probability 1 if:
1. the problem is a finite **MDP**, i.e. the state used is Markov, and rewards are bounded;
2. every pair $(s,a)$ is updated **infinitely often** (for example, ε-greedy with ε > 0 at all times or decaying slowly enough, GLIE);
3. the step sizes satisfy the Robbins–Monro conditions: $\sum_t\alpha_t(s,a)=\infty$ and $\sum_t\alpha_t^2(s,a)<\infty$;
4. $\gamma<1$, or an episodic task where every policy terminates.

**How a finite HW2 run only approximately meets these:**
- **Markov state (1):** the key drops $e_t$ and $H_t$, but the reward depends on the running min and max of $H_t$, and termination depends on $e_t$. So $\phi$ aggregates states and the process is *not* an MDP in $\phi$. Q-learning approximates a fixed point of an aggregated problem, not $Q^*$.
- **Infinitely many visits (2):** we run 3,000–5,000 episodes with ε floored at 0.05 from about episode 3,000. Far cells and rare actions are visited a finite, sometimes small, number of times. Optimistic $Q_{init}$ helps, but coverage is still finite.
- **Step sizes (3):** a constant $\alpha=0.2$ violates $\sum\alpha^2<\infty$. Q tracks a moving average and keeps fluctuating rather than converging.
- **Discounting (4):** $\gamma=0.95<1$ and episodes terminate through energy, so this condition does hold.
"""


q4e = r"""
**Strongest guarantees before execution: the planner.**
- Before acting, it can *prove* that every installed move is collision-free and every `SAMPLE` is affordable, using the known geometry and the energy invariant.
- Its routes are shortest (BFS is complete and optimal). It never stops early while an affordable unsampled cell is reachable.
- The AL explorer has only weaker, model-free guarantees (valid fresh queries, a budget bound, a monotone incumbent), because it ignores movement.
- RL gives *no* guarantee before training. Its convergence guarantee is only asymptotic, and it does not apply here (non-Markov key, constant α).

**Most naturally anytime: the active learner.**
- Each step is one complete "query → observe → update" cycle and the incumbent $\min H_t$ improves monotonically.
- It can be stopped after any sample, and each decision costs well under a millisecond.
- The planner is also anytime in that it replans every step, but part of its budget goes to travel.
- RL is anytime only across episodes, and its intermediate greedy policies can be poor.

**Improves from repeated interaction: RL.**
- It is the only method that carries knowledge (the Q-table) across episodes on the same map. Its policy improves with experience, without a model of the dynamics or rewards.
- AL and the planner learn *within* an episode (the GP is refit as samples arrive), but they restart from the prior every episode. Their performance on episode $k+1$ is the same as on episode $k$.

**Trade-off in practice:**
- AL needs the fewest samples but assumes teleportation.
- The planner is the most reliable under physical constraints, but needs the map geometry.
- RL needs thousands of episodes on the same map, but in principle no model.
"""


q5a = r"""
Each particle is a point mass on the discrete hypothesis times a Gaussian over the depth. The belief is the weighted mixture

$$\hat\beta_t(M=m,\ D_g\in dd)=\sum_{i=1}^{N}w_t^i\ \delta_{m_t^i}(m)\ \mathcal N\big(d;\ \mu_t^i,\ v_t^i\big)\,dd,\qquad \sum_i w_t^i=1$$

Equivalently:
- the marginal over hypotheses is $\hat P(M=m\mid h_t)=\sum_i w_t^i\,\mathbf 1[m_t^i=m]$;
- the depth marginal is a Gaussian mixture, $\hat p(d\mid h_t)=\sum_i w_t^i\,\mathcal N(d;\mu_t^i,v_t^i)$, with mean $\sum_i w_t^i\mu_t^i$.
"""


q5b = r"""
```
RBPF-Update(B_t = {(m^i, w^i, μ^i, v^i)}_{i=1..N}, action a, observation o = (z, y if a = SAMPLE at g)):
    # 1. Predict  (sample the hard discrete part, propagate the Gaussian exactly)
    for i = 1..N:
        m^{i,+} ~ P(M_{t+1} | M_t = m^i, a)        # static map:  m^{i,+} = m^i
        μ^{i,+} <- μ^i ;  v^{i,+} <- v^i (+ q if depth drifts)   # static depth: unchanged

    # 2. Correct  (weight by the observation likelihood; analytic in D_g)
    for i = 1..N:
        w̃^i <- w^i · P(Z = z | M = m^{i,+})
        if a = SAMPLE at g:
            S_i  <- v^{i,+} + σ_y²
            w̃^i <- w̃^i · N(y; μ^{i,+}, S_i)          # marginal likelihood, D_g integrated out
            K_i  <- v^{i,+} / S_i
            μ^i  <- μ^{i,+} + K_i (y − μ^{i,+})          # Kalman / Gaussian conditioning
            v^i  <- (1 − K_i) v^{i,+}
        else:
            μ^i, v^i <- μ^{i,+}, v^{i,+}                # no depth measurement, no change
        m^i <- m^{i,+}

    # 3. Normalize
    W <- Σ_i w̃^i ;   w^i <- w̃^i / W
    # (if W = 0: the observation is impossible under all particles -> re-initialise from the prior)

    # 4. Optional resampling
    N_ess <- 1 / Σ_i (w^i)²
    if N_ess < threshold (e.g. N/2):
        draw N indices j_1..j_N ~ Categorical(w^1..w^N)
        B <- {(m^{j_k}, 1/N, μ^{j_k}, v^{j_k})}_{k=1..N}    # copy the Gaussians along
    return B_{t+1}
```
"""


q5c = r"""
The prior is $D_g\sim\mathcal N(\mu_i,v_i)$ and the measurement model is $Y\mid D_g\sim\mathcal N(D_g,\sigma_y^2)$. Let $S_i=v_i+\sigma_y^2$.

**Posterior.** By Bayes' rule, $p(d\mid y)\propto\exp\!\left(-\frac{(d-\mu_i)^2}{2v_i}-\frac{(y-d)^2}{2\sigma_y^2}\right)$. This is Gaussian in $d$, and completing the square gives:

- **precision** $\frac1{v_i'}=\frac1{v_i}+\frac1{\sigma_y^2}$, so $v_i'=\frac{v_i\sigma_y^2}{v_i+\sigma_y^2}=\frac{v_i\sigma_y^2}{S_i}=(1-K_i)v_i$;
- **mean** $\mu_i'=v_i'\left(\frac{\mu_i}{v_i}+\frac{y}{\sigma_y^2}\right)=\frac{\sigma_y^2\mu_i+v_i y}{S_i}=\mu_i+K_i(y-\mu_i)$,

with gain $K_i=\frac{v_i}{S_i}$. The posterior is a precision-weighted average of the prior mean and the measurement.

**Likelihood term for the particle** (integrate $D_g$ out):

$$p(y\mid M=m^i,h_t)=\int\mathcal N(y;d,\sigma_y^2)\,\mathcal N(d;\mu_i,v_i)\,dd=\mathcal N(y;\ \mu_i,\ S_i)=\frac1{\sqrt{2\pi S_i}}\exp\!\left(-\frac{(y-\mu_i)^2}{2S_i}\right)$$

This holds because $Y=D_g+\epsilon$ is a sum of independent Gaussians, so its mean is $\mu_i$ and its variance is $v_i+\sigma_y^2$.
"""


q5d = r"""
Here $y=-92$ and $\sigma_y^2=9$.

**1. Posterior Gaussians** ($S_i=v_i+9$, $K_i=v_i/S_i$):

| particle | $S$ | $K$ | $\mu'=\mu+K(y-\mu)$ | $v'=v\sigma_y^2/S$ |
|---|---:|---:|---:|---:|
| A | $34$ | $25/34\approx0.735$ | $-100+0.735\cdot8\approx\mathbf{-94.12}$ | $225/34\approx\mathbf{6.62}$ |
| B | $25$ | $16/25=0.64$ | $-80+0.64\cdot(-12)=\mathbf{-87.68}$ | $144/25=\mathbf{5.76}$ |

So the posteriors are $D_g\mid A\sim\mathcal N(-94.12,\,6.62)$ and $D_g\mid B\sim\mathcal N(-87.68,\,5.76)$.

**2. Weights.** The likelihoods are:
- $\mathcal N(-92;-100,34)=\frac{e^{-64/68}}{\sqrt{2\pi\cdot34}}\approx\frac{0.390}{14.62}\approx0.02669$
- $\mathcal N(-92;-80,25)=\frac{e^{-144/50}}{\sqrt{2\pi\cdot25}}\approx\frac{0.0561}{12.53}\approx0.004479$

The unnormalized weights are:
- $\tilde w_A=0.6\cdot0.8\cdot0.02669\approx0.012813$
- $\tilde w_B=0.4\cdot0.2\cdot0.004479\approx0.000358$

Normalizing gives $w_A\approx\mathbf{0.973}$ and $w_B\approx\mathbf{0.027}$ (a ratio of about $35.8:1$). Both the sensor ($Z=1$ favours A, $0.8$ vs $0.2$) and the depth ($-92$ is closer to A's prediction) favour A.

The posterior mean depth is $0.973\cdot(-94.12)+0.027\cdot(-87.68)\approx-93.94$.

**3. Effective sample size**

$$N_{ess}=\frac1{0.973^2+0.027^2}\approx\frac1{0.9471}\approx\mathbf{1.056}$$

**4. Resample?** Yes. $N_{ess}\approx1.06<1.5$: almost all the mass is on one particle, so the filter should resample (and would most likely end up with copies of particle A).
"""


q5e = r"""
**An ordinary particle filter** samples both $M$ and $D_g$, i.e. particle $i$ holds a single value $d^i$. Its weight after a sample is $w^i\propto w^i\,P(z\mid m^i)\,\mathcal N(y;d^i,\sigma_y^2)$.
- With a small $\sigma_y^2$ (here $9$, a standard deviation of 3), a particle gets non-negligible weight only if it was *lucky* enough to have drawn $d^i$ within a few units of $y$. Almost all particles get near-zero weight, the weights degenerate ($N_{ess}\to1$), and many particles are needed.
- $D_g$ is **static**, so after resampling the surviving $d^i$ values are only copied, never moved. The filter suffers sample impoverishment and cannot refine its estimate of $D_g$ below the spacing of the surviving particles.

**The structured (Rao-Blackwellized) filter** keeps $p(D_g\mid m^i,h_t)$ in closed form.
- Its weight uses the *marginal* likelihood $\mathcal N(y;\mu_i,v_i+\sigma_y^2)$, which integrates over all depths the particle considers plausible. The weight is a smooth function of how well the whole hypothesis explains $y$, not of one random draw. No luck is needed.
- The depth estimate inside each particle is updated **exactly** (Kalman conditioning), so it keeps sharpening with every sample and never impoverishes.
- **Formally:** by the Rao–Blackwell theorem / law of total variance, $\operatorname{Var}\big(\mathbb E[h(M,D)\mid M]\big)\le\operatorname{Var}\big(h(M,D)\big)$. Replacing the sampled $D_g$ with its exact conditional expectation can only reduce the variance of the importance weights and of the estimates (Doucet et al., 2000).
- **In practice:** particles are only needed for the hard, discrete $M$. Far fewer particles give the same accuracy, and the variance of the weights is lower, so resampling is needed less often.
"""
