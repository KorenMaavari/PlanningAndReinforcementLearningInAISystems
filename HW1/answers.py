q1 = r"""
This is a deterministic, fully observable sequential decision problem. Meaning it is a deterministic state model ($s_0\in S$, $A(s)\subseteq A$, $s'=f(a,s)$) where success is measured by cumulative reward and not by a goal set. Or in other words, it is a deterministic MDP whose transition probabilities are all 0 or 1:

$$\mathcal{M}_1=\langle S,\ A,\ A(\cdot),\ f,\ R,\ s_0,\ S_T,\ \gamma\rangle $$

Fixed parameters (part of the model, not of the state):

- Map points $\mathcal{X}=\{0,\dots,\bar X\}\times\{0,\dots,\bar Y\}$, with $\bar X$ = dim_x and $\bar Y$ = dim_y
- Depth $z:\mathcal{X}\to\mathbb{R}$, with $z(x,y)$ = depth_map[y, x]. When the map is generated from pits, $z(x,y)=-\sum_{i=1}^{K}w_i\,\mathcal{N}\big(\tfrac{x}{\bar X},\tfrac{y}{\bar Y}|\mu_i,\sigma_i\big)$, so deeper points have more negative values
- Sampling resolution $\rho$ = sampling_res. The sampling cell of $p=(x,y)$ is $\kappa(p)=(\lfloor x/\rho\rfloor,\lfloor y/\rho\rfloor)\in\mathcal{K}$. Its value is the depth at its bottom-left corner: $v(k)=z(\rho k_x,\rho k_y)$
- In terms of obstacles, each vehicle $(b_j,\ell_j)$ covers the square $\{q: b_j\le q\le b_j+\ell_j\}$ (componentwise). Let $\mathcal{V}$ be their union. A point $q$ is blocked iff $q\notin\mathcal{X}$ or $q\in\mathcal{V}$
- Movement size m and unit steps $\delta_N=(0,1)$, $\delta_S=(0,-1)$, $\delta_E=(1,0)$, $\delta_W=(-1,0)$
- Energy budget $E_0$ and positive integer action costs $c(a)\in\{c_{\text{move}},c_{\text{sample}},c_{\text{noop}}\}$

States:

$$S=(\mathcal{X}\setminus\mathcal{V})\times\{0,\dots,E_0\}\times 2^{\mathcal{K}}\times\{0,1\},\qquad s=(p,\,e,\,C,\,\tau)$$

Here p is the position, e the remaining energy, and $C\subseteq\mathcal{K}$ the set of cells already sampled in this episode (the keys of sampled_cells. the stored values are $v(k)$). The flag $\tau$ marks an episode that ended early: a collision with end_episode_on_collision=True, or an action that needed more energy than was left

C must be part of the state. The observation alone (position, energy, the flag of the current cell, value, max, min) is not Markov: whether a later SAMPLE somewhere else is new depends on the whole set C. In factored form, the state has one Boolean variable per sampling cell, so $|S|$ grows like $2^{|\mathcal{K}|}$

The initial state is $s_0=(p_0,E_0,\varnothing,0)$. The terminal states are $S_T=\{s: e=0 \text{ or } \tau=1\}$. They are absorbing and give reward 0

In terms of actions, $A=\{N,S,E,W,\mathtt{SAMPLE},\mathtt{NO\_OP}\}$ (Discrete(6)). The applicable actions are $A(s)=\{a\in A: c(a)\le e\}$. The action_mask marks the subset of $A(s)$ that is guaranteed to cause no collision: every non-move action, plus each move whose whole path $p+k\delta_a$, $k=1,\dots,m$, is free

Transition function (deterministic), for $s\notin S_T$ and $a\in A(s)$:

$$
f(a,s)=\begin{cases}
\big(p+k^{\star}\delta_a,\ e-c_{\text{move}},\ C,\ \chi\cdot\mathbf{1}[\text{end on collision}]\big) & a\in\{N,S,E,W\}\\
\big(p,\ e-c_{\text{sample}},\ C\cup\{\kappa(p)\},\ 0\big) & a=\mathtt{SAMPLE}\\
\big(p,\ e-c_{\text{noop}},\ C,\ 0\big) & a=\mathtt{NO\_OP}
\end{cases}
$$

Here $k^{\star}(s,a)=\max\{k\in\{0,\dots,m\}:\ p+j\delta_a \text{ is free for all } j=1,\dots,k\}$ is the number of unit steps actually made: the vehicle stops just before the first blocked point. The collision indicator is $\chi=\mathbf{1}[k^{\star}<m]$. If $c(a)>e$, then $f(a,s)=(p,e,C,1)$: the episode ends with reward 0.

In terms of reward, it depends only on s and a, because $s'$ is determined by them. Writing $\kappa=\kappa(p)$:

$$
R_{\text{explore}}(s,a)=\begin{cases}+1 & a=\mathtt{SAMPLE},\ \kappa\notin C\\ -0.5 & a=\mathtt{SAMPLE},\ \kappa\in C\\ -0.1 & \text{otherwise}\end{cases}
\qquad
R_{\text{gap}}(s,a)=\begin{cases}v(\kappa)-\max_{k\in C\cup\{\kappa\}}v(k) & a=\mathtt{SAMPLE},\ \kappa\notin C\\ -0.5 & a=\mathtt{SAMPLE},\ \kappa\in C\\ -0.1 & \text{otherwise}\end{cases}
$$

We note that $R_{\text{gap}}=\min\{0,\ v(\kappa)-\max_{k\in C}v(k)\}\le 0$. It is 0 for the first sample and whenever the new sample is a new running maximum, and it becomes more negative the further the sample lies below the best value seen so far.

The observation is so that after action $a_t$, the agent receives:

$$o_{t+1}=\Big(p_{t+1},\ e_{t+1},\ \mathit{sb},\ \mathit{val},\ \max_{k\in C_{t+1}}v(k),\ \min_{k\in C_{t+1}}v(k)\Big)$$

with $\max\varnothing=-\infty$ and $\min\varnothing=+\infty$.

- After a SAMPLE: $\mathit{sb}=\mathbf{1}[\kappa(p_t)\in C_t]$ and $\mathit{val}=v(\kappa(p_t))$
- After any other action: $\mathit{sb}=\mathbf{1}[\kappa(p_{t+1})\in C_{t+1}]$ and $\mathit{val}=+\infty$ (the default value)

The model is fully observable, meaning the agent always knows $s_t$, so it needs no belief.

- p and e are observed directly
- $C_t$ follows from $s_0$ and the agent's own actions, because f is deterministic
- The static map information (bounds and other vehicles) is available through get_invariant_information

Whether the depth map z is known is a different question. It concerns the model, not the state: if z is known, this is a planning problem. if it is unknown, z must be learned from the samples.

Every step costs at least $c_{\min}=\min_a c(a)\ge 1$, so every episode ends within $H=\lfloor E_0/c_{\min}\rfloor$ steps (a finite, episodic task). The objective is to maximise the return

$$G_0=\sum_{t=0}^{T-1}\gamma^{t}R_{t+1},\qquad R_{t+1}=R(s_t,a_t),\qquad \gamma\in(0,1]\ \ (\gamma=1 \text{ is well defined})$$

$s_0$ is known and f is deterministic, so any policy produces a single trajectory. A solution can therefore be an open-loop plan

$$(a_0,\dots,a_{T-1})\in\arg\max\sum_{t}\gamma^{t}R(s_t,a_t)\quad\text{s.t.}\quad s_{t+1}=f(a_t,s_t),\ \ a_t\in A(s_t)$$

It can be found by search over the state graph. The graph is acyclic because e strictly decreases at every step.
"""


q2 = r"""
Now we have a fully observable Markov decision process $(S,A,P,R,\gamma)$, together with an initial state and terminal states:

$$\mathcal{M}_2=\langle S,\ A,\ P,\ R,\ \gamma,\ s_0,\ S_T\rangle $$

$S$, $A$, $A(s)$, $s_0$, $S_T$, $\gamma$ and all map parameters are exactly as in question 1. The deterministic function f(a,s) of question 1 is used below as a building block. Only the dynamics change because ocean currents can make a movement action go in the wrong direction.

The right turn is $\mathrm{rt}(N)=E$, $\mathrm{rt}(E)=S$, $\mathrm{rt}(S)=W$, $\mathrm{rt}(W)=N$ (WRONG_TURN_ACTION). The success probability is $\theta$ = success_probability $=0.8$.

For $s=(p,e,C,0)\notin S_T$ and $a\in A(s)$ (that is, $c(a)\le e$):

$$
P(s'\mid s,a)=\begin{cases}
\theta\,\mathbf{1}\big[s'=f(a,s)\big]+(1-\theta)\,\mathbf{1}\big[s'=f(\mathrm{rt}(a),s)\big] & a\in\{N,S,E,W\}\\
\mathbf{1}\big[s'=f(a,s)\big] & a\in\{\mathtt{SAMPLE},\mathtt{NO\_OP}\}
\end{cases}
$$

Written out for a move $a$:

- With probability $\theta$: $s'=(p+k^{\star}(s,a)\,\delta_a,\ e-c_{\text{move}},\ C,\ \cdot)$
- With probability $1-\theta$: $s'=(p+k^{\star}(s,\mathrm{rt}(a))\,\delta_{\mathrm{rt}(a)},\ e-c_{\text{move}},\ C,\ \cdot)$

In both cases the collision check of question 1 runs along the direction actually taken. If both outcomes give the same state (for example, both directions are blocked at the first step), the two terms merge and that state has probability 1.

Two special cases:

- If $c(a)>e$, then $P\big((p,e,C,1)\mid s,a\big)=1$. The energy check happens before the random effect
- Terminal states are absorbing

Each row sums to 1. The process is Markov because the outcome of the current is drawn independently at every step: $P(S_{t+1}\mid S_t,A_t,\text{history})=P(S_{t+1}\mid S_t,A_t)$.

The environment computes the reward from the intended action $a$ and the post-action observation. Every movement gives -0.1 wherever it ends, and SAMPLE and NO_OP are never perturbed. Hence $R(s,a,s')$ equals the $R(s,a)$ of question 1 (explore or gap-to-max), and the expected reward is:

$$R(s,a)=\sum_{s'}P(s'\mid s,a)\,R(s,a,s')=R_1(s,a)$$

The currents change where the vehicle ends up (and therefore which cells it can sample later, and whether it collides), not the immediate reward.

As in question 1, the problem is fully observable, meaning the realized position is part of the observation, so the agent knows $S_{t+1}$ before it chooses $A_{t+1}$.

A fixed plan is no longer enough, because the same plan can end in different states. A solution is a closed-loop policy $\pi:S\to A$ that reacts to the state actually reached. Its value is:

$$V^{\pi}(s)=\mathbb{E}^{\pi}\Big[\sum_{t=0}^{T-1}\gamma^{t}R_{t+1}\ \Big|\ S_0=s\Big]$$

The optimal values satisfy the bellman optimality equation

$$V^*(s)=\max_{a\in A(s)}\sum_{s'}P(s'\mid s,a)\big[R(s,a,s')+\gamma V^*(s')\big],\qquad V^*(s)=0\ \text{ for } s\in S_T$$

with $\pi^*(s)\in\arg\max_a$ of the right-hand side. Every transition lowers e, so the states can be ordered by energy and $V^*$ computed exactly by backward induction over $e=0,1,\dots,E_0$.

Remarks:

- The uncertainty here is aleatoric (built into the currents), so more data cannot remove it
- With $\theta=1$ the model reduces to $\mathcal{M}_1$
- The action mask is computed for the intended direction only. A move that the mask marks as available can still collide, with probability up to $1-\theta$, through a wrong turn
"""


q3 = r"""
Here is a POMDP. The MDP is extended with an observation space, an observation model and an initial belief:

$$\mathcal{M}_3=\langle S,\ A,\ P,\ R,\ \gamma,\ \Omega,\ O,\ \beta_0\rangle \quad(\text{plus terminal states } S_T)$$

In POCalderaEnv the agent has no access to the invariant information of the environment. get_invariant_information() raises an error, and the notebook names "the full map" and "the location of obstacles" as examples. Both become hidden, static components of the state:

- the obstacle layout $\omega$ (positions and sizes of the other vehicles), which the agent senses only locally, through the new 8-ray sensor
- the depth field z, which the agent senses only at the cells it samples, through the value component

The state of the system is $s=(p,e,C,\tau,\omega,z)$:

- $(p,e,C,\tau)$ are as in question 1. This is the part the agent knows exactly
- $\omega\in\mathcal{W}$ is the obstacle layout. The set of vehicles $(b_j,\ell_j)$, or equivalently the occupied set $\mathcal{V}_\omega\subseteq\mathcal{X}$. A point is blocked under $\omega$ iff $q\notin\mathcal{X}$ or $q\in\mathcal{V}_\omega$
- $z:\mathcal{X}\to\mathbb{R}$ is the depth field, with cell values $v_z(k)=z(\rho k_x,\rho k_y)$
- $\omega$ and z are static during an episode: $\omega'=\omega$ and $z'=z$

The actions, the costs and the terminal states are as in question 1.

As a reward, we use the $R_{\text{explore}}$ or the $R_{\text{gap}}$ of question 1, with v replaced by $v_z$. $R_{\text{gap}}$ therefore depends on the hidden field z. neither reward depends on $\omega$.

POCalderaEnv extends CalderaEnv, so the dynamics are the deterministic ones of question 1, with $(\omega,z)$ carried along unchanged. However, the motion now depends on the hidden layout:

$$P(s'\mid s,a)=\mathbf{1}\big[s'=f_\omega(a,s)\big]$$

where $f_\omega$ is the f from question 1 with "blocked" evaluated under $\omega$. If the currents of task 2 were added, P would be the kernel of question 2 (with $f_\omega$). the POMDP structure would not change.

The observation space is:

$$\Omega=\mathcal{X}\times\{0,\dots,E_0\}\times\{0,1\}\times\bar{\mathbb{R}}^{3}\times\{0,1\}^{8},\qquad o=(p,e,\mathit{sb},\mathit{val},\max,\min,\eta)$$

The first six components are defined as in question 1, with $v_z$ in place of v. After a SAMPLE, $\mathit{val}=v_z(\kappa(p))$ is an exact reading of the hidden field at one cell. The new component is an 8-ray obstacle sensor. For each direction $d\in(N,NE,E,SE,S,SW,W,NW)$, with step $\delta_d\in\{-1,0,1\}^2$ (DIRECTION_STEPS) and range r = observability_distance:

$$\eta_d(s')=\mathbf{1}\Big[\exists\,k\in\{1,\dots,r\}:\ p'+k\,\delta_d\in\mathcal{V}_\omega\Big]$$

- Distance is measured in steps along the ray, which is the chebyshev distance. For example, from (5,5) an obstacle at (10,10) is detected iff $r\ge 5$
- The sensor detects other vehicles. A ray that leaves the map simply ends, because the map edge is not hidden. The agent knows the map size and its own position

The observation is a deterministic function $o=h(s,a,s')$, so:

$$O(o\mid s,a,s')=\mathbf{1}\big[o=h(s,a,s')\big]$$

Sensing is noise-free but incomplete. One bit per ray, with no distance or size, and nothing about points off the rays or beyond r. The model conditions on s as well as $s'$ because, after a SAMPLE, $\mathit{sb}$ reports the cell's status before the action. If the outcome of the last action is added to the state, this becomes the usual $O(o\mid s',a)$.

The agent knows its own initial position, energy and (empty) sample set, but not the layout or the field:

$$\beta_0(s)=\mathbf{1}\big[p=p_0,\ e=E_0,\ C=\varnothing,\ \tau=0\big]\cdot\beta_0(\omega,z)$$

where $\beta_0(\omega,z)$ is a prior, for example $\beta_0(\omega)\,\beta_0(z)$ with a prior over obstacle layouts and a prior over depth fields (such as a prior over the pit parameters of the Gaussian-mixture model).

The general update rule (predict, sense, normalise) is

$$\beta_{t+1}(s')\ \propto\ \sum_{s}O(o_{t+1}\mid s,a_t,s')\,P(s'\mid s,a_t)\,\beta_t(s)$$

Since p, e and c are known exactly and $(\omega,z)$ never change, the belief is effectively over $(\omega,z)$ only:

$$\beta_{t+1}(\omega,z)\propto\beta_t(\omega,z)\cdot\mathbf{1}\big[(\omega,z) \text{ is consistent with } (a_t,o_{t+1})\big]$$

A hypothesis is consistent if it agrees with everything observed so far:

- every ray reading $\eta$
- the observed motion, meaning if a move stopped after $k^{\star}<m$ steps, the point $p+(k^{\star}+1)\delta_a$ is blocked. and if it completed, all m points along its path were free
- every sampled value hold $v_z(\kappa)=\mathit{val}$ for each sampled cell $\kappa$

A policy maps beliefs (equivalently, action–observation histories) to actions, $\pi:\mathcal{B}\to A$. The objective is to maximise $\mathbb{E}\big[\sum_t\gamma^t R_{t+1}\big]$. Actions now have information value which is moving to sense the surroundings can pay off by preventing later collisions, and a sample is worth taking partly for what it reveals about z.

Remarks

- The uncertainty is epistemic because $\omega$ and z are fixed but unknown, and the uncertainty shrinks as observations accumulate. This contrasts with the aleatoric currents of question 2. The dynamics are deterministic, yet to the agent the outcome of a move is uncertain, because $f_\omega$ depends on the unknown $\omega$
- If the layout and the map are known (for example, if external code treats the environment as fully observable via full_observability=True), or if $\beta_0$ puts all its mass on the true $(\omega,z)$, the model reduces to $\mathcal{M}_1$
"""


q4 = r"""
See `q4a` through `q4e`.
"""


q4a = r"""
The vessel prepares 3 cartridges before the survey, so $X_1=3$. Each episode then follows this rule:

$$X_{n+1}=g(X_n,D_n),\qquad g(i,d)=\begin{cases} i-d, & d<i \quad(\text{some cartridges remain})\\ 3, & d\ge i \quad(\text{all used, so replenish})\end{cases}$$

- If d<i, then $i-d\in\{1,\dots,i-1\}$
- If $d\ge i$, the next state is 3

Starting from {1,2,3}, the chain therefore always stays in {1,2,3}. It never starts an episode with 0 cartridges, because an empty stock is immediately refilled, and it never holds more than 3.

According to markov property, $X_1,\dots,X_n$ are functions of $X_1$ and $D_1,\dots,D_{n-1}$ only. The demands are independent, so $D_n$ is independent of $(X_1,\dots,X_n)$. And that's why the following formula is true:

$$P(X_{n+1}=j\mid X_n=i,X_{n-1}=i_{n-1},\dots,X_1=i_1)=P\big(g(i,D_n)=j\big)=P\big(g(i,D)=j\big)$$

This depends only on (i,j). The past adds no information once the current stock is known, which is the markov property. Because the $D_n$ are identically distributed, it also does not depend on n, and that's why the chain is time-homogeneous.

This is the standard construction of a markov chain. State = function of (previous state, fresh i.i.d. noise). The replenishment rule is a fixed policy and nobody makes a choice, so the result is a markov chain rather than an MDP. It would become an MDP if the manager could choose how many cartridges to prepare.

The model relies on two things: the rule depends only on the current stock, and the demands are independent across episodes. If for example, the demand depended on the previous episode (persistent currents), $X_n$ alone would no longer be a markov state and would need to be augmented.
"""


q4b = r"""
The entry in row i and column j is $P_{ij}=P(X_{n+1}=j\mid X_n=i)=\sum_{d:\,g(i,d)=j}P(D=d)$. Each row comes from splitting the demand into cases:

- $X_n=1$: d=0 leaves 1, so $P_{11}=P(D=0)=0.368$. $d\ge1$ uses the last cartridge and the stock is replenished, so $P_{13}=P(D\ge1)=1-0.368=0.632$. The stock cannot go from 1 to 2, so $P_{12}=0$
- $X_n=2$: d=0 leaves 2, so $P_{22}=0.368$. d=1 leaves 1, so $P_{21}=0.368$. $d\ge 2$ triggers replenishment, so $P_{23}=0.184+0.061+0.019=0.264$
- $X_n=3$: d=2 leaves 1, so $P_{31}=0.184$. d=1 leaves 2, so $P_{32}=0.368$. The chain returns to 3 in two ways: d=0 (nothing used) or $d\ge3$ (all used, replenished). So $P_{33}=0.368+0.061+0.019=0.448$

$$
P=\begin{pmatrix}0.368 & 0 & 0.632\\ 0.368 & 0.368 & 0.264\\ 0.184 & 0.368 & 0.448\end{pmatrix}
\qquad(\text{rows: } X_n=1,2,3,\ \text{columns: } X_{n+1}=1,2,3)
$$

We see that each row sums to 1.
"""


q4c = r"""
We'll solve $\pi=\pi P$ with $\pi_1+\pi_2+\pi_3=1$. These are the balance equations, equivalently $(P^{\top}-I)\pi^{\top}=0$ together with the normalisation.

$$
\begin{aligned}
\pi_1&=0.368\,\pi_1+0.368\,\pi_2+0.184\,\pi_3\\
\pi_2&=0.368\,\pi_2+0.368\,\pi_3\\
\pi_3&=0.632\,\pi_1+0.264\,\pi_2+0.448\,\pi_3
\end{aligned}
$$

First, from the second equation we get, $0.632\,\pi_2=0.368\,\pi_3$, so $\pi_2=\tfrac{0.368}{0.632}\,\pi_3\approx0.5823\,\pi_3$.

After that, we substitute it into the first equation:

$$0.632\,\pi_1=0.368\,\pi_2+0.184\,\pi_3=(0.2143+0.184)\,\pi_3=0.3983\,\pi_3$$

so $\pi_1\approx0.6302\,\pi_3$.

And than, we'll normalise: $\pi_3\,(0.6302+0.5823+1)=1$, which gives $\pi_3\approx0.4520$.

$$
\pi=(\pi_1,\pi_2,\pi_3)=\Big(\tfrac{3933}{13808},\ \tfrac{3634}{13808},\ \tfrac{6241}{13808}\Big)\approx(0.2848,\ 0.2632,\ 0.4520)
$$

- The chain is irreducible: $1\to3\to2\to1$ all have positive probability
- It is aperiodic because $P_{11}>0$ (also $P_{22},P_{33}>0$)

So $\pi$ is the unique stationary distribution, and $\mu_n=\mu_1P^{\,n-1}\to\pi$ from any start, including $X_1=3$. Convergence is fast. The other eigenvalues of P have modulus about 0.26, and already every row of $P^{20}$ equals $\pi$ to six decimals. In the long run, about 28.5% of the episodes start with 1 cartridge, 26.3% with 2 and 45.2% with 3.
"""


q4d = r"""
The demand exceeds the supply when $D_n>X_n$. By the law of total probability, in the stationary regime:

$$P(D_n>X_n)=\sum_{i=1}^{3}\pi_i\,P(D>i)$$

The conditional probabilities are:

- $P(D>1)=P(D\ge2)=0.184+0.061+0.019=0.264$
- $P(D>2)=P(D\ge3)=0.061+0.019=0.080$
- $P(D>3)=P(D\ge4)=0.019$

Therefore:

$$
P(D_n>X_n)=0.2848\cdot0.264+0.2632\cdot0.080+0.4520\cdot0.019=0.0752+0.0211+0.0086\approx \mathbf{0.105}
$$

$D_n$ is independent of $X_n$, so this is a simple weighted average. By the ergodic theorem for irreducible chains, it is also the long-run fraction of episodes with a shortage. It's about 10.5%, or one episode in $1/0.1048\approx 9.5$.
"""


q4e = r"""
In the long run, about 10.5% of the survey episodes (roughly one in 9 to 10) want more successful SAMPLE actions than there are cartridges. In those episodes the vehicle cannot complete all the samples it wanted. Here "wanted" means demand $D_n$, which counts only samples at scientifically valuable locations.

- About 72% of the shortages ($0.0752/0.1048$) happen in episodes that start with a single cartridge ($\pi_1\approx0.285$ of all episodes). In such an episode, any demand of 2 or more cannot be met.
- Episodes that start with 2 cartridges contribute about 20%, and full ones about 8%.

The rule "refill only when completely empty" regularly sends the vehicle out with a depleted stock.

Shortages lose actual measurements, not just rare inconveniences. With stock i, the number of unmet samples is $(D-i)^+=\max(D-i,0)$. Its mean follows from $\mathbb{E}[D]=1$ and the identity $(D-i)^+=(D-i)+(i-D)^+$:

$$\mathbb{E}[(D-i)^+]=\mathbb{E}[D]-i+\sum_{d<i}(i-d)\,P(D=d)\quad\Rightarrow\quad 0.368,\ \ 0.104,\ \ 0.024\ \ \text{for } i=1,2,3$$

The expected number of unmet valuable samples per episode is therefore:

$$\sum_i \pi_i\,\mathbb{E}[(D-i)^+]=0.2848(0.368)+0.2632(0.104)+0.4520(0.024)\approx 0.143$$

The mean demand is 1 sample per episode, so about 14% of the desired valuable samples are never taken.

In the HW1 environment, each lost sample is a SAMPLE on a new, valuable cell that cannot happen:

- the +1 rewards of reward_function_explore are lost
- for the gap-to-max objective, the vehicle may miss exactly the extreme cell (for example the deepest point) it was looking for

So yes, this policy likely costs scientific value.

A possible fix. Topping up to 3 cartridges before every episode would cut the shortage rate to $P(D\ge4)=1.9\%$, and the lost samples to about 0.024 per episode. The cost is preparing more cartridges. Whether that is worth it depends on how expensive cartridges are compared with missed science.

(These numbers rely on i.i.d. poisson(1) demand and on the rounded probabilities. With the exact poisson values the shortage rate is still $\approx 0.105$)
"""


q5a = r"""
- $X_n$: the number of sampling cartridges available at the beginning of episode n. It is the system state
- $D_n$: the number of successful SAMPLE actions that episode n would require (the sample demand). It depends on currents, the trajectory and the cells encountered, and may exceed $X_n$. It is a stochastic exogenous input. It is generated outside the system, i.i.d. poisson(1), and does not depend on the state
- $O_n$: the mission-log flag. $O_n=1$ means the log reports insufficient cartridges in episode n ($D_n>X_n$), and $O_n=0$ means supply was sufficient. It is an observation, meaning a measurement generated from the state and the input, which reveals information about them without changing the dynamics
- $X_{n+1}$: the number of cartridges at the beginning of the next episode, after the replenishment rule is applied. It is the next system state, the state variable of the next time slice

So state $=X_n, X_{n+1}$. exogenous input $=D_n$. observation $=O_n$.
"""


q5b = r"""
$$\mathrm{Pa}(D_n)=\varnothing,\qquad \mathrm{Pa}(O_n)=\{X_n,\,D_n\},\qquad \mathrm{Pa}(X_{n+1})=\{X_n,\,D_n\}$$

- $D_n$ has no parents. It is exogenous, i.i.d. and independent of the stock
- The log flag is a deterministic function of supply and demand: $O_n=\mathbf{1}[D_n>X_n]$. Its parents are both, through intra-slice edges
- The next stock is determined by the current stock and the demand through the replenishment rule. These are inter-slice edges from slice n into slice n+1

For the first slice, $\mathrm{Pa}(X_1)=\varnothing$, with prior $P(X_1)$. In the mission story $P(X_1=3)=1$

The same 2-time-slice structure and the same conditional probability tables are repeated for every n (time-homogeneity), so this one 2-TBN defines the whole DBN
"""


q5c = r"""
In a one-step joint, each variable is conditioned on its parents (chain rule plus the parent sets of 5b). Here $X_n$ is treated as the root of the slice:

$$P(X_n,D_n,O_n,X_{n+1})=P(X_n)\,P(D_n)\,P(O_n\mid X_n,D_n)\,P(X_{n+1}\mid X_n,D_n)$$

For a joint over N episodes, the 2-TBN is chained, so every $X_n$ with $n\ge2$ appears exactly once as a child, through the factor $P(X_n\mid X_{n-1},D_{n-1})$:

$$
P(X_1,D_1,O_1,\dots,X_N,D_N,O_N,X_{N+1})
=P(X_1)\prod_{n=1}^{N}P(D_n)\,P(O_n\mid X_n,D_n)\,P(X_{n+1}\mid X_n,D_n)
$$

with the same factors for every n: $P(D_n=d)=e^{-1}/d!$, and the deterministic tables of 5d and 5e.
"""


q5d = r"""
The replenishment rule makes $X_{n+1}$ a deterministic function of $(X_n,D_n)$:

$$
X_{n+1}=g(X_n,D_n)=\begin{cases}X_n-D_n, & D_n<X_n\\ 3, & D_n\ge X_n\end{cases}
\qquad\Longleftrightarrow\qquad
P(X_{n+1}=j\mid X_n=i,D_n=d)=\mathbf{1}\big[j=g(i,d)\big]
$$

Explicitly, for $i\in\{1,2,3\}$ and $d\in\{0,1,2,\dots\}$:

- i=1: j=1 if d=0, j=3 if $d\ge1$
- i=2: j=2 if d=0, j=1 if d=1, j=3 if $d\ge2$
- i=3: j=3 if d=0, j=2 if d=1, j=1 if d=2, j=3 if $d\ge3$

All other entries are 0.
"""


q5e = r"""
The observation is perfect, $O_n=\mathbf{1}[D_n>X_n]$, so:

$$
P(O_n=1\mid X_n=i,D_n=d)=\begin{cases}1, & d>i\\ 0, & d\le i\end{cases}
\qquad
P(O_n=0\mid X_n=i,D_n=d)=\begin{cases}1, & d\le i\\ 0, & d>i\end{cases}
$$

Equivalently, $P(O_n=o\mid X_n=i,D_n=d)=\mathbf{1}\big[o=\mathbf{1}[d>i]\big]$.

We note that in the edge case d=i: all cartridges are used, so $X_{n+1}=3$, but every requested sample was taken, so $O_n=0$. And depletion is not shortage.
"""


q5f = r"""
Let's start from the 5c factorisation, conditioned on $X_n=i$. Then we'll sum out the variables we don't need:

$$
\begin{aligned}
P(X_{n+1}=j\mid X_n=i)&=\sum_{d}\sum_{o\in\{0,1\}}P(D_n=d)\,P(O_n=o\mid i,d)\,P(X_{n+1}=j\mid i,d)\\
&=\sum_{d}P(X_{n+1}=j\mid X_n=i,D_n=d)\,P(D_n=d)
\end{aligned}
$$

We used two facts in the calculation:

- $\sum_o P(O_n=o\mid i,d)=1$. The observation is a leaf (it has no children), so summing it out removes it
- $P(D_n=d\mid X_n=i)=P(D_n=d)$ because $\mathrm{Pa}(D_n)=\varnothing$ and $X_n$ is not a descendant of $D_n$

According to 5d, $P(X_{n+1}=j\mid X_n=i,D_n=d)=\mathbf{1}[j=g(i,d)]$, so $P_{ij}=\sum_{d:\,g(i,d)=j}P(D=d)$.

The entries are:

- i=1: $P_{11}=P(D=0)=0.368$, $P_{12}=0$, $P_{13}=P(D\ge1)=0.632$
- i=2: $P_{21}=P(D=1)=0.368$, $P_{22}=P(D=0)=0.368$, $P_{23}=P(D\ge2)=0.264$
- i=3: $P_{31}=P(D=2)=0.184$, $P_{32}=P(D=1)=0.368$, $P_{33}=P(D=0)+P(D\ge3)=0.368+0.080=0.448$

$$
P=\begin{pmatrix}0.368 & 0 & 0.632\\ 0.368 & 0.368 & 0.264\\ 0.184 & 0.368 & 0.448\end{pmatrix}
$$

This is the same matrix as in 4b. Summing the exogenous input and the observation out of the DBN gives back the markov chain of question 4, just as a factored model is flattened into a single transition matrix.
"""


q5g = r"""
We'll sum out the demand. $D_n$ is independent of $X_n$, and the observation table is an indicator:

$$P(O_n=1\mid X_n=i)=\sum_{d}P(D_n=d)\,P(O_n=1\mid X_n=i,D_n=d)=\sum_{d>i}P(D=d)=P(D>i)$$

- $P(O_n=1\mid X_n=1)=P(D\ge2)=0.184+0.061+0.019=\mathbf{0.264}$
- $P(O_n=1\mid X_n=2)=P(D\ge3)=0.061+0.019=\mathbf{0.080}$
- $P(O_n=1\mid X_n=3)=P(D\ge4)=\mathbf{0.019}$

Correspondingly, $P(O_n=0\mid X_n=i)=0.736,\ 0.920,\ 0.981$.
"""


q5h = r"""
According to the law of total probability over the stationary state distribution:

$$P(O_n=1)=\sum_{i\in\{1,2,3\}}P(O_n=1\mid X_n=i)\,\pi_i=0.264\,\pi_1+0.080\,\pi_2+0.019\,\pi_3 $$

With $\pi\approx(0.2848,\ 0.2632,\ 0.4520)$ from 4c:

$$P(O_n=1)\approx0.0752+0.0211+0.0086\approx\mathbf{0.105}$$

Exactly, with the rounded inputs, this is $1447611/13808000=0.10484$.

This is the same number as 4d, as it must be, because $O_n=1\iff D_n>X_n$.

Strictly speaking, $P(O_n=1)$ depends on n through the distribution of $X_n$ (for example, $X_1=3$ gives $P(O_1=1)=0.019$). The expression above is its limit as $n\to\infty$, which exists because the chain is irreducible and aperiodic. It is also the long-run fraction of episodes whose log reports a shortage.
"""


q5i = r"""
The markov chain of question 4 describes only how the stock evolves. The DBN adds an observation node, the mission-log report. This is a binary signal of whether the episode's demand exceeded supply. $O_n$ depends on the state and on the hidden exogenous demand. It does not affect the future, because it's a leaf. It is censored information about $D_n$. $O_n=1$ says $D_n>X_n$, but not by how much. $O_n=0$ says $D_n\le X_n$, but not the exact value.

Each time slice now contains several random variables ($X_n$, $D_n$, $O_n$), with a factored local structure:

- intra-slice edges $X_n\to O_n\leftarrow D_n$
- inter-slice edges $X_n\to X_{n+1}\leftarrow D_n$
- one conditional probability table per variable given its parents

This is exactly a bayesian network repeated over time through a 2-TBN. The markov chain is the special case obtained by summing out $D_n$ and $O_n$ (of question 5f). The pair $(X_n,O_n)$ has the hidden-state/observation structure of an HMM, but the observation also depends on another variable ($D_n$). The DBN keeps the causal structure explicit:

- each local table can be changed separately (for example, a different replenishment rule changes only $P(X_{n+1}\mid X_n,D_n)$)
- it supports inference, not only forward simulation

The true demand is never logged, but the reports are. With the DBN, mission logs become evidence:

- If the stock is not recorded, the reports update the belief about it. Starting from $\pi$, a report $O_n=1$ gives $P(X_n=1\mid O_n=1)=0.0752/0.1048\approx0.72$ (versus 0.28 a priori), $P(X_n=2\mid O_n=1)\approx0.20$, $P(X_n=3\mid O_n=1)\approx0.08$. It also implies $X_{n+1}=3$ with certainty, because $D_n>X_n\Rightarrow D_n\ge X_n$
- Shortage reports are censored observations of $D_n$. Together with the known stock, they constrain the demand distribution (for example its mean), so the Poisson(1) assumption can be checked or re-estimated from the logs
- The predicted report rate ($\approx10.5\%$) can be compared with the observed one to detect changes, such as stronger currents raising demand. The belief over the stock can then drive decisions about how many cartridges to prepare. Adding that choice as an action turns the model into a (PO)MDP
"""
