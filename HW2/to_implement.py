"""HW2 task implementation file.

This is the only file to submit. It contains the callbacks wired into
the three explorer agents:

- :class:`explorer.ALExplorer` calls :func:`select_candidate_queries` and
  :func:`get_query_score` to drive its active-learning loop.
- :class:`explorer.PlanningExplorer` calls :func:`init_policy_fn` once before
  the first episode step and :func:`update_policy_fn` after every step.
- :class:`explorer.RLExplorer` reads :data:`LEARNING_PARAMS`, calls
  :func:`epsilon_update_fn` before training actions, calls
  :func:`step_update_fn` after every step and :func:`episode_update_fn` at
  the end of every episode, and uses the environment's reward signal which
  is provided here by :func:`reward_function`.

The explorers deliberately do **not** pass a per-instance state container to
your callbacks: every call receives only ``obs``, ``info``, and
``task_info``. If your strategy needs to remember information across
callback invocations (for example, the active learner needs the history of
positions it has already sampled), use the module-level dictionary
:data:`g_task_info` as persistent scratch space. Anything you write into
``g_task_info`` will still be there on the next call. You are responsible
for detecting and resetting your state when a new episode starts (a typical
trigger is the observation reporting the agent at ``task_info["initial_position"]``
with energy equal to ``task_info["initial_energy"]``).
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np  # noqa: F401  (you will almost certainly want this)

from caldera_env import (  # noqa: F401
    MOVE_EAST,
    MOVE_NORTH,
    MOVE_SOUTH,
    MOVE_WEST,
    NO_OP,
    SAMPLE,
)
from value_and_policy import Policy, QTable  # noqa: F401
from utils import (  # noqa: F401
    Position,
    generate_path,
    is_position_within_bounding_box,
    validate_bounds,
)


# ===========================================================================
# Module-level persistent state
# ===========================================================================
#: Persistent state shared across callback invocations in this module.
#:
#: The HW2 explorers do not give callbacks access to the
#: environment object, and they do not track per-callback state for you.
#: Anything you need to remember across calls (a fitted surrogate model,
#: hyperparameters, a per-task cache, the running list of positions you
#: have already sampled, etc.) goes in ``g_task_info``. The dict is cleared
#: at module import time only; values written here persist for the lifetime
#: of the Python process.
g_task_info: Dict = {}


# ==========================================================================
# Global learning parameters
# ==========================================================================
#: Tunable parameters used by the reinforcement-learning explorer.
#:
#: ``LEARNING_PARAMS`` is part of your solution and **you need to tune it**.
#: A few keys are reserved by the framework or referenced by the notebook
#: tests:
#:
#: - ``epsilon_start`` is read directly by :class:`explorer.RLExplorer` to
#:   initialize ``self.epsilon``, so this key must be present and numeric
#:   in your final submission.
#: - ``learning_rate``, ``discount_factor``, ``epsilon_min``, and
#:   ``epsilon_decay`` are consumed only by your own callbacks
#:   (:func:`epsilon_update_fn`, :func:`step_update_fn`,
#:   :func:`episode_update_fn`). If your callbacks do not read a key, you
#:   may leave it as ``None``.
#:
#: You are free to **add new keys** for any custom hyperparameters your
#: solution needs &mdash; the explorer forwards the whole dictionary to
#: your callbacks unchanged.
LEARNING_PARAMS: Dict[str, float] = {
    "learning_rate": 0.2,      # alpha in the Q-learning update
    "discount_factor": 0.95,   # gamma
    "epsilon_start": 1.0,      # fully random at first
    "epsilon_min": 0.05,       # keep a little exploration forever
    "epsilon_decay": 0.999,    # per-episode multiplicative decay
    "initial_q": 1.0,          # optimistic initial Q-value (0 disables)
}


# ===========================================================================
# Shared helpers (surrogate model)
# ===========================================================================
# Both the active learner (Task 1) and the planner (Task 2) use the same
# Gaussian-process (GP) surrogate over the sampling grid:
#
#   f ~ GP(m, k),  k(x, x') = exp(-||x - x'||^2 / (2 l^2))
#
# Inputs are scaled to [0, 1] by the larger map side, outputs are standardized
# (so one implementation works for depths around -1e5 and around +-100), and
# the length-scale l is picked by maximizing the GP marginal likelihood over a
# small fixed grid. Everything is plain numpy and runs in well under a
# millisecond for the grid sizes used here.

_GP_LENGTH_SCALES = (0.05, 0.08, 0.12, 0.18, 0.27, 0.4)
_GP_DEFAULT_LENGTH_SCALE = 0.18
_GP_NOISE = 1e-4
_EI_XI = 0.1
_PLAN_COST_EXPONENT = 0.5

_SQRT2 = np.sqrt(2.0)
_erf = np.vectorize(__import__("math").erf, otypes=[float])


def _normal_cdf(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, dtype=float) / _SQRT2))


def _normal_pdf(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _sampling_grid(task_info):
    """All sampling-grid corners ``(i*r, j*r)`` inside the map."""
    dim_x, dim_y = map(int, task_info["grid_dimensions"])
    res = int(task_info["sampling_res"])
    return [(x, y) for x in range(0, dim_x + 1, res) for y in range(0, dim_y + 1, res)]


def _cell_of(position, res):
    """Sampling-grid corner of the cell containing ``position``."""
    x, y = map(int, position)
    return (x // res * res, y // res * res)


def _rbf(a, b, length_scale):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.exp(-0.5 * d2 / length_scale ** 2)


def _gp_posterior(samples: dict, query_cells, scale: float):
    """GP posterior mean/std at ``query_cells`` in *standardized* units.

    Args:
        samples: ``{cell: value}`` of observed depths.
        query_cells: list of ``(x, y)`` cells to predict.
        scale: coordinate normalizer (larger map side).

    Returns:
        (mu, sigma, best) where ``best`` is the standardized incumbent
        (smallest observed value), or ``(None, None, None)`` with no data.
    """
    if not samples:
        return None, None, None
    cells = list(samples.keys())
    X = np.asarray(cells, dtype=float) / scale
    y = np.asarray([samples[c] for c in cells], dtype=float)
    y_mean = y.mean()
    y_std = y.std()
    if not np.isfinite(y_std) or y_std < 1e-12:
        y_std = 1.0
    ys = (y - y_mean) / y_std
    Q = np.asarray(query_cells, dtype=float) / scale

    def fit(length_scale):
        K = _rbf(X, X, length_scale) + _GP_NOISE * np.eye(len(X))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, ys))
        log_ml = -0.5 * ys @ alpha - np.log(np.diag(L)).sum()
        return L, alpha, log_ml

    if len(X) >= 3:
        best_fit, best_ls = None, None
        for length_scale in _GP_LENGTH_SCALES:
            try:
                candidate = fit(length_scale)
            except np.linalg.LinAlgError:
                continue
            if best_fit is None or candidate[2] > best_fit[2]:
                best_fit, best_ls = candidate, length_scale
        L, alpha, _ = best_fit
        length_scale = best_ls
    else:
        length_scale = _GP_DEFAULT_LENGTH_SCALE
        L, alpha, _ = fit(length_scale)

    Ks = _rbf(Q, X, length_scale)
    mu = Ks @ alpha
    v = np.linalg.solve(L, Ks.T)
    var = np.clip(1.0 - (v * v).sum(0), 1e-12, None)
    return mu, np.sqrt(var), ys.min()


def _expected_improvement(mu, sigma, best, xi=_EI_XI):
    """EI for *minimization* (deeper = smaller is better), always >= 0."""
    improvement = best - mu - xi
    z = improvement / sigma
    return np.maximum(improvement * _normal_cdf(z) + sigma * _normal_pdf(z), 0.0)


def _acquisition(samples: dict, query_cells, task_info):
    """Strictly positive acquisition score per query cell.

    With no data yet every cell is equally uncertain, so we prefer the cell
    closest to the map centre (the most "central" first query); afterwards we
    use EI plus a tiny uncertainty bonus that breaks ties and keeps the score
    strictly positive for every unsampled cell.
    """
    dim_x, dim_y = map(float, task_info["grid_dimensions"])
    scale = max(dim_x, dim_y, 1.0)
    query = np.asarray(query_cells, dtype=float)
    if not samples:
        centre = np.array([dim_x / 2.0, dim_y / 2.0])
        dist = np.linalg.norm(query - centre, axis=1) / scale
        return 1.0 / (1.0 + dist)
    mu, sigma, best = _gp_posterior(samples, query_cells, scale)
    return _expected_improvement(mu, sigma, best) + 1e-6 * sigma + 1e-12


# ===========================================================================
# Task 1: Active learning
# ===========================================================================

def select_candidate_queries(
    obs: dict,
    info: dict,
    candidate_set_size: int,
    task_info: dict,
) -> List[Position]:
    """Select candidate sampling-grid positions to score.

    Called once per step by :class:`explorer.ALExplorer`. The explorer scores
    each returned candidate via :func:`get_query_score`, teleports to the
    best-scoring one, and either samples there (positive score) or issues a
    ``NO_OP`` (non-positive score). Returning an empty list signals to the
    explorer that no candidate is worth visiting and ends the episode.

    Args:
        obs (dict): Current observation. Contains the agent's current
            ``position`` (``np.ndarray`` of shape ``(2,)``), ``energy``,
            ``sampled_before``, ``value``, ``max_value_observed``, and
            ``min_value_observed`` (see :class:`hw1_env.CalderaEnv`).
        info (dict): Auxiliary info dict from the environment. May contain
            an ``action_mask`` array of length ``len(ACTION_NAMES)``.
        candidate_set_size (int): Number of candidate positions to return.
            The explorer uses this as an upper bound &mdash; returning fewer
            is allowed.
        task_info (dict): Static task description provided by the notebook
            for the active-learning task. Contains:

            - ``"grid_dimensions"``: ``(dim_x, dim_y)`` of the map,
            - ``"sampling_res"``: side length of one sampling cell,
            - ``"initial_position"``: ``(x, y)`` agent start position,
            - ``"initial_energy"``: starting energy budget.

    Returns:
        list[Position]: Up to ``candidate_set_size`` candidate positions on
        the sampling grid (each coordinate must be in ``[0, dim_x]`` /
        ``[0, dim_y]`` and a multiple of ``task_info["sampling_res"]``).
        Use :class:`utils.Position` or plain ``(x, y)`` 2-tuples.
    """
    state = _al_state(obs, task_info)
    res = int(task_info["sampling_res"])

    unsampled = [cell for cell in _sampling_grid(task_info) if cell not in state["samples"]]
    if not unsampled:
        # Nothing left to learn: an empty list ends the episode.
        state["scores"] = {}
        return []

    scores = _acquisition(state["samples"], unsampled, task_info)
    order = np.argsort(-scores, kind="stable")[: max(1, int(candidate_set_size))]
    candidate_positions = [unsampled[i] for i in order]

    # Cache the scores so get_query_score is O(1) and consistent with the
    # ranking above.
    state["scores"] = {unsampled[i]: float(scores[i]) for i in order}
    state["res"] = res

    return candidate_positions


def _al_state(obs: dict, task_info: dict) -> dict:
    """Return the active learner's per-episode memory, resetting it if needed.

    Also records the newest sample from ``obs`` (the explorer teleports to the
    chosen cell and samples it, so after a SAMPLE the observation carries the
    sampled position and its value).
    """
    res = int(task_info["sampling_res"])
    task_key = (
        tuple(task_info["grid_dimensions"]), res,
        tuple(task_info["initial_position"]), task_info["initial_energy"],
    )
    state = g_task_info.get("al")

    energy = obs.get("energy")
    value = obs.get("value")
    value = float(np.asarray(value).item()) if value is not None else np.inf
    at_episode_start = (
        energy is not None
        and int(energy) == int(task_info["initial_energy"])
        and not np.isfinite(value)
    )
    if state is None or state["task_key"] != task_key or at_episode_start:
        state = {"task_key": task_key, "samples": {}, "scores": {}, "res": res}
        g_task_info["al"] = state

    if np.isfinite(value) and "position" in obs:
        state["samples"][_cell_of(obs["position"], res)] = value
    return state


def get_query_score(
    position: Position,
    obs: dict,
    info: dict,
    task_info: dict,
) -> float:
    """Score a candidate position for sampling.

    Called once per candidate returned by :func:`select_candidate_queries`.
    The explorer teleports to the highest-scoring candidate and issues a
    ``SAMPLE`` action when the best score is strictly positive, or a
    ``NO_OP`` otherwise. The scale of the score does not matter &mdash;
    only the relative ordering of candidates and the sign of the best
    score.

    Args:
        position (Position): Candidate position to score.
        obs (dict): Current observation (same schema as in
            :func:`select_candidate_queries`).
        info (dict): Current info dict from the environment.
        task_info (dict): Static task description (see
            :func:`select_candidate_queries`).

    Returns:
        float: Higher is better. Strictly positive scores trigger a
        ``SAMPLE`` action at ``position``; non-positive scores trigger
        ``NO_OP``.
    """
    res = int(task_info["sampling_res"])
    cell = _cell_of(position, res)
    state = g_task_info.get("al")
    samples = state["samples"] if state is not None else {}

    if cell in samples:
        # Already sampled: re-sampling gives no information.
        return 0.0
    if state is not None and cell in state.get("scores", {}):
        return float(state["scores"][cell])

    score = float(_acquisition(samples, [cell], task_info)[0])
    return score


# ===========================================================================
# Task 2: Planning
# ===========================================================================

def init_policy_fn(
    policy: Policy,
    resources,
    objective,
    task_info: dict,
    state_key_fn: Callable,
) -> None:
    """Plan before the episode and install the first actions on ``policy``.

    Called exactly once, from inside ``PlanningExplorer.__init__``, before
    the agent takes its first step. Use this hook for the offline planning
    work and write the resulting actions into ``policy`` via
    ``policy.set_action(state_key, action)`` where ``state_key`` is what
    :func:`state_key_fn` returns for the observation at the corresponding
    map position. At minimum, install an action for the initial position:
    the episode ends as soon as the policy has no action, or ``NO_OP``, for
    the agent's position.

    The terrain is **not** known at this point. ``task_info`` contains no
    depth information, so a plan made here can only rely on the map geometry,
    the obstacles and the energy budget. Depths are learned during the
    episode, by sampling (see :func:`update_policy_fn`).

    .. warning::
        During internal grading this function is capped at **5 minutes of
        wall-clock time per environment**. Solutions that exceed this
        limit will be killed and receive no credit for that environment.

    Args:
        policy (Policy): Mutable policy container to populate. Set actions
            via ``policy.set_action(state_key, action)``. The default
            :class:`explorer.PlanningExplorer` state-key function maps the
            observation ``{"position": (x, y)}`` to the string ``"(x, y)"``.
        resources: Free-form planning-budget container forwarded by the
            explorer. May be ``None``.
        objective: Optimization direction (entry from
            :data:`explorer.OBJECTIVES`). For HW2 you may assume the
            ``"deepest"`` objective.
        task_info (dict): Static task description provided by the notebook
            for the planning task. Contains:

            - ``"grid_dimensions"``: ``(dim_x, dim_y)`` of the map,
            - ``"number_of_pits"``: number of Gaussian pits that shaped the
              terrain, or ``None`` if the terrain comes from an external
              depth map,
            - ``"sampling_res"``: side length of one sampling cell,
            - ``"movement_size"``: distance moved by one movement action,
            - ``"initial_position"``: ``(x, y)`` agent start position,
            - ``"initial_energy"``: starting energy budget,
            - ``"energy_per_move"``, ``"energy_per_sample"``,
              ``"energy_per_no_op"``: action energy costs,
            - ``"other_vehicles"``: mapping ``{(x, y): size}`` of obstacle
              vehicles (or an iterable of ``((x, y), size)`` entries),
            - ``"end_episode_on_collision"``: whether collisions are
              terminal.

        state_key_fn (Callable): Function ``(obs, info) -> state_key`` used
            by the explorer to derive a policy key from observations. To
            install an action for the agent being at position ``cell``,
            call ``policy.set_action(state_key_fn({"position": cell}, {}), action)``.
    """
    state = _build_planning_state(task_info)
    g_task_info["plan"] = state

    start = state["start"]
    # Offline we know geometry + energy but no depths, so the best first
    # move is to sample where we stand (cheap information); every later
    # decision is made online by update_policy_fn as samples arrive.
    if state["energy_per_sample"] <= state["initial_energy"]:
        first_action = SAMPLE
    else:
        first_action = _next_plan_action(state, start, state["initial_energy"])
    policy.set_action(state_key_fn({"position": start}, {}), first_action)
    return None


# --- planning helpers ------------------------------------------------------

_MOVE_DIRECTIONS = {
    MOVE_NORTH: (0, 1),
    MOVE_SOUTH: (0, -1),
    MOVE_EAST: (1, 0),
    MOVE_WEST: (-1, 0),
}


def _iter_vehicles(other_vehicles):
    if not other_vehicles:
        return []
    if isinstance(other_vehicles, dict):
        return [(tuple(map(int, pos)), float(size)) for pos, size in other_vehicles.items()]
    return [(tuple(map(int, pos)), float(size)) for pos, size in other_vehicles]


def _build_planning_state(task_info: dict) -> dict:
    """Pre-compute the movement graph reachable from the start.

    Nodes are positions ``p0 + m * (i, j)`` inside the map. An edge
    ``p -a-> p + m * delta_a`` exists iff every cell on the straight path
    (``utils.generate_path``) is inside the map and outside every obstacle
    box, i.e. exactly the moves the environment executes without collision.
    """
    dim_x, dim_y = map(int, task_info["grid_dimensions"])
    max_position = (dim_x, dim_y)
    move = int(task_info["movement_size"])
    vehicles = _iter_vehicles(task_info.get("other_vehicles"))

    def free(cell):
        if not validate_bounds(cell, max_position):
            return False
        return not any(
            is_position_within_bounding_box(tuple(map(int, cell)), pos, size)
            for pos, size in vehicles
        )

    start = tuple(map(int, task_info["initial_position"]))
    graph = {}
    frontier = [start]
    seen = {start}
    while frontier:
        node = frontier.pop()
        edges = []
        for action, (dx, dy) in _MOVE_DIRECTIONS.items():
            target = (node[0] + move * dx, node[1] + move * dy)
            path = [tuple(map(int, c)) for c in generate_path(node, target)]
            path = [c for c in path if c != node]
            if path and all(free(c) for c in path):
                edges.append((action, target))
                if target not in seen:
                    seen.add(target)
                    frontier.append(target)
        graph[node] = edges

    return {
        "graph": graph,
        "start": start,
        "res": int(task_info["sampling_res"]),
        "grid_dimensions": (dim_x, dim_y),
        "initial_energy": int(task_info["initial_energy"]),
        "energy_per_move": int(task_info["energy_per_move"]),
        "energy_per_sample": int(task_info["energy_per_sample"]),
        "samples": {},
        "task_info": task_info,
    }


def _bfs(graph, source):
    """Shortest move-count distances and parent pointers from ``source``."""
    dist = {source: 0}
    parent = {source: None}
    queue = [source]
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        for action, nxt in graph.get(node, ()):
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                parent[nxt] = (node, action)
                queue.append(nxt)
    return dist, parent


def _path_actions(parent, target):
    """Reconstruct ``[(position, action), ...]`` from the BFS tree."""
    steps = []
    node = target
    while parent[node] is not None:
        prev, action = parent[node]
        steps.append((prev, action))
        node = prev
    return steps[::-1]


def _choose_target(state, position, energy):
    """Pick the next cell to sample: maximize acquisition per unit energy.

    Only targets whose total cost ``d * e_move + e_sample`` fits in the
    remaining energy are considered, so every installed plan is executable.
    Returns ``(target_node, parent_tree)`` or ``(None, None)``.
    """
    res = state["res"]
    e_move, e_sample = state["energy_per_move"], state["energy_per_sample"]
    dist, parent = _bfs(state["graph"], position)

    # Cheapest reachable node per unsampled cell.
    best_node_per_cell = {}
    for node, d in dist.items():
        cell = _cell_of(node, res)
        if cell in state["samples"]:
            continue
        cost = d * e_move + e_sample
        if cost > energy:
            continue
        if cell not in best_node_per_cell or d < dist[best_node_per_cell[cell]]:
            best_node_per_cell[cell] = node
    if not best_node_per_cell:
        return None, None

    cells = list(best_node_per_cell.keys())
    acquisition = _acquisition(state["samples"], cells, state["task_info"])
    costs = np.array([dist[best_node_per_cell[c]] * e_move + e_sample for c in cells], dtype=float)
    utility = acquisition / costs ** _PLAN_COST_EXPONENT
    best = int(np.argmax(utility))
    return best_node_per_cell[cells[best]], parent


def _next_plan_action(state, position, energy, policy=None, state_key_fn=None):
    """Replan from ``position`` and return the action to take there.

    When ``policy`` is given, the whole route to the chosen target (moves
    followed by SAMPLE) is written into it.
    """
    position = tuple(map(int, position))
    if position not in state["graph"]:
        # Defensive: unknown position (should not happen); stop safely.
        return NO_OP
    target, parent = _choose_target(state, position, energy)
    if target is None:
        return NO_OP
    route = _path_actions(parent, target) + [(target, SAMPLE)]
    if policy is not None:
        for node, action in route:
            policy.set_action(state_key_fn({"position": node}, {}), action)
    return route[0][1]


def update_policy_fn(
    policy: Policy,
    resources,
    objective,
    task_info: dict,
    state_key_fn: Callable,
    step_info: dict,
) -> None:
    """Update the policy after one environment step.

    Called after every environment step while
    :class:`explorer.PlanningExplorer` is in training mode (i.e., between
    every pair of consecutive ``select_action`` calls). This is where the
    agent learns the terrain: after a ``SAMPLE`` action,
    ``step_info["next_obs"]["value"]`` holds the depth of the sampled cell.
    Use it to revise the plan &mdash; e.g., to head for a more promising
    location or to switch to a new sub-goal.

    The policy maps positions to actions and ``SAMPLE`` does not move the
    agent. Unless this function replaces the action at the current position,
    the agent keeps sampling the same cell until its energy runs out. To
    remember what has been sampled across calls, use :data:`g_task_info`.

    Args:
        policy (Policy): Policy container to mutate.
        resources: Free-form planning-budget container forwarded by the
            explorer. May be ``None``.
        objective: Optimization direction (see :func:`init_policy_fn`).
        task_info (dict): Static task description (see
            :func:`init_policy_fn`).
        state_key_fn (Callable): ``(obs, info) -> state_key``.
        step_info (dict): Single-transition data with keys ``obs``,
            ``action``, ``reward``, ``next_obs``, ``terminated``,
            ``truncated``, ``info``. See
            :meth:`agent.Agent.step_update` for the full schema.
    """
    state = g_task_info.get("plan")
    if state is None:
        state = _build_planning_state(task_info)
        g_task_info["plan"] = state

    next_obs = step_info["next_obs"]
    position = tuple(map(int, next_obs["position"]))
    energy = int(next_obs["energy"])

    # 1) Learn: record the newly sampled depth.
    value = next_obs.get("value")
    value = float(np.asarray(value).item()) if value is not None else np.inf
    if step_info["action"] == SAMPLE and np.isfinite(value):
        state["samples"][_cell_of(position, state["res"])] = value

    # 2) Replan from the current position with the remaining energy.
    if step_info.get("terminated") or step_info.get("truncated"):
        policy.set_action(state_key_fn({"position": position}, {}), NO_OP)
        return None
    action = _next_plan_action(state, position, energy, policy, state_key_fn)
    policy.set_action(state_key_fn({"position": position}, {}), action)
    return None


# ===========================================================================
# Task 3: Reinforcement learning
# ===========================================================================

def epsilon_update_fn(
    current_epsilon: float,
    episode_index: int,
    step_index: int,
    total_steps: int,
    learning_params: dict,
) -> float:
    """Return the epsilon value to use for the next RL action.

    :class:`explorer.RLExplorer` calls this function automatically before
    each action while the agent is in training mode. The returned value is
    used by the epsilon-greedy action selector for the upcoming action.

    Args:
        current_epsilon (float): Epsilon used for the previous action.
        episode_index (int): Zero-based number of training episodes started
            so far in this training loop.
        step_index (int): Zero-based step counter within the current
            episode (reset to 0 at the start of every training episode).
        total_steps (int): Number of training transitions completed across
            all previous episodes and previous steps in the current
            episode.
        learning_params (dict): Hyperparameter dictionary, normally
            :data:`LEARNING_PARAMS`.

    Returns:
        float: Epsilon value for the upcoming action. Should be clipped to
        ``[0, 1]``.
    """
    start = float(learning_params.get("epsilon_start", 1.0))
    eps_min = float(learning_params.get("epsilon_min", 0.0) or 0.0)
    decay = float(learning_params.get("epsilon_decay", 1.0) or 1.0)
    # Exponential per-episode decay, floored at epsilon_min. It depends only
    # on the episode index, so epsilon is constant within an episode.
    epsilon = max(eps_min, start * decay ** int(episode_index))
    epsilon = float(np.clip(epsilon, 0.0, 1.0))

    return epsilon


def state_key_fn(obs: dict, info: dict) -> str:
    """Convert an observation to the state key used by the policy / Q-table.

    Two observations that should share their Q-value estimates and policy
    entries must map to the *same* state key. Two observations that should
    learn different decisions must map to *different* keys. Choose
    carefully which fields of ``obs`` matter for the decision at hand &mdash;
    including too many fields explodes the tabular state space; including
    too few makes the Q-table average over decisions that ought to be
    distinct.

    Args:
        obs (dict): Current observation. Contains ``position``, ``energy``,
            ``sampled_before``, ``value``, ``max_value_observed``,
            ``min_value_observed``.
        info (dict): Auxiliary info dict. May contain ``action_mask``.

    Returns:
        str: A stable string suitable as a Q-table state key.
    """
    # Position + whether the current cell was already sampled:
    #  - position decides where to move next,
    #  - sampled_before decides SAMPLE (new cell) vs keep moving (old cell).
    # Energy / running extrema are left out on purpose: they would multiply
    # the table size by ~E0 x |values| with almost no extra decision signal
    # in a 20-step episode, so learning would be far slower.
    x, y = map(int, np.asarray(obs["position"]).ravel()[:2])
    sampled_before = int(obs.get("sampled_before", 0))
    key = f"({x}, {y})|s{sampled_before}"

    return key


def step_update_fn(
    policy: Policy,
    q_table: QTable,
    resources,
    objective,
    task_info: dict,
    state_key_fn: Callable,
    step_info: dict,
) -> None:
    """Per-transition (TD-style) learning update.

    Called by :class:`explorer.RLExplorer` after every transition while the
    agent is in training mode. Use this hook for one-step TD updates such
    as the Q-learning rule

    .. math::
        Q(s, a) \\leftarrow Q(s, a) + \\alpha \\cdot
        (r + \\gamma \\cdot \\max_{a'} Q(s', a') - Q(s, a))

    The mutable :class:`QTable` is provided so you can read and write Q-values
    directly via ``q_table.get_value``, ``q_table.set_value``, and
    ``q_table.update_value``. The :class:`Policy` is also mutable but is
    only needed if your solution maintains an explicit policy
    representation (e.g., a stochastic / softmax policy); a vanilla
    Q-learning solution can ignore ``policy``.

    Args:
        policy (Policy): Mutable policy container (optional scratch).
        q_table (QTable): Mutable Q-table to update.
        resources: Free-form learning-budget container. May be ``None``.
        objective: Optimization direction (see :func:`init_policy_fn`).
        task_info (dict): Static task description provided by the notebook
            for the RL task. Contains the keys from the planning
            ``task_info`` except ``"number_of_pits"`` and
            ``"other_vehicles"``, plus ``"action_names"`` (the tuple of
            action strings).
        state_key_fn (Callable): ``(obs, info) -> state_key``.
        step_info (dict): Single-transition data with keys ``obs``,
            ``action``, ``reward``, ``next_obs``, ``terminated``,
            ``truncated``, ``info`` (may contain ``action_mask``). See
            :meth:`agent.Agent.step_update` for the full schema.
    """
    obs, next_obs = step_info["obs"], step_info["next_obs"]
    action = step_info["action"]
    reward = float(step_info["reward"])
    alpha = float(LEARNING_PARAMS.get("learning_rate") or 0.1)
    gamma = float(LEARNING_PARAMS.get("discount_factor") or 0.95)

    state = state_key_fn(obs, step_info.get("info", {}) or {})
    next_state = state_key_fn(next_obs, step_info.get("info", {}) or {})
    _optimistic_init(q_table, (state, next_state), task_info)

    if step_info.get("terminated") or step_info.get("truncated"):
        target = reward  # no bootstrapping from a terminal state
    else:
        action_names = tuple(task_info.get("action_names", ()))
        action_mask = (step_info.get("info") or {}).get("action_mask")
        if action_mask is not None and action_names:
            available = [a for a, ok in zip(action_names, action_mask) if int(ok)]
        else:
            available = list(action_names)
        next_value = q_table.get_best_value(next_state, available) if available else 0.0
        target = reward + gamma * next_value

    # Q(s,a) <- Q(s,a) + alpha * (target - Q(s,a))
    current = q_table.get_value(state, action)
    q_table.set_value(state, action, current + alpha * (target - current))
    return None


def _optimistic_init(q_table: QTable, state_keys, task_info: dict) -> None:
    """Optimistic initial values (Sutton & Barto, Sec. 2.6).

    The first time a state is seen, all its action values are set to
    ``LEARNING_PARAMS["initial_q"]`` (as large as the best one-step reward). Untried actions
    then look better than tried ones, so even the greedy part of
    epsilon-greedy keeps trying new actions until their value has been
    learned: systematic, directed exploration instead of a pure random walk.
    """
    initial_q = LEARNING_PARAMS.get("initial_q")
    if not initial_q:
        return
    action_names = tuple(task_info.get("action_names", ()))
    for key in state_keys:
        # A state is "new" iff the table holds no entry for any of its actions.
        if any((key, action) in q_table.values for action in action_names):
            continue
        for action in action_names:
            q_table.set_value(key, action, float(initial_q))


def episode_update_fn(
    policy: Policy,
    q_table: QTable,
    resources,
    objective,
    task_info: dict,
    state_key_fn: Callable,
    episode_info: dict,
) -> None:
    """End-of-episode (Monte-Carlo-style) learning update.

    Called by :class:`explorer.RLExplorer` once per training episode, after
    the rollout has terminated. Use this hook for updates that need the
    full trajectory (Monte-Carlo returns, eligibility-trace backups,
    per-episode bookkeeping, etc.).

    Args:
        policy (Policy): Mutable policy container (optional scratch).
        q_table (QTable): Mutable Q-table to update.
        resources: Free-form learning-budget container. May be ``None``.
        objective: Optimization direction (see :func:`init_policy_fn`).
        task_info (dict): Static task description (see :func:`step_update_fn`).
        state_key_fn (Callable): ``(obs, info) -> state_key``.
        episode_info (dict): Whole-episode data with keys:

            - ``"trajectory"``: list of ``step_info`` dicts for every
              transition, in order,
            - ``"total_reward"``: sum of rewards over the episode,
            - ``"num_steps"``: number of transitions in the episode.

    Implement either this function, :func:`step_update_fn`, or both. If
    your design only uses one, return ``None`` from the other.
    """
    # Pure TD (Q-learning) solution: everything happens in step_update_fn.
    return None


def reward_function(action: str, obs: dict) -> float:
    """Custom reward used by the RL explorer.

    The environment calls this function after every action with the action
    that was executed and the post-action observation, and uses the
    returned scalar as the per-step reward. Designing this function is
    where you encode "find the deepest cell" as a learning signal.

    Args:
        action (str): Action executed at this step. One of ``MOVE_NORTH``,
            ``MOVE_SOUTH``, ``MOVE_EAST``, ``MOVE_WEST``, ``SAMPLE``,
            ``NO_OP``.
        obs (dict): Observation produced after the action. Fields:

            - ``position``: agent's ``(x, y)`` after the action,
            - ``energy``: remaining energy,
            - ``sampled_before``: ``1`` if the cell at the new position
              was already sampled earlier this episode, else ``0``,
            - ``value``: sampled depth value when this observation
              followed a successful ``SAMPLE``; otherwise the environment's
              default sentinel (infinite),
            - ``max_value_observed``, ``min_value_observed``: running
              extrema of all sampled values so far in the episode.
              The running deepest value lives in ``min_value_observed``
              because deeper terrain is encoded as more-negative values.

    Returns:
        float: Scalar reward for this transition.
    """
    if action != SAMPLE:
        # Movement / NO_OP: small step cost so the agent does not wander.
        return -0.1
    if int(obs.get("sampled_before", 0)):
        # Re-sampling a known cell wastes energy and gives no information.
        return -0.5

    value = float(np.asarray(obs["value"]).item())
    deepest = float(np.asarray(obs["min_value_observed"]).item())
    shallowest = float(np.asarray(obs["max_value_observed"]).item())
    if not np.isfinite(value):
        return -0.5
    # Fresh sample: +1 when it is the new running deepest, decreasing
    # linearly toward 0 as the gap to the running deepest grows. The gap is
    # normalized by the observed value range, so the reward is scale-free
    # (works for depths ~ -1e5 and for maps in [-100, 100]).
    value_range = shallowest - deepest
    if not np.isfinite(value_range) or value_range <= 0:
        reward = 1.0
    else:
        reward = 1.0 - (value - deepest) / value_range

    return float(reward)
