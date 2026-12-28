"""Your HW1 ``CalderaEnv``, reused in this assignment.

Before you start, replace the ``CalderaEnv`` class below with the ``CalderaEnv``
class from your ``hw1/to_implement.py`` (Task 1 of HW1). If your class uses any
helper functions or imports that you added in HW1, copy them as well. The
reward functions, ``SCalderaEnv``, and ``POCalderaEnv`` from HW1 are not used
in this assignment.

This file is NOT submitted. When we grade this assignment, we use our reference
implementation of HW1 instead of this file, so mistakes in your HW1 do not
affect your grade here. However, if your HW1 environment has bugs, your agents
will be developed and tested on a buggy environment, so fix them first.
"""

from typing import Callable, Optional, Tuple, Union  # noqa: F401

from gymnasium import spaces  # noqa: F401
import numpy as np  # noqa: F401

from caldera_env import (  # noqa: F401
    BaseCalderaEnv,
    DIRECTION_STEPS,
    MOVEMENT_ACTIONS,
    MOVE_EAST,
    MOVE_NORTH,
    MOVE_SOUTH,
    MOVE_WEST,
    SAMPLE,
    validate_bounds,
)
from utils import generate_path  # noqa: F401


class CalderaEnv(BaseCalderaEnv):
    """Base Caldera environment with full observability.

    In HW2 and HW3 you will copy this class into ``hw1_env.py`` and reuse it.
    """

    def _get_observation_space(self):
        """Build the Gymnasium observation space.

        Returns:
            spaces.Dict: Observation space with fields:
                - ``position``: ``Box(shape=(2,), dtype=int64)`` -- current
                  agent position ``(x, y)``, between ``(0, 0)`` and
                  ``self.max_position``.
                - ``energy``: ``Discrete(initial_energy + 1)`` -- remaining
                  energy budget.
                - ``sampled_before``: ``Discrete(2)`` -- whether the sampling
                  cell containing the current position was sampled previously
                  in this episode.
                - ``value``: scalar ``Box(dtype=float64)`` -- value of the
                  current sampling cell when this observation follows a
                  ``SAMPLE`` action; otherwise the environment's default value.
                - ``max_value_observed``: scalar ``Box(dtype=float64)`` --
                  running maximum of the values sampled so far in this
                  episode. ``-inf`` until at least one sample has been taken.
                - ``min_value_observed``: scalar ``Box(dtype=float64)`` --
                  running minimum of the values sampled so far in this
                  episode. ``inf`` until at least one sample has been taken.
        """
        # scalar real-valued fields may legitimately hold +/-inf (the default value and the extrema before the first sample), so their bounds are unbounded on both sides
        def scalar_box():
            return spaces.Box(low=-np.inf, high=np.inf, shape=(), dtype=np.float64)

        observation_space = {
            "position": spaces.Box(
                low=np.zeros(2, dtype=np.int64),
                high=np.asarray(self.max_position, dtype=np.int64),
                shape=(2,),
                dtype=np.int64,
            ),
            "energy": spaces.Discrete(int(self.initial_energy) + 1),
            "sampled_before": spaces.Discrete(2),
            "value": scalar_box(),
            "max_value_observed": scalar_box(),
            "min_value_observed": scalar_box(),
        }

        return spaces.Dict(observation_space)

    def _get_observation(
        self,
        action_result: Optional[Union[np.ndarray, Tuple[int, float]]],
    ):
        """Create the observation dictionary for the current state.

        If ``action_result`` is a tuple ``(sampled_before, value)``, those values
        are used directly (this happens after a ``SAMPLE`` action). Otherwise,
        ``sampled_before`` is inferred from ``self.sampled_cells`` (see
        :meth:`was_sampled_before`) and ``value`` is set to the environment's
        default value (``self.default_value``, see :meth:`get_default_value`).
        ``max_value_observed`` and ``min_value_observed`` are given by
        :meth:`get_max_value_observed` and :meth:`get_min_value_observed`.

        Args:
            action_result (Optional[Union[np.ndarray, Tuple[int, float]]]):
                Result returned by the previously executed action.

        Returns:
            dict: Observation with keys ``position``, ``energy``,
            ``sampled_before``, ``value``, ``max_value_observed``, and
            ``min_value_observed`` (see :meth:`_get_observation_space` for
            their meaning). The observation must be contained in
            ``self.observation_space``.
        """
        if isinstance(action_result, tuple) and len(action_result) == 2:
            # the observation follows a SAMPLE action
            # it report whether the cell had been sampled before this action, and the sampled value
            sampled_before, value = action_result
        else:
            # any other step (reset, move, NO_OP, insufficient energy)
            # the flag describes the cell under the agent
            # no value was measured
            sampled_before = self.was_sampled_before(self.position)
            value = self.get_default_value()

        observation = {
            "position": np.array(self.position, dtype=np.int64),  # a copy
            "energy": int(self.energy),
            "sampled_before": int(bool(sampled_before)),
            "value": np.array(value, dtype=np.float64),
            "max_value_observed": np.array(self.get_max_value_observed(), dtype=np.float64),
            "min_value_observed": np.array(self.get_min_value_observed(), dtype=np.float64),
        }

        return observation

    def _get_sample(self) -> Tuple[int, float]:
        """Sample the sampling cell that contains the agent's current position.

        The value of a sampling cell is the depth-map value (see
        :meth:`_get_value`) at the cell's bottom-left corner, so all positions
        within the same sampling cell share the same value. Use
        :meth:`_position_to_sampling_cell` and :meth:`_sampling_cell_corner`.
        Record the value of a newly sampled cell in ``self.sampled_cells``
        under its sampling-cell key; sampling the cell again returns the
        recorded value. The running maximum and minimum
        (:meth:`get_max_value_observed`, :meth:`get_min_value_observed`) are
        computed from ``self.sampled_cells``.

        Returns:
            Tuple[int, float]: ``(sampled_before, sampled_value)`` where:
                - ``sampled_before`` is ``1`` if the sampling cell was sampled
                  previously in this episode, else ``0``.
                - ``sampled_value`` is the value of the sampling cell.
        """
        cell_key = self._position_to_sampling_cell(self.position)

        if cell_key in self.sampled_cells:
            # repeated sample
            # return the recorded value, change nothing
            sampled_before = 1
            sampled_value = float(self.sampled_cells[cell_key])
        else:
            # new sample
            # measure the depth at the cell's bottom-left corner and record it, so the running extrema include it from now on
            sampled_before = 0
            sampled_value = float(self._get_value(self._sampling_cell_corner(cell_key)))
            self.sampled_cells[cell_key] = sampled_value

        return sampled_before, sampled_value

    def _perform_move(self, action: str) -> Tuple[np.ndarray, bool]:
        """Execute movement step-by-step until destination or collision.

        The path is generated from the current position to the proposed
        destination (see :meth:`_get_proposed_destination`). Movement stops at
        the first out-of-bounds or occupied cell (see :meth:`_is_occupied`).
        Do not update ``self.position`` here: ``step`` does that with the
        returned position.

        Args:
            action (str): Movement action (e.g., north/east/south/west).

        Returns:
            Tuple[np.ndarray, bool]: ``(position, collision_occurred)`` where:
                - ``position`` is the final valid position reached.
                - ``collision_occurred`` is ``True`` iff movement was interrupted
                  by obstacle or boundary collision.
        """
        destination = self._get_proposed_destination(action, self.position)
        # unit steps from the current position (excluded) to the destination (included), for example (5,5) -> (8,5) gives [(6,5), (7,5), (8,5)]
        path = generate_path(self.position, destination)

        position = np.array(self.position, dtype=np.int64)  # copy; may not move
        collision_occurred = False
        for cell in path:
            # _is_occupied is True for out-of-map cells and for cells covered by
            # another vehicle; the agent stops on the last free cell before it.
            if self._is_occupied(cell, include_agent=False):
                collision_occurred = True
                break
            position = np.array(cell, dtype=np.int64)

        return position, collision_occurred
