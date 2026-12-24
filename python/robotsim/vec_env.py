"""Native vectorized environment for Stable-Baselines3.

Imported only where Stable-Baselines3 is available; the package itself is an
optional dependency of robotsim.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from ._robotsim import Config, VecWorld
from .env import make_spaces


class RobotVecEnv(VecEnv):
    """Several RobotNav environments stepped by a single call into C++.

    Spaces, dynamics and rewards are those of ``RobotNavEnv``. Two things differ
    from ``DummyVecEnv`` with ``RobotNavEnv``:

    * The same seed gives different episodes, because the per-environment seeds
      are derived in C++ instead of by Gymnasium.
    * ``infos`` are empty except for environments that finished in the last step.

    For episode statistics in the training log, wrap it in ``VecMonitor``.

    Args:
        num_envs: Number of environments.
        config: Environment parameters; defaults to ``Config()``.
        num_threads: Threads used for stepping, including the calling one.
        copy_obs: Return copies of the observations. With ``False`` the returned
            array is a read-only view that the next step overwrites. Stable-Baselines3
            stores observations only after the next step, so its algorithms
            need ``True``.
    """

    def __init__(
        self,
        num_envs: int,
        config: Config | None = None,
        num_threads: int = 1,
        copy_obs: bool = True,
    ) -> None:
        config = config if config is not None else Config()
        self._world = VecWorld(config, num_envs, num_threads)
        self._copy_obs = copy_obs
        self._actions: np.ndarray | None = None
        # Read by the base class. Drawing is left to RobotNavEnv.
        self.render_mode = None
        super().__init__(num_envs, *make_spaces(config))
        # Unseeded environments start from a random state, as in Gymnasium.
        self.seed(None)

    def seed(self, seed: int | None = None) -> Sequence[int | None]:
        """Sets the base seed that the next call to ``reset`` uses once."""
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
        self._base_seed: int | None = seed
        return [seed] * self.num_envs

    def reset(self) -> np.ndarray:
        if self._base_seed is None:
            self._world.reset()
        else:
            self._world.reset(self._base_seed)
            self._base_seed = None
        return self._observations()

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        world = self._world
        world.step(self._actions)

        dones = world.terminated | world.truncated
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(dones):
            infos[i] = {
                "is_success": bool(world.success[i]),
                "collision": bool(world.collision[i]),
                # Needed to bootstrap the value of episodes cut off by the time limit.
                "TimeLimit.truncated": bool(world.truncated[i]),
                "terminal_observation": world.final_observations[i].copy(),
            }
        # The rewards are always copied: algorithms modify them in place.
        return self._observations(), world.rewards.copy(), dones, infos

    def close(self) -> None:
        pass

    def _observations(self) -> np.ndarray:
        obs = self._world.observations
        return obs.copy() if self._copy_obs else obs

    # The environments live in C++, so there are no Python objects to address
    # individually. Attributes are looked up on the whole batch instead.

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        value = getattr(self, attr_name)
        return [value for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        raise NotImplementedError("RobotVecEnv: attributes cannot be set per environment")

    def env_method(
        self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any
    ) -> list[Any]:
        raise NotImplementedError("RobotVecEnv: methods cannot be called per environment")

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        return [False for _ in self._get_indices(indices)]
