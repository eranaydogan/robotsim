import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor  # noqa: E402

from robotsim import Config, RobotNavEnv, VecWorld  # noqa: E402
from robotsim.vec_env import RobotVecEnv  # noqa: E402


def short_episodes() -> Config:
    cfg = Config()
    cfg.max_steps = 30
    return cfg


def test_spaces_equal_the_single_environment():
    env = RobotVecEnv(2)
    single = RobotNavEnv()
    assert env.observation_space == single.observation_space
    assert env.action_space == single.action_space


def test_step_follows_the_vec_env_conventions():
    cfg = short_episodes()
    n = 5
    env = RobotVecEnv(n, cfg)
    env.seed(3)
    obs = env.reset()
    reference = VecWorld(cfg, n)
    reference.reset(3)
    assert np.array_equal(obs, reference.observations)

    rng = np.random.default_rng(3)
    timeouts = collisions = 0
    for _ in range(500):
        actions = rng.uniform(-1, 1, size=(n, 2)).astype(np.float32)
        obs, rewards, dones, infos = env.step(actions)
        reference.step(actions)
        assert np.array_equal(obs, reference.observations)
        assert np.array_equal(rewards, reference.rewards)
        assert np.array_equal(dones, reference.terminated | reference.truncated)
        for i in range(n):
            if not dones[i]:
                assert infos[i] == {}
                continue
            assert infos[i]["TimeLimit.truncated"] == reference.truncated[i]
            assert infos[i]["is_success"] == reference.success[i]
            assert infos[i]["collision"] == reference.collision[i]
            assert np.array_equal(
                infos[i]["terminal_observation"], reference.final_observations[i]
            )
            # The returned observation already belongs to the next episode.
            assert not np.array_equal(infos[i]["terminal_observation"], obs[i])
            timeouts += infos[i]["TimeLimit.truncated"]
            collisions += infos[i]["collision"]
    assert timeouts > 0
    assert collisions > 0


def test_seeding():
    def first_observations(seed):
        env = RobotVecEnv(3)
        if seed is not None:
            env.seed(seed)
        first = env.reset()
        return first, env.reset()

    a, a_next = first_observations(5)
    b, b_next = first_observations(5)
    assert np.array_equal(a, b)
    # The seed is used once; later resets continue with new episodes.
    assert not np.array_equal(a, a_next)
    assert np.array_equal(a_next, b_next)
    # Without a seed every environment object starts differently.
    assert not np.array_equal(first_observations(None)[0], first_observations(None)[0])


def test_copy_obs():
    actions = np.ones((2, 2), dtype=np.float32)
    for copy_obs in (True, False):
        env = RobotVecEnv(2, copy_obs=copy_obs)
        first = env.reset()
        before = first.copy()
        env.step(actions)
        assert np.array_equal(first, before) == copy_obs


def test_ppo_stores_each_observation_with_its_own_action():
    """Replays the actions PPO stored and compares the observations it stored.

    Fails if the observations are overwritten before SB3 has saved them.
    """
    n = 4
    env = VecMonitor(RobotVecEnv(n, short_episodes(), num_threads=2))
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, n_epochs=1, seed=9, device="cpu")
    model.learn(total_timesteps=64 * n)
    # train() flattens the buffer to (envs * steps, ...), one environment after another.
    buffer = model.rollout_buffer
    observations = buffer.observations.reshape(n, 64, -1).swapaxes(0, 1)
    actions = buffer.actions.reshape(n, 64, 2).swapaxes(0, 1)

    replay = VecWorld(short_episodes(), n)
    replay.reset(9)
    for t in range(64):
        assert np.array_equal(observations[t], replay.observations)
        replay.step(actions[t])
    # Episode statistics reach the training log.
    assert len(model.ep_info_buffer) > 0
    assert "is_success" not in model.ep_info_buffer[0]
    assert len(model.ep_success_buffer) > 0
