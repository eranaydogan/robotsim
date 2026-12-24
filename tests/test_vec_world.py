import gc

import numpy as np
import pytest

import robotsim
from robotsim import Config, VecWorld, World


def short_episodes() -> Config:
    cfg = Config()
    cfg.max_steps = 40
    return cfg


@pytest.mark.parametrize("num_threads", [1, 4])
def test_matches_single_worlds(num_threads):
    """Through the bindings, including automatic resets."""
    cfg = short_episodes()
    n = 6
    seeds = [100 + 7 * i for i in range(n)]
    vec = VecWorld(cfg, n, num_threads)
    vec.reset(seeds)
    worlds = [World(cfg) for _ in range(n)]
    for world, seed in zip(worlds, seeds):
        world.reset(seed)

    rng = np.random.default_rng(0)
    finished = 0
    for _ in range(1500):
        actions = rng.uniform(-1.2, 1.2, size=(n, 2)).astype(np.float32)
        vec.step(actions)
        for i, world in enumerate(worlds):
            a = np.clip(actions[i].astype(np.float64), -1.0, 1.0)
            result = world.step((a[0] + 1.0) * 0.5 * cfg.v_max, a[1] * cfg.omega_max)
            assert vec.rewards[i] == np.float32(result.reward)
            assert vec.terminated[i] == result.terminated
            assert vec.truncated[i] == result.truncated
            assert vec.success[i] == result.is_success
            assert vec.collision[i] == result.collision
            if world.done:
                finished += 1
                assert np.array_equal(vec.final_observations[i], world.observation())
                world.reset()
            assert np.array_equal(vec.observations[i], world.observation())
    assert finished > 100


def test_views_share_memory_and_are_read_only():
    vec = VecWorld(Config(), 3)
    obs = vec.observations
    assert obs.shape == (3, vec.observation_size)
    assert obs.dtype == np.float32
    assert vec.rewards.dtype == np.float32
    assert vec.terminated.dtype == np.bool_
    assert np.shares_memory(obs, vec.observations)

    before = obs.copy()
    vec.step(np.ones((3, 2), dtype=np.float32))
    assert not np.array_equal(obs, before)

    for view in (obs, vec.final_observations, vec.rewards, vec.terminated):
        with pytest.raises(ValueError):
            view[0] = 0


def test_views_keep_the_buffers_alive():
    vec = VecWorld(Config(), 4, 2)
    obs = vec.observations
    expected = obs.copy()
    del vec
    gc.collect()
    # Reuse freed memory, so that a dangling view would be noticed.
    _ = [np.full((4, obs.shape[1]), 7.0, dtype=np.float32) for _ in range(100)]
    assert np.array_equal(obs, expected)


def test_step_accepts_other_layouts():
    a = VecWorld(Config(), 4)
    b = VecWorld(Config(), 4)
    actions = np.random.default_rng(1).uniform(-1, 1, size=(4, 2)).astype(np.float32)
    a.step(actions)
    b.step(np.asfortranarray(actions.astype(np.float64)))
    assert np.array_equal(a.observations, b.observations)


def test_invalid_input_raises():
    vec = VecWorld(Config(), 2)
    before = vec.observations.copy()
    for bad in (np.zeros(4), np.zeros((3, 2)), np.zeros((2, 3)), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            vec.step(bad)
    assert np.array_equal(vec.observations, before)
    with pytest.raises(ValueError):
        vec.reset([1, 2, 3])
    with pytest.raises(ValueError):
        robotsim.VecWorld(Config(), 0)
