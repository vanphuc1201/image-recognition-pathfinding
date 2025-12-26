from grid_universe.gym_env import GridUniverseEnv
from grid_universe.state import State
from grid_universe.gym_env import Observation, Action
from grid_universe.levels.grid import Level
from collections import deque
from agent import Agent

def evaluate(agent_class: type[Agent], env: GridUniverseEnv) -> tuple[float, bool, bool, list[tuple[State,Action]]]:
    """Utility to execute a full episode using the provided agent class.

    Parameters
    ----------
    agent_class : type[Agent]
        Class (not instance). The function will instantiate it via agent_class().
    env : GridUniverseEnv
        An initialized GridUniverseEnv environment. The caller is responsible
        for any seeding / configuration before passing it here.

    Returns
    -------
    total_reward : float
        Cumulative reward collected until termination.
    win : bool
        True if the agent reached a win condition.
    lose : bool
        True if the agent triggered a loss condition.

    Notes
    -----
    - This helper mirrors the Coursemology evaluation loop structure.
    """
    state, _ = env.reset()
    agent = agent_class()
    win = False
    lose = False
    total_reward = 0
    history: list[tuple[State,Action]] = []
    while not (win or lose):
        action = agent.step(state)

        # record state+action pairs for analysis / debugging
        assert env.state is not None
        history.append((env.state, action))

        state, reward, win, lose, _ = env.step(action)
        total_reward += reward

    assert env.state is not None
    history.append((env.state, Action.WAIT))  # final state
    
    return total_reward, win, lose, history