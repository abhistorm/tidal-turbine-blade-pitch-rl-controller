"""RL blade-pitch controller for a tidal-stream turbine (synthetic sim)."""
from .agent import SarsaLambdaAgent, encode_state
from .baselines import FixedPitch, GreedyOracleLookup, MpptPitchSchedule
from .config import EVAL_REGIMES, AgentConfig, EnvConfig, RegimeConfig, TurbineConfig
from .evaluate import evaluate_controller, run_episode, train_agent
from .simulator import Observation, TidalTurbineEnv, decode_action

__all__ = [
    "SarsaLambdaAgent", "encode_state", "FixedPitch", "GreedyOracleLookup",
    "MpptPitchSchedule", "EVAL_REGIMES", "AgentConfig", "EnvConfig",
    "RegimeConfig", "TurbineConfig", "evaluate_controller", "run_episode",
    "train_agent", "Observation", "TidalTurbineEnv", "decode_action",
]
