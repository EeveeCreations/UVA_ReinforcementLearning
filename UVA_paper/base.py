import argparse
import gym
import numpy as np
import matplotlib.pyplot as plt

# Baselines imports
from baselines.trpo_mpi import trpo_mpi
from baselines.ppo2 import ppo2
from baselines.ddpg import ddpg

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()


def run_trpo(env_id, num_timesteps=1e5):
    env = gym.make(env_id)
    trpo_mpi.learn(env, timesteps_per_batch=1024, max_kl=0.01,
                   cg_iters=10, cg_damping=0.1, max_timesteps=int(num_timesteps),
                   gamma=0.99, lam=0.98, vf_iters=5, vf_stepsize=1e-3)
    env.close()


def run_ppo(env_id, num_timesteps=1e5):
    env = gym.make(env_id)
    ppo2.learn(network='mlp', env=env, total_timesteps=int(num_timesteps))
    env.close()


def run_ddpg(env_id, num_timesteps=1e5):
    env = gym.make(env_id)
    ddpg.learn(env=env, nb_epochs=200, nb_epoch_cycles=20,
               nb_rollout_steps=100, reward_scale=1.0, render_eval=False)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["trpo", "ppo", "ddpg"], default="trpo")
    parser.add_argument("--env", type=str, default="CartPole-v1")
    parser.add_argument("--timesteps", type=float, default=1e5)
    args = parser.parse_args()

    if args.algo == "trpo":
        run_trpo(args.env, args.timesteps)
    elif args.algo == "ppo":
        run_ppo(args.env, args.timesteps)
    elif args.algo == "ddpg":
        run_ddpg(args.env, args.timesteps)