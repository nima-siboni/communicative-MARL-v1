# communicative-MARL-v1

Multi-agent RL where two agents learn *what* to communicate to coordinate.

The testbed is a pair of trains sharing a track. They learn to:

* avoid **conflicts** on the shared middle segment, and
* minimize **priority-weighted delay** (priority ∝ passenger count).

The approach is **centralized learning with semi-decentralized execution**: each agent owns a small **communication DNN** that compresses peer state into a compact message, and a **decision DNN** that picks actions from its own state plus incoming messages. The agents learn the message format themselves.


## The environment

A modified version of [multi-agent-trains-env](https://github.com/nima-siboni/multi-agent-trains-env). On a conflict only the entering agent is penalized, and the penalty scales with the relative priority of the trains involved. The setup is fixed at two trains.

> The current code splits the conflict penalty by which train is ahead rather than which is the lower-priority blocker — see the `FIXME` in `src/commarl/env.py::_conflict_penalty`. A tuning pass will revisit this.


## Results

Numbers on top of each train are its passenger count (priority); trains turn red while in conflict. In the demos, `train_1` has 10× the priority of `train_0`.

Random walk — large delays:

<img src="./performance-and-animations/animations-random-walk/animation.gif" width="60%">

Greedy "go to destination ASAP" — guaranteed conflicts:

<img src="./performance-and-animations/animations-as-fast-as-possible/animation.gif" width="60%">

Trained agents — both arrive at the junction, the low-priority train yields, then continues:

<img src="./performance-and-animations/animations/animation.gif" width="60%">


## The MARL approach

A fully centralized super-agent solves the problem when the number of agents is small (e.g. [narrow-corridor-ai](https://github.com/nima-siboni/narrow-corridor-ai), tabular value iteration). Two pressures push toward decentralization as the system grows: the super-agent network grows with the joint state, and execution-time decisions need every agent's state on hand.

The [centralized-learning / decentralized-execution](https://arxiv.org/pdf/1706.02275.pdf) family addresses both by training each agent to act on its own state alone, with the critic seeing global state during training only. That choice fits actor-critic methods naturally.

This project takes a value-based route (DDQN) and trims execution-time bandwidth a different way: each agent has two sub-networks.

* a **communication DNN** that compresses peer state into a low-dimensional message, and
* a **decision DNN** that maps (own state, incoming message) → Q-values.

### Learning

Each agent sees the other agents' states, routed through its own communication DNNs. Both sub-networks train end-to-end, so the agents discover the message format themselves.

<img src="./statics/network-during-training.png" width="90%">

### Execution

The sub-networks are rewired at inference time: each agent runs the *peer's* communication DNN on its own state and ships the small compressed output. Peers receive exactly the message they need from a few floats per step.

<img src="./statics/network-during-exec.png" width="90%">


## Project layout

```
src/commarl/        # the package (env, models, train, simulate, render, cli)
tests/              # pytest suite
legacy/             # original TF/Keras implementation, kept as reference
performance-and-animations/   # GIFs and training log
statics/            # architecture diagrams
```


## How to use

```bash
uv sync                                                          # install
uv run commarl train                                             # train both agents
uv run commarl simulate --mode trained --checkpoint <round> --render
uv run commarl simulate --mode random  --render
uv run commarl simulate --mode forward --render
uv run pytest                                                    # tests
```

Checkpoints land in `runs/checkpoints/`, training log in `runs/steps_vs_iteration.dat`.


## Future steps

* Passengers boarding and alighting mid-journey, so priorities shift over time.
* A per-agent delay-prediction module, so decisions account for forecasted future delays alongside the current state.
* Probe the learned messages: when the system is homogeneous enough, can all communication networks collapse into one shared network?


## References

[1] [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/pdf/1706.02275.pdf), R. Lowe et al. (2017).
[2] [Learning to Communicate with Deep Multi-Agent Reinforcement Learning](https://arxiv.org/pdf/1605.06676.pdf), J. N. Foerster et al. (2016).
