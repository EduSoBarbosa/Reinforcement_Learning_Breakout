from ambient import Ambiente
from agents.random_agent import AgenteAleatorio
from memory.replay_buffer import ReplayBuffer

import numpy as np


ambiente = Ambiente()

env = ambiente.criar_env(
    "ALE/Breakout-v5",
    shape=(84, 84),
    num_stack=4
)

agente = AgenteAleatorio(env)

replay_buffer = ReplayBuffer(
    capacity=10000
)

state, _ = env.reset()

for _ in range(1000):

    action = agente.escolher_acao(state)

    next_state, reward, terminated, truncated, _ = env.step(action)

    replay_buffer.adicionar(
        state,
        action,
        reward,
        next_state,
        terminated
    )

    state = next_state

    if terminated or truncated:
        state, _ = env.reset()


print("Experiências armazenadas:", len(replay_buffer))

batch = replay_buffer.amostrar(32)

print("Experiências no batch:", len(batch))

states, actions, rewards, next_states, terminateds = zip(*batch)

states = np.stack(states)
next_states = np.stack(next_states)

print("States:", states.shape)
print("Next states:", next_states.shape)
print("Dtype:", states.dtype)
print("Memória dos states:", states.nbytes)

env.close()