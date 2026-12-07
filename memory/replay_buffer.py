from collections import deque
import random


class ReplayBuffer:
    """Buffer de recompensa para armazenar experiências do agente."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def adicionar(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):
        experiencia = (
            state,
            action,
            reward,
            next_state,
            terminated
        )

        self.buffer.append(experiencia)

    def amostrar(self, batch_size: int):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)