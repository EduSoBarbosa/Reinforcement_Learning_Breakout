import gymnasium as gym
import ale_py

class AgenteAleatorio:
    def __init__(self, env: gym.Env, nome: str = "Agente Aleatório"):
        self.env = env
        self.nome = nome

    def escolher_acao(self, state) -> int:
        """
        Escolhe uma ação aleatória do espaço de ações do ambiente.
        """
        return int(self.env.action_space.sample())