import gymnasium as gym
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    ResizeObservation
)
import ale_py
import matplotlib.pyplot as plt
import numpy as np
from agents.random_agent import AgenteAleatorio
import time

# Registrar os ambientes do ALE no Gymnasium
gym.register_envs(ale_py)

class Ambiente:

    @staticmethod
    def criar_env(game_name: str, shape: tuple, num_stack: int) -> gym.Env:
        """
        Cria um ambiente do Gymnasium com as seguintes transformações:
        - Converte a observação para escala de cinza.
        - Redimensiona a observação para o tamanho especificado (shape).
        - Empilha o número especificado de quadros (num_stack).

        Retorna o ambiente criado.
        """
        env = gym.make(game_name)
        pre_observation_space = env.observation_space.shape
        env = GrayscaleObservation(env)
        env = ResizeObservation(env, shape=shape)
        env = FrameStackObservation(env, stack_size=num_stack)
        pos_observation_space = env.observation_space.shape 
        print(f"Espaço de observação antes das transformações: {pre_observation_space}")
        print(f"Espaço de observação após as transformações: {pos_observation_space}")
        return env

    @staticmethod
    def episodio_avaliacao(env: gym.Env, agente) -> tuple[float, int, float]:
        """
        Cria um episódio no ambiente fornecido usando o agente fornecido.

        Retorna a recompensa total acumulada e o número de passos no episódio.
        
        Este é um episódio de avaliação, então o agente não aprende durante este episódio.
        """
        state, _ = env.reset()

        done = False

        total_reward = 0.0

        steps = 0

        inicio = time.perf_counter()

        while not done:

            action = agente.escolher_acao(state)

            next_state, reward, terminated, truncated, _ = env.step(action)

            state = next_state

            done = terminated or truncated

            total_reward += reward
            steps += 1
        
        fim = time.perf_counter()

        tempo_total = fim - inicio

        return total_reward, steps, tempo_total


    def avaliar_agente(self, env: gym.Env, agente, num_episodios: int) -> dict:
        """
        """
        rewards_history = []
        steps_history = []
        tempo_history = []

        for _ in range(num_episodios):
            reward, steps, tempo_total = self.episodio_avaliacao(env, agente)

            rewards_history.append(reward)

            steps_history.append(steps)

            tempo_history.append(tempo_total)

        print(f"Episódios: {num_episodios}")
        print(f"Tempo total de avaliação: {np.sum(tempo_history):.2f} segundos")
        print(f"Tempo médio por episódio: {np.mean(tempo_history):.2f} segundos")
        print(f"Desvio padrão do tempo por episódio: {np.std(tempo_history):.2f} segundos")
        print(f"Recompensa média: {np.mean(rewards_history)}")
        print(f"Recompensa maxima: {np.max(rewards_history)}")
        print(f"Recompensa mínima: {np.min(rewards_history)}")
        print(f"Mediana da recompensa: {np.median(rewards_history)}")
        print(f"Desvio padrão da recompensa: {np.std(rewards_history)}")
        print(f"Número médio de passos por episódio: {np.mean(steps_history)}")
        print(f"Passos por segundo (SPS): {np.mean(steps_history) / np.mean(tempo_history)}")

        return {
        "episodios": num_episodios,
        "reward_mean": np.mean(rewards_history),
        "reward_max": np.max(rewards_history),
        "reward_min": np.min(rewards_history),
        "reward_median": np.median(rewards_history),
        "reward_std": np.std(rewards_history),
        "steps_mean": np.mean(steps_history),
        "rewards_history": rewards_history,
        "steps_history": steps_history,
        "tempo_history": tempo_history,
        "tempo_total": np.sum(tempo_history),
        "tempo_mean": np.mean(tempo_history),
        "tempo_std": np.std(tempo_history),
        "sps": np.mean(steps_history) / np.mean(tempo_history)
                }


if __name__ == "__main__":
    ambiente = Ambiente()
    env = ambiente.criar_env("ALE/Breakout-v5", shape=(84, 84), num_stack=4)
    agente_aleatorio = AgenteAleatorio(env)
    print(f"Avaliando o agente: {agente_aleatorio.nome}")
    resultados = ambiente.avaliar_agente(
        env,
        agente_aleatorio,
        num_episodios=1000
                                        )
    
    plt.hist(
        resultados["rewards_history"],
        bins=range(11),
        edgecolor="black",
        align="left"
            )

    plt.title("Random Agent - Reward Distribution")
    plt.xlabel("Reward")
    plt.ylabel("Frequency")
    plt.xticks(range(10))
    plt.show()
