import matplotlib
matplotlib.use("Agg")  # 🔥 TEM QUE VIR ANTES DO pyplot

import pennylane as qml
import numpy as np
import random
import matplotlib.pyplot as plt
import os

# =========================
# CONFIGURAÇÃO
# =========================

n_qubits = 3
n_layers = 3

dev = qml.device("default.qubit", wires=n_qubits)

# =========================
# PASTA DE GRÁFICOS
# =========================

OUTPUT_DIR = "graficos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def salvar(nome):
    path = os.path.join(OUTPUT_DIR, f"{nome}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[SALVO] {path}")

# =========================
# FEATURE MAP
# =========================

def feature_map(x):
    qml.AngleEmbedding(
        [np.pi * x, np.pi * x**2, np.pi * x**3],
        wires=[0, 1, 2],
        rotation="Y"
    )

    qml.AngleEmbedding(
        [
            np.pi * np.sin(np.pi * x),
            np.pi * np.cos(np.pi * x),
            np.pi * np.sin(2 * np.pi * x)
        ],
        wires=[0, 1, 2],
        rotation="Z"
    )

# =========================
# CAMADA
# =========================

def layer(W):
    qml.Rot(*W[0:3], wires=0)
    qml.Rot(*W[3:6], wires=1)
    qml.Rot(*W[6:9], wires=2)

    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])
    qml.CNOT(wires=[2, 0])

# =========================
# CIRCUITO
# =========================

@qml.qnode(dev)
def circuit(x, weights):
    feature_map(x)

    for i in range(n_layers):
        layer(weights[i])

    return (
        qml.expval(qml.PauliZ(0)),
        qml.expval(qml.PauliZ(1)),
        qml.expval(qml.PauliZ(2)),
        qml.expval(qml.PauliZ(0) @ qml.PauliZ(1)),
    )

# =========================
# OUTPUT
# =========================

def forward(x, weights, readout):
    z0, z1, z2, z01 = circuit(x, weights)

    w = np.exp(readout - np.max(readout))
    w /= np.sum(w)

    return w[0]*z0 + w[1]*z1 + w[2]*z2 + w[3]*z01

# =========================
# INDIVÍDUO
# =========================

class Individual:
    def __init__(self):
        self.weights = np.random.uniform(-np.pi, np.pi, (n_layers, 9))
        self.readout = np.random.randn(4)
        self.fitness = None

    def predict(self, x):
        return forward(x, self.weights, self.readout)

    def mutate(self, rate=0.1):
        self.weights += np.random.normal(0, rate, self.weights.shape)
        self.readout += np.random.normal(0, rate, self.readout.shape)

    def clone(self):
        new = Individual()
        new.weights = np.copy(self.weights)
        new.readout = np.copy(self.readout)
        return new

# =========================
# DATASET
# =========================

X = np.linspace(0, 1, 100)
y = (np.sin(X * 3) + 1) / 2

# =========================
# FITNESS
# =========================

def fitness(ind):
    err = 0
    for x, t in zip(X, y):
        pred = (ind.predict(x) + 1) / 2
        err += (pred - t) ** 2
    return -err

# =========================
# POPULAÇÃO
# =========================

class Population:
    def __init__(self, size=15):
        self.individuals = [Individual() for _ in range(size)]

    def evaluate(self):
        for ind in self.individuals:
            ind.fitness = fitness(ind)

    def select(self):
        self.individuals.sort(key=lambda x: x.fitness, reverse=True)
        return self.individuals[: len(self.individuals)//2]

    def crossover(self, p1, p2):
        child = Individual()

        mask_w = np.random.rand(*p1.weights.shape) > 0.5
        mask_r = np.random.rand(*p1.readout.shape) > 0.5

        child.weights = np.where(mask_w, p1.weights, p2.weights)
        child.readout = np.where(mask_r, p1.readout, p2.readout)

        return child

    def next_gen(self):
        selected = self.select()
        new_pop = []

        # elitismo
        new_pop.extend([i.clone() for i in selected[:2]])

        while len(new_pop) < len(self.individuals):
            p1, p2 = random.sample(selected, 2)
            child = self.crossover(p1, p2)
            child.mutate(rate=0.15)
            new_pop.append(child)

        self.individuals = new_pop

# =========================
# TREINO
# =========================

def train(gens=25, pop_size=15):
    pop = Population(pop_size)

    best_hist = []
    mean_hist = []
    fitness_matrix = []

    for g in range(gens):
        pop.evaluate()

        fits = [i.fitness for i in pop.individuals]

        best_hist.append(max(fits))
        mean_hist.append(np.mean(fits))
        fitness_matrix.append(fits)

        print(f"Geração {g} | best: {max(fits):.6f}")

        pop.next_gen()

    return pop, best_hist, mean_hist, np.array(fitness_matrix)

# =========================
# GRÁFICOS
# =========================

def plot_results(best_hist, mean_hist, fitness_matrix, pop):

    plt.figure()
    plt.plot(best_hist, label="Best")
    plt.plot(mean_hist, label="Mean")
    plt.legend()
    plt.grid()
    salvar("01_fitness")

    plt.figure()
    plt.plot([-f for f in best_hist])
    plt.grid()
    salvar("02_mse")

    div = []
    for i in range(len(pop.individuals)):
        for j in range(i+1, len(pop.individuals)):
            div.append(np.linalg.norm(
                pop.individuals[i].weights -
                pop.individuals[j].weights
            ))

    plt.figure()
    plt.hist(div, bins=25)
    plt.grid()
    salvar("03_diversidade")

    plt.figure()
    plt.imshow(fitness_matrix.T, aspect="auto")
    plt.colorbar()
    salvar("04_convergencia")

# =========================
# EXECUÇÃO
# =========================

if __name__ == "__main__":
    pop, best, mean, matrix = train()
    plot_results(best, mean, matrix, pop)