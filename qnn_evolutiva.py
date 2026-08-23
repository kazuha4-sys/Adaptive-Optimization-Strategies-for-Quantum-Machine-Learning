import pennylane as qml
import numpy as np
import random

# =========================
# CONFIGURAÇÃO QUÂNTICA
# =========================

n_qubits = 4
n_layers = 3

dev = qml.device("default.qubit", wires=n_qubits)


# =========================
# QNN (VARIATIONAL CIRCUIT)
# =========================

def circuit(weights, x):
    # encoding clássico -> quântico
    for i in range(n_qubits):
        qml.RY(x[i], wires=i)

    # camada variacional
    for layer in range(n_layers):
        for i in range(n_qubits):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)

        # entanglement
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

    return qml.expval(qml.PauliZ(0))


qnode = qml.QNode(circuit, dev)


# =========================
# INDIVÍDUO (QNN AGENTE)
# =========================

class Individual:
    def __init__(self):
        self.weights = np.random.uniform(
            -np.pi, np.pi, (n_layers, n_qubits, 2)
        )
        self.fitness = None

    def forward(self, x):
        return qnode(self.weights, x)

    def mutate(self, rate=0.1):
        noise = np.random.normal(0, rate, self.weights.shape)
        self.weights += noise

    def clone(self):
        new = Individual()
        new.weights = np.copy(self.weights)
        return new


# =========================
# AMBIENTE (TASK FUNCTION)
# =========================
# aqui você troca livremente: classificação, controle, etc.

def environment_loss(individual):
    # exemplo: classificação simples XOR-like quântico
    dataset = [
        (np.array([0.0, 0.0, 0.0, 0.0]), -1),
        (np.array([0.0, 0.0, np.pi, np.pi]), 1),
        (np.array([np.pi, np.pi, 0.0, 0.0]), 1),
        (np.array([np.pi, np.pi, np.pi, np.pi]), -1),
    ]

    error = 0
    for x, y in dataset:
        pred = individual.forward(x)
        error += (pred - y) ** 2

    return -error  # fitness (quanto maior melhor)


# =========================
# POPULAÇÃO
# =========================

class Population:
    def __init__(self, size=20):
        self.individuals = [Individual() for _ in range(size)]

    def evaluate(self):
        for ind in self.individuals:
            ind.fitness = environment_loss(ind)

    def select(self):
        self.individuals.sort(key=lambda x: x.fitness, reverse=True)
        return self.individuals[: len(self.individuals)//2]

    def crossover(self, parent1, parent2):
        child = Individual()

        mask = np.random.rand(*parent1.weights.shape) > 0.5
        child.weights = np.where(mask, parent1.weights, parent2.weights)

        return child

    def next_generation(self):
        selected = self.select()

        new_pop = []

        # elitismo
        new_pop.extend([ind.clone() for ind in selected[:2]])

        # crossover
        while len(new_pop) < len(self.individuals):
            p1, p2 = random.sample(selected, 2)
            child = self.crossover(p1, p2)
            child.mutate(rate=0.15)
            new_pop.append(child)

        self.individuals = new_pop


# =========================
# LOOP EVOLUTIVO
# =========================

def train(generations=30, pop_size=20):
    pop = Population(pop_size)

    for gen in range(generations):
        pop.evaluate()

        best = max(pop.individuals, key=lambda x: x.fitness)

        print(f"Geração {gen} | Melhor fitness: {best.fitness:.4f}")

        pop.next_generation()

    return pop


# =========================
# EXECUÇÃO
# =========================

if __name__ == "__main__":
    final_pop = train()