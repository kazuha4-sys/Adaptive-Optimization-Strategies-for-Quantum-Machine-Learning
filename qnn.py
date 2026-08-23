"""
QNN - Quantum Neural Network para Regressao
Codigo Principal v4.0

Objetivo: aprendizado de funcao (regressao) usando computacao quantica
Funcao alvo: sin(x * 3), normalizada para [0, 1]

Arquitetura v3 (mantida):
    - 3 qubits
    - 7 camadas variacionais (Rot + anel de CNOTs)
    - Feature map reescalado: pi*x, pi*x2, pi*x3, componentes de Fourier
    - Medicao: combinacao ponderada de Z0, Z1, Z2, Z0Z1

Melhorias v4.0:
    [+] Learnable readout weights - os pesos da medicao sao treinados
        junto com o circuito, em vez de fixos (0.4, 0.3, 0.2, 0.1)
    [+] Data augmentation - ruido gaussiano pequeno nos inputs durante treino
        evita overfitting e melhora generalizacao nas bordas (x ~ 0 e x ~ 1)
    [+] 800 epochs com restart_period=80 para quebrar o plateau em 0.003
    [+] KazuhaOptimizer v3.0 com noise annealing no SPSA

Graficos: salvos automaticamente em ./graficos/ como PNG
"""

import os
import matplotlib
# Backend Agg: renderiza sem display, salva como PNG
# Funciona em WSL, SSH e qualquer ambiente sem GUI
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pennylane import numpy as np
import pennylane as qml

from otimizer_new import KazuhaOptimizer


# =============================================================================
#  PASTA DE SAIDA DOS GRAFICOS
# =============================================================================

OUTPUT_DIR = "./graficos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def salvar(nome):
    """
    Salva o grafico atual como PNG em OUTPUT_DIR e fecha a figura.

    Usar savefig() em vez de show() e necessario com o backend Agg -
    ele nao tem acesso ao display, mas escreve PNGs perfeitos.
    Abra a pasta ./graficos/ para ver todos os resultados.

    Parametros
    ----------
    nome : str - nome do arquivo sem extensao (ex: "loss_treino")
    """
    caminho = os.path.join(OUTPUT_DIR, f"{nome}.png")
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [grafico salvo] {caminho}")


# =============================================================================
#  CONFIGURACAO GERAL
# =============================================================================

N_QUBITS   = 10   # 3 qubits - equilibrio entre capacidade e barren plateau
N_LAYERS   = 10    # 7 camadas - 63 parametros de angulos
N_EPOCHS   = 100  # [v4] dobrado de 400 para 800 - plateau estava em ~epoch 120
BATCH_SIZE = 35   # tamanho do mini-batch por epoca

# Dispositivos quanticos simulados
dev       = qml.device("default.qubit", wires=N_QUBITS)  # treino
dev_state = qml.device("default.qubit", wires=N_QUBITS)  # Bloch sphere


# =============================================================================
#  CAMADA VARIACIONAL
# =============================================================================

def layer(W):
    """
    Camada variacional para 3 qubits com rotacoes parametricas e anel de CNOTs.

    Shape de W: (9,) - 3 angulos por qubit (angulos de Euler: phi, theta, omega).

    Estrutura:
        1. Rot(W[0..2]) no qubit 0 - rotacao arbitraria
        2. Rot(W[3..5]) no qubit 1
        3. Rot(W[6..8]) no qubit 2
        4. CNOT(0->1) - emaranhamento 0 com 1
        5. CNOT(1->2) - emaranhamento 1 com 2
        6. CNOT(2->0) - fecha o anel - emaranhamento circular

    Por que anel de CNOTs?
        Com 3 qubits, o anel (0->1->2->0) garante que cada qubit influencia
        todos os outros em uma camada - padrao "strongly entangling layers"
        da literatura de QML.

    Parametros
    ----------
    W : np.ndarray de shape (9,)
    """
    qml.Rot(W[0], W[1], W[2], wires=0)
    qml.Rot(W[3], W[4], W[5], wires=1)
    qml.Rot(W[6], W[7], W[8], wires=2)

    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])
    qml.CNOT(wires=[2, 0])  # fecha o anel


# =============================================================================
#  CIRCUITO PRINCIPAL (QNODE)
# =============================================================================

@qml.qnode(dev)
def circuit(x, weights):
    """
    Circuito quantico variacional para regressao - 3 qubits.

    Feature Map (reescalado para usar range completo [0, pi]):

        Eixo Y: pi*x, pi*x^2, pi*x^3  (polinomios normalizados)
            Captura relacoes lineares, quadraticas e cubicas.
            Multiplicar por pi garante que o qubit rotaciona ate o polo oposto,
            usando toda a resolucao angular disponivel.

        Eixo Z: pi*sin(pi*x), pi*cos(pi*x), pi*sin(2*pi*x)
            Componentes de Fourier - capturam periodicidade do seno alvo.
            sin(pi*x): meia-onda
            cos(pi*x): defasado 90 graus
            sin(2*pi*x): frequencia dupla - harmonica de 2a ordem

    Medicao: retorna 4 valores separados.
    IMPORTANTE: dentro do qnode nao e possivel fazer aritmetica entre
    medicoes - o PennyLane retorna objetos ExpectationMP, nao floats.
    A combinacao e feita FORA do circuito, em circuit_output().

    Parametros
    ----------
    x : float
        Valor de entrada (escalar)
    weights : np.ndarray de shape (N_LAYERS, 9)
        Parametros treinaveis do circuito

    Retorna
    -------
    tuple : (Z0, Z1, Z2, Z0Z1) - 4 valores de expectativa em [-1, 1]
    """
    # -- Feature Map - reescalado para range completo [0, pi] --
    qml.AngleEmbedding(
        [np.pi * x, np.pi * x**2, np.pi * x**3],
        wires=[0, 1, 2],
        rotation='Y'
    )
    # Componentes de Fourier no eixo Z
    qml.AngleEmbedding(
        [np.pi * np.sin(np.pi * x),
         np.pi * np.cos(np.pi * x),
         np.pi * np.sin(2 * np.pi * x)],
        wires=[0, 1, 2],
        rotation='Z'
    )

    # -- Ansatz variacional --
    for i in range(N_LAYERS):
        layer(weights[i])

    # -- Medicao - retorna 4 valores para combinacao externa --
    return (
        qml.expval(qml.PauliZ(0)),
        qml.expval(qml.PauliZ(1)),
        qml.expval(qml.PauliZ(2)),
        qml.expval(qml.PauliZ(0) @ qml.PauliZ(1)),
    )


# =============================================================================
#  WRAPPER DE OUTPUT - COMBINACAO COM LEARNABLE WEIGHTS
# =============================================================================

def circuit_output(x, weights, readout_w):
    """
    Wrapper que chama circuit() e combina as medicoes com pesos treinaveis.

    [v4] LEARNABLE READOUT WEIGHTS:
        Antes (v3): pesos fixos hardcoded - 0.4, 0.3, 0.2, 0.1 (chute)
        Agora (v4): pesos aprendidos junto com o circuito

        readout_w e um vetor de 4 valores (requires_grad=True) que passa
        por softmax para garantir que somem 1 e sejam todos positivos.
        Isso mantem o range de saida em [-1, 1] para o mapeamento (pred+1)/2.

        Por que softmax em vez de normalizacao linear?
            Softmax e diferenciavel e penaliza pesos extremos, incentivando
            o modelo a usar todos os qubits em vez de colapsar em um so.

    Parametros
    ----------
    x : float
    weights : np.ndarray de shape (N_LAYERS, 9) - pesos do circuito
    readout_w : np.ndarray de shape (4,) - pesos da medicao (treinaveis)

    Retorna
    -------
    float : escalar combinado em [-1, 1]
    """
    z0, z1, z2, z0z1 = circuit(x, weights)

    # Softmax para normalizar os pesos - garante soma=1 e todos positivos
    w_exp = np.exp(readout_w - np.max(readout_w))  # subtrai max para estabilidade
    w_norm = w_exp / np.sum(w_exp)

    return w_norm[0] * z0 + w_norm[1] * z1 + w_norm[2] * z2 + w_norm[3] * z0z1


# =============================================================================
#  FUNCAO DE CUSTO (COM MINI-BATCHES + DATA AUGMENTATION)
# =============================================================================

def cost(params):
    """
    Funcao de custo MSE com mini-batch e data augmentation para a QNN.

    Recebe params como vetor concatenado [weights.flatten(), readout_w]
    e separa internamente - necessario porque o otimizador opera em um
    unico array de parametros.

    [v4] DATA AUGMENTATION:
        Adiciona ruido gaussiano pequeno (std=0.01) nos inputs X durante treino.
        Isso cria variacoes sinteticas do dataset a cada epoch, forcando o
        modelo a aprender a funcao de forma mais robusta, nao apenas memorizar
        os 100 pontos exatos.

        Beneficio principal: reduz o erro nas bordas (x ~ 0 e x ~ 1) que
        eram visivelmente piores no grafico "Esperado vs Previsto" da v3.

        O ruido e aplicado APENAS durante o treino (cost()), nunca na
        avaliacao (cost_full()) e na geracao dos graficos.

    Mapeamento de output:
        pred_raw = combinacao_ponderada(Z0, Z1, Z2, Z0Z1) em [-1, 1]
        pred     = (pred_raw + 1) / 2 em [0, 1]

    Parametros
    ----------
    params : np.ndarray de shape (N_LAYERS*9 + 4,)
        Vetor concatenado de [weights.flatten(), readout_w]

    Retorna
    -------
    float : MSE medio sobre o mini-batch
    """
    # Separa os parametros do circuito e os readout weights
    w      = params[:N_LAYERS * 9].reshape(N_LAYERS, 9)
    r_w    = params[N_LAYERS * 9:]

    # Mini-batch aleatorio
    idx     = np.random.choice(len(X), BATCH_SIZE, replace=False)
    X_batch = X[idx]
    y_batch = y[idx]

    # [v4] Data augmentation: ruido gaussiano nos inputs
    # std=0.01 e pequeno o suficiente para nao distorcer o seno
    # clip para manter os valores aumentados dentro do range [0, 1]
    X_aug = np.clip(X_batch + np.random.normal(0, 0.01, X_batch.shape), 0, 1)

    loss = 0.0
    for xi, yi in zip(X_aug, y_batch):
        pred_raw = circuit_output(xi, w, r_w)
        pred     = (pred_raw + 1) / 2   # [-1,1] -> [0,1]
        loss    += (pred - yi) ** 2

    return loss / BATCH_SIZE


# =============================================================================
#  CIRCUITO AUXILIAR - ESTADO COMPLETO (PARA BLOCH SPHERE)
# =============================================================================

@qml.qnode(dev_state)
def get_state(x, weights):
    """
    Retorna o vetor de estado completo do circuito (para visualizacao).

    Usa o mesmo feature map e ansatz do circuito principal, mas retorna
    qml.state() em vez de medicao - necessario para a Bloch Sphere.

    Parametros
    ----------
    x : float
    weights : np.ndarray de shape (N_LAYERS, 9)

    Retorna
    -------
    np.ndarray : vetor de estado complexo de dimensao 2^3 = 8
    """
    qml.AngleEmbedding(
        [np.pi * x, np.pi * x**2, np.pi * x**3],
        wires=[0, 1, 2],
        rotation='Y'
    )
    qml.AngleEmbedding(
        [np.pi * np.sin(np.pi * x),
         np.pi * np.cos(np.pi * x),
         np.pi * np.sin(2 * np.pi * x)],
        wires=[0, 1, 2],
        rotation='Z'
    )
    for i in range(N_LAYERS):
        layer(weights[i])

    return qml.state()


# =============================================================================
#  BLOCH SPHERE - COORDENADAS
# =============================================================================

def bloch_coords(state, wire):
    """
    Calcula as coordenadas (x, y, z) da Bloch Sphere para um qubit especifico.

    Processo:
        1. Reduz o estado full do sistema para a matriz densidade do qubit `wire`
           via qml.math.reduce_statevector (traco parcial)
        2. Calcula os valores esperados das matrizes de Pauli X, Y, Z
           usando a propriedade: <sigma> = Tr(rho * sigma)

    As coordenadas (x, y, z) descrevem onde o estado quantico esta
    na superficie (estado puro) ou interior (estado misto) da esfera de Bloch.

    Parametros
    ----------
    state : np.ndarray - vetor de estado do sistema completo
    wire : int         - indice do qubit (0, 1 ou 2)

    Retorna
    -------
    list[float] : [x, y, z] - coordenadas na Bloch Sphere
    """
    rho = qml.math.reduce_statevector(state, indices=[wire])

    sigma_x = np.array([[0,  1 ], [1,  0 ]])
    sigma_y = np.array([[0, -1j], [1j, 0 ]])
    sigma_z = np.array([[1,  0 ], [0, -1 ]])

    bx = float(np.real(np.trace(rho @ sigma_x)))
    by = float(np.real(np.trace(rho @ sigma_y)))
    bz = float(np.real(np.trace(rho @ sigma_z)))

    return [bx, by, bz]


# =============================================================================
#  DADOS DE TREINO
# =============================================================================

# 100 pontos uniformes em [0, 1]
X = np.linspace(0, 1, 100)

# Funcao alvo: seno normalizado para [0, 1]
# sin(x * 3) varia em [-1, 1] -> (sin + 1) / 2 em [0, 1]
y = (np.sin(X * 3) + 1) / 2


# =============================================================================
#  INICIALIZACAO DOS PARAMETROS
# =============================================================================

# Pesos do circuito: (N_LAYERS, 9) - 3 angulos por qubit x 3 qubits
weights_circuit = np.random.randn(N_LAYERS, 9, requires_grad=True)

# [v4] Learnable readout weights: 4 valores (um por medicao)
# Inicializados uniformemente - o modelo aprende a distribuicao ideal
# Sera passado por softmax em circuit_output(), entao a escala inicial nao importa
readout_w = np.zeros(4, requires_grad=True)

# Concatena tudo em um unico vetor para o otimizador
# O otimizador opera em um array flat - separamos dentro de cost()
params = np.concatenate([weights_circuit.flatten(), readout_w])
params.requires_grad = True

# Instancia o otimizador adaptativo v3.0
opt = KazuhaOptimizer(
    lr_adam            = 0.02,
    lr_rms             = 0.008,
    patience           = 15,
    cooldown           = 3,
    window_size        = 10,
    variance_threshold = 1e-8,
    decay_interval     = 15,
    decay_factor       = 0.99,
    restart_period     = 80,    # [v4] aumentado de 40 para 80 - ciclos mais longos
    rollback_threshold = 1.5,
    noise_max          = 0.05,  # [v3] exploracao inicial intensa
    noise_min          = 0.001, # [v3] refinamento suave no final
    noise_decay        = 0.005, # [v3] taxa de decaimento do ruido
)

loss_history      = []
full_loss_history = []
state_history     = []

best_full_loss   = float("inf")
best_full_params = params.copy()


def cost_full(p):
    """
    Custo avaliado no dataset completo (100 pontos) SEM data augmentation.

    Usado apenas para checkpoint e logging - nao para o gradiente.
    Reflete a generalizacao real do modelo sem ruido nos inputs.

    Parametros
    ----------
    p : np.ndarray de shape (N_LAYERS*9 + 4,)
    """
    w   = p[:N_LAYERS * 9].reshape(N_LAYERS, 9)
    r_w = p[N_LAYERS * 9:]
    loss = 0.0
    for xi, yi in zip(X, y):
        pred = (float(circuit_output(xi, w, r_w)) + 1) / 2
        loss += (pred - yi) ** 2
    return loss / len(X)


# =============================================================================
#  LOOP DE TREINO
# =============================================================================

print("=" * 60)
print("       Iniciando treino da QNN v4.0")
print("=" * 60)

for epoch in range(N_EPOCHS):
    params, loss = opt.step(cost, params)

    loss_history.append(float(loss))
    state_history.append(opt.state)

    # A cada 10 epochs avalia no dataset completo para checkpoint real
    if epoch % 10 == 0:
        full_loss = cost_full(params)
        full_loss_history.append((epoch, full_loss))

        if full_loss < best_full_loss:
            best_full_loss   = full_loss
            best_full_params = params.copy()

    # Log a cada 20 epochs
    if epoch % 20 == 0:
        s = opt.status()
        print(
            f"Epoch {epoch:>3} | "
            f"Opt: {s['state']:>6} | "
            f"Loss batch: {loss:.6f} | "
            f"Loss full: {best_full_loss:.6f} | "
            f"LR: {s['lr_adam']:.5f} | "
            f"Noise: {s['noise_amp']:.4f}"  # [v3] mostra o annealing do ruido
        )

# Recupera melhor checkpoint
params    = best_full_params
best_loss = best_full_loss

# Separa pesos finais
weights_final = params[:N_LAYERS * 9].reshape(N_LAYERS, 9)
readout_final = params[N_LAYERS * 9:]

# Aplica softmax para ver os pesos reais aprendidos
w_exp   = np.exp(readout_final - np.max(readout_final))
w_norm  = w_exp / np.sum(w_exp)

print("\n" + "=" * 60)
print(f"  Treino concluido | Melhor loss (full dataset): {best_loss:.6f}")
print("=" * 60)
print(f"\n[v4] Readout weights aprendidos (apos softmax):")
print(f"  Z0   = {float(w_norm[0]):.4f}  (era fixo 0.4000)")
print(f"  Z1   = {float(w_norm[1]):.4f}  (era fixo 0.3000)")
print(f"  Z2   = {float(w_norm[2]):.4f}  (era fixo 0.2000)")
print(f"  Z0Z1 = {float(w_norm[3]):.4f}  (era fixo 0.1000)")


# =============================================================================
#  BLOCH SPHERE - VISUALIZACAO DOS ESTADOS QUANTICOS
# =============================================================================

def plot_bloch_sphere(points_list, title="Bloch Sphere"):
    """
    Renderiza uma Bloch Sphere com matplotlib puro - sem QuTiP.

    Desenha a esfera unitaria, os tres eixos (X, Y, Z) e plota os pontos
    que representam os estados quanticos de um qubit ao longo do dataset.
    Os pontos sao coloridos com gradiente viridis pela ordem do input X,
    permitindo ver a "trajetoria" do estado quantico conforme x varia.

    Parametros
    ----------
    points_list : list of [x, y, z]
    title : str
    """
    fig = plt.figure(figsize=(6, 6))
    ax  = fig.add_subplot(111, projection='3d')

    # Esfera unitaria (wireframe semitransparente)
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 40)
    sx = np.outer(np.cos(u), np.sin(v))
    sy = np.outer(np.sin(u), np.sin(v))
    sz = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(sx, sy, sz, color="lightgray", alpha=0.2, linewidth=0.4)

    # Eixos X, Y, Z
    for vec, label, color in [
        ([1,0,0], "X", "#e74c3c"),
        ([0,1,0], "Y", "#2ecc71"),
        ([0,0,1], "Z", "#3498db"),
    ]:
        ax.quiver(0, 0, 0, *vec, length=1.3, color=color,
                  arrow_length_ratio=0.1, linewidth=1.5)
        ax.text(vec[0]*1.45, vec[1]*1.45, vec[2]*1.45,
                label, color=color, fontsize=12, fontweight='bold')

    ax.text(0, 0,  1.5, "|0>", fontsize=10, ha='center', color="#3498db")
    ax.text(0, 0, -1.5, "|1>", fontsize=10, ha='center', color="#3498db")

    xs = [p[0] for p in points_list]
    ys = [p[1] for p in points_list]
    zs = [p[2] for p in points_list]

    colors = plt.cm.viridis(np.linspace(0, 1, len(xs)))
    ax.scatter(xs, ys, zs, c=colors, s=12, zorder=5)

    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(title, fontsize=13, pad=12)
    ax.axis('off')

    plt.tight_layout()
    salvar(title.lower().replace(" ", "_").replace("-", "_"))


print("\nGerando visualizacoes da Bloch Sphere...")

coords0_list = []
coords1_list = []
coords2_list = []

for xi in X:
    state = get_state(xi, weights_final)
    coords0_list.append(bloch_coords(state, wire=0))
    coords1_list.append(bloch_coords(state, wire=1))
    coords2_list.append(bloch_coords(state, wire=2))

print("Qubit 0 - Bloch Sphere:")
plot_bloch_sphere(coords0_list, title="Bloch Sphere - Qubit 0")

print("Qubit 1 - Bloch Sphere:")
plot_bloch_sphere(coords1_list, title="Bloch Sphere - Qubit 1")

print("Qubit 2 - Bloch Sphere:")
plot_bloch_sphere(coords2_list, title="Bloch Sphere - Qubit 2")


# =============================================================================
#  GRAFICO 1 - HISTORICO DE LOSS (BATCH + FULL DATASET)
# =============================================================================

fig, ax1 = plt.subplots(figsize=(11, 4))

ax1.plot(loss_history, color="#4C72B0", linewidth=1, alpha=0.6, label="Loss batch (treino)")

full_epochs = [ep for ep, _ in full_loss_history]
full_losses = [fl for _, fl in full_loss_history]
ax1.plot(full_epochs, full_losses, color="#DD8452", linewidth=2, label="Loss full dataset")

ax1.axhline(best_loss, color="red", linestyle="--", linewidth=1,
            label=f"Melhor loss full: {best_loss:.5f}")

ax1.set_title("Loss durante o treino da QNN v4.0", fontsize=14)
ax1.set_xlabel("Epoca")
ax1.set_ylabel("MSE")
ax1.legend()
plt.tight_layout()
salvar("01_loss_treino")


# =============================================================================
#  GRAFICO 2 - PREVISAO vs REAL
# =============================================================================

outputs = []

for xi in X:
    pred_raw = circuit_output(xi, weights_final, readout_final)
    pred     = (float(pred_raw) + 1) / 2
    outputs.append(pred)

plt.figure(figsize=(10, 4))
plt.scatter(X, y,       color="#4C72B0", s=10, label="Real")
plt.scatter(X, outputs, color="#DD8452", s=10, label="Previsto")
plt.title("Esperado vs Previsto", fontsize=14)
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.tight_layout()
salvar("02_esperado_vs_previsto")


# =============================================================================
#  GRAFICO 3 - ESPACO QUANTICO 3D
# =============================================================================

q_vals = []

for xi in X:
    val = float(circuit_output(xi, weights_final, readout_final))
    q_vals.append(val)

fig = plt.figure(figsize=(9, 6))
ax  = fig.add_subplot(111, projection='3d')

ax.scatter(X, q_vals, outputs, c=X, cmap='viridis', s=15)

ax.set_title("Espaco Quantico 3D", fontsize=14)
ax.set_xlabel("Input (x)")
ax.set_ylabel("Output combinado dos qubits")
ax.set_zlabel("Output final mapeado")

plt.tight_layout()
salvar("03_espaco_quantico_3d")


# =============================================================================
#  GRAFICO 4 - ESTADOS DO OTIMIZADOR AO LONGO DO TREINO
# =============================================================================

state_map    = {"adam": 0, "rms": 1, "spsa": 2}
state_colors = {"adam": "#2ecc71", "rms": "#f39c12", "spsa": "#e74c3c"}

plt.figure(figsize=(10, 3))
for s, color in state_colors.items():
    mask = [i for i, st in enumerate(state_history) if st == s]
    plt.scatter(mask, [state_map[s]] * len(mask), color=color, s=10, label=s.upper())

plt.yticks([0, 1, 2], ["Adam", "RMSProp", "SPSA"])
plt.title("Estados do KazuhaOptimizer ao longo do treino", fontsize=13)
plt.xlabel("Epoca")
plt.ylabel("Otimizador ativo")
plt.legend(loc="upper right")
plt.tight_layout()
salvar("04_estados_otimizador")


# =============================================================================
#  GRAFICO 5 - [v4] READOUT WEIGHTS APRENDIDOS
# =============================================================================

# Visualiza os pesos de medicao aprendidos vs os fixos da v3
labels      = ["Z0", "Z1", "Z2", "Z0Z1"]
pesos_v3    = [0.4, 0.3, 0.2, 0.1]
pesos_v4    = [float(w_norm[i]) for i in range(4)]

x_pos = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x_pos - width/2, pesos_v3, width, label="v3 (fixo)", color="#4C72B0", alpha=0.7)
ax.bar(x_pos + width/2, pesos_v4, width, label="v4 (aprendido)", color="#DD8452", alpha=0.9)

ax.set_title("Readout weights: fixos (v3) vs aprendidos (v4)", fontsize=13)
ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.set_ylabel("Peso")
ax.legend()
plt.tight_layout()
salvar("05_readout_weights")


# =============================================================================
#  RESULTADO FINAL
# =============================================================================

print(f"\nGraficos salvos em: {os.path.abspath(OUTPUT_DIR)}/")
print("\nPesos do circuito (melhor checkpoint):")
print(weights_final)