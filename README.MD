# Adaptive-Optimization-Strategies-for-Quantum-Machine-Learning

Este rojeto implementa uma **Rede Neural Quântica (QNN)** para regressão de funções, utilizando circuitos quânticos variacionais e um **otimizador híbrido adaptativo**.


O diferencial está no otimizador, que alterna automaticamente entre:
- Adam
- RMSProp
- SPSA

com base no comportamento do treinamento em tempo real, permitindo melhor convergência e evitando problemas como **barren plateaus**.

---

## Funcionalidades

- Rede Neural Quântica com 3 qubits
- 7 camadas variacionais com emaranhamento em anel
- Feature map com componentes polinomiais e de Fourier
- Pesos de medição treináveis (learnable readout)
- Otimizador híbrido adaptativo inteligente
- Detecção automática de plateau
- Cosine annealing com warm restart
- Noise annealing (exploração → refinamento)
- Geração automática de gráficos

---