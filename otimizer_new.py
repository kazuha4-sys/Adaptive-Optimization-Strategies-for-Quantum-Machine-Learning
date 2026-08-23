"""
KazuhaOptimizer v3.0
Otimizador Adaptativo para QNN (PennyLane)

Estrategia: troca automatica entre Adam / RMSProp / SPSA
baseada em metricas de convergencia em tempo real.

Melhorias v2.0:
    [+] Deteccao de plateau por variancia de janela deslizante
    [+] Decay de LR corrigido - por intervalo de steps, nao a cada step
    [+] Rollback menos agressivo (threshold 1.5x em vez de 1.2x)
    [+] Cosine Annealing com Warm Restart (escapa de minimos locais)
    [+] diff calculado contra EMA (mais estavel que diff pontual)
    [+] Calculo de grad_norm a cada 5 steps (menos custo computacional)
    [+] Metodo status() para logging e debug

Melhorias v3.0:
    [+] Noise annealing no SPSA - comeca em 0.05, decai ate 0.001
        (exploracao -> refinamento, igual ao simulated annealing classico)
        Formula: noise(t) = noise_max * exp(-decay * t)
"""

import pennylane as qml
import numpy as np


class KazuhaOptimizer:
    """
    Otimizador adaptativo hibrido para Redes Neurais Quanticas (QNN).

    Combina tres otimizadores do PennyLane e troca entre eles automaticamente
    com base em metricas de convergencia calculadas em tempo real:

        - Adam     -> aprendizado rapido e estavel
        - RMSProp  -> aprendizado lento / gradientes ruidosos
        - SPSA     -> barren plateau (gradiente quase zero)

    Tecnicas adicionais:
        - Cosine Annealing com Warm Restart para escapar de minimos locais
        - Deteccao de plateau por variancia de janela deslizante
        - Noise annealing no SPSA: exploracao intensa no inicio, refinamento no fim
        - Rollback suave se o loss disparar (threshold 1.5x)
        - Decay de LR por intervalo de steps (nao a cada step)

    Parametros
    ----------
    lr_adam : float
        Learning rate inicial do Adam (padrao: 0.01)
    lr_rms : float
        Learning rate inicial do RMSProp (padrao: 0.005)
    patience : int
        N de steps sem melhora antes de acionar SPSA (padrao: 10)
    cooldown : int
        N de steps de espera apos trocar para SPSA (padrao: 5)
    window_size : int
        Tamanho da janela para deteccao de plateau por variancia (padrao: 10)
    variance_threshold : float
        Variancia minima abaixo da qual considera plateau real (padrao: 1e-8)
    decay_interval : int
        A cada quantos steps aplica o decay de LR (padrao: 10)
    decay_factor : float
        Fator multiplicativo do decay de LR (padrao: 0.98)
    restart_period : int
        Periodo T do cosine annealing warm restart (padrao: 50)
    rollback_threshold : float
        Fator acima do best_loss que ativa rollback (padrao: 1.5)
    noise_max : float
        [v3] Amplitude maxima do ruido no SPSA — fase de exploracao (padrao: 0.05)
    noise_min : float
        [v3] Amplitude minima do ruido no SPSA — fase de refinamento (padrao: 0.001)
    noise_decay : float
        [v3] Taxa de decaimento exponencial do ruido por step (padrao: 0.005)
    """

    def __init__(
        self,
        lr_adam=0.01,
        lr_rms=0.005,
        patience=10,
        cooldown=5,
        window_size=10,
        variance_threshold=1e-8,
        decay_interval=10,
        decay_factor=0.98,
        restart_period=50,
        rollback_threshold=1.5,
        noise_max=0.05,
        noise_min=0.001,
        noise_decay=0.005,
    ):
        # -- Learning rates base (guardados para o warm restart) --
        self.base_lr_adam = lr_adam
        self.base_lr_rms  = lr_rms
        self.lr_adam      = lr_adam
        self.lr_rms       = lr_rms

        # -- Instancias dos otimizadores --
        self.adam = qml.AdamOptimizer(stepsize=lr_adam)
        self.rms  = qml.RMSPropOptimizer(stepsize=lr_rms)
        self.spsa = qml.SPSAOptimizer(maxiter=1)

        # -- Hiperparametros de controle --
        self.patience           = patience
        self.cooldown           = cooldown
        self.window_size        = window_size
        self.variance_threshold = variance_threshold
        self.decay_interval     = decay_interval
        self.decay_factor       = decay_factor
        self.restart_period     = restart_period
        self.rollback_threshold = rollback_threshold

        # -- [v3] Parametros do noise annealing --
        self.noise_max   = noise_max
        self.noise_min   = noise_min
        self.noise_decay = noise_decay

        # -- Estado interno --
        self.state            = "adam"  # otimizador ativo no momento
        self.cooldown_counter = 0       # timer de cooldown apos ativar SPSA
        self.stagnation_count = 0       # contador de steps sem melhora
        self.step_count       = 0       # total de steps executados

        # -- Metricas de historico --
        self.last_loss   = None
        self.loss_ma     = None         # media movel exponencial (EMA)
        self.best_loss   = float("inf")
        self.best_params = None
        self.loss_window = []           # janela deslizante para variancia

    # =========================================================================
    #  METODOS AUXILIARES PRIVADOS
    # =========================================================================

    def _update_moving_avg(self, loss, alpha=0.1):
        """
        Atualiza a Media Movel Exponencial (EMA) do loss.

        A EMA suaviza o sinal de loss, reduzindo o impacto de flutuacoes
        pontuais na tomada de decisao do otimizador.

            loss_ma(t) = (1 - alpha) * loss_ma(t-1) + alpha * loss(t)

        Parametros
        ----------
        loss : float   - loss do step atual
        alpha : float  - peso do novo valor (padrao: 0.1)
        """
        if self.loss_ma is None:
            self.loss_ma = loss
        else:
            self.loss_ma = (1 - alpha) * self.loss_ma + alpha * loss

    def _update_loss_window(self, loss):
        """
        Mantem uma janela deslizante das ultimas `window_size` losses.
        Usada para calcular variancia e detectar plateau com mais precisao.
        """
        self.loss_window.append(loss)
        if len(self.loss_window) > self.window_size:
            self.loss_window.pop(0)

    def _is_plateau_by_variance(self):
        """
        Detecta barren plateau com base na variancia da janela de loss.

        Retorna True se a variancia das ultimas losses for menor que
        `variance_threshold` - indicando que o treino travou de verdade.

        Mais robusto do que checar apenas o diff pontual entre dois steps,
        pois considera o comportamento nas ultimas N iteracoes.

        Retorna
        -------
        bool : True se detectar plateau, False caso contrario.
        """
        if len(self.loss_window) < self.window_size:
            return False  # janela ainda incompleta
        variance = float(np.var(self.loss_window))
        return variance < self.variance_threshold

    def _estimate_grad_norm(self, cost_fn, params):
        """
        Estima a norma L2 do gradiente via diferenciacao automatica do PennyLane.

        Norma baixa (< 1e-5) e sinal de gradiente vanishing / barren plateau.
        Usa try/except como fallback caso a diferenciacao falhe.

        Retorna
        -------
        float : norma do gradiente (0.0 em caso de falha)
        """
        try:
            grad_fn = qml.grad(cost_fn)
            grad    = grad_fn(params)
            return float(np.linalg.norm(grad))
        except Exception:
            return 0.0  # fallback seguro

    def _adapt_lr(self):
        """
        Aplica decay multiplicativo ao learning rate.

        Chamado apenas a cada `decay_interval` steps - nao a cada step -
        para evitar o colapso prematuro do LR que impedia o treino.

        LR minimo: 1e-5 (clamp para nao zerar completamente).
        """
        self.lr_adam = max(self.lr_adam * self.decay_factor, 1e-5)
        self.lr_rms  = max(self.lr_rms  * self.decay_factor, 1e-5)

        # recria os otimizadores com os novos LRs
        self.adam = qml.AdamOptimizer(stepsize=self.lr_adam)
        self.rms  = qml.RMSPropOptimizer(stepsize=self.lr_rms)

    def _cosine_restart_lr(self):
        """
        Cosine Annealing com Warm Restart (SGDR - Loshchilov & Hutter, 2017).

        Varia o LR do Adam em formato cosseno dentro de um periodo T.
        Ao fim de cada periodo, reinicia a partir do LR base.
        Isso cria "pulsos" de LR alto que ajudam a escapar de minimos locais.

            lr(t) = lr_base * 0.5 * (1 + cos(pi * (t mod T) / T))

        Aplicado apenas ao Adam (otimizador principal).
        """
        t  = self.step_count % self.restart_period
        T  = self.restart_period
        lr = self.base_lr_adam * 0.5 * (1 + np.cos(np.pi * t / T))

        self.lr_adam = max(float(lr), 1e-5)
        self.adam    = qml.AdamOptimizer(stepsize=self.lr_adam)

    def _noise_amplitude(self):
        """
        [v3] Calcula a amplitude do ruido injetado no SPSA via annealing exponencial.

        Estrategia de exploracao -> refinamento:
            - Steps iniciais: ruido alto (noise_max = 0.05)
              Permite grandes saltos para escapar de minimos locais
            - Steps finais: ruido baixo (noise_min = 0.001)
              Refinamento fino sem perturbar uma boa solucao encontrada

        Formula:
            amplitude(t) = max(noise_min, noise_max * exp(-noise_decay * t))

        Onde t = step_count (numero total de steps executados).

        Isso e analogo a temperatura no simulated annealing classico:
        comeca quente (exploracao) e esfria progressivamente (refinamento).

        Retorna
        -------
        float : amplitude do ruido para o step atual
        """
        amplitude = self.noise_max * np.exp(-self.noise_decay * self.step_count)
        return max(float(amplitude), self.noise_min)

    # =========================================================================
    #  METODO PRINCIPAL
    # =========================================================================

    def step(self, cost_fn, params):
        """
        Executa um passo de otimizacao adaptativa.

        Fluxo completo:
            1. Aplica o otimizador ativo (Adam / RMSProp / SPSA)
            2. Calcula loss atual, atualiza EMA e janela deslizante
            3. Salva best_params se houve melhora
            4. Estima norma do gradiente (a cada 5 steps)
            5. Decide qual otimizador usar no proximo step
            6. Aplica decay de LR (a cada `decay_interval` steps)
            7. Aplica cosine annealing warm restart
            8. Rollback suave se loss disparar (> best * threshold)

        Parametros
        ----------
        cost_fn : callable
            Funcao de custo que recebe `params` e retorna um escalar.
        params : np.ndarray
            Vetor de parametros treinaveis do circuito quantico.

        Retorna
        -------
        new_params : np.ndarray  - parametros atualizados
        current_loss : float     - loss com os novos parametros
        """
        self.step_count += 1

        # -- Inicializacao no primeiro step --
        if self.last_loss is None:
            self.last_loss   = float(cost_fn(params))
            self.best_params = params.copy()

        # -- 1. Aplicar otimizador ativo --
        if self.state == "adam":
            new_params = self.adam.step(cost_fn, params)

        elif self.state == "rms":
            new_params = self.rms.step(cost_fn, params)

        elif self.state == "spsa":
            new_params = self.spsa.step(cost_fn, params)

        else:
            new_params = self.adam.step(cost_fn, params)  # fallback seguro

        # -- 2. Calcular metricas --
        # float() garante que nunca carregamos um tensor do PennyLane nas
        # comparacoes e no round() do status() - evita TypeError em ambos
        current_loss = float(cost_fn(new_params))

        # diff comparado a EMA - mais estavel do que diff pontual entre steps
        reference = self.loss_ma if self.loss_ma is not None else self.last_loss
        diff      = abs(current_loss - reference)

        self._update_moving_avg(current_loss)
        self._update_loss_window(current_loss)

        # -- 3. Salvar melhor estado --
        if current_loss < self.best_loss:
            self.best_loss   = current_loss
            self.best_params = new_params.copy()

        # -- 4. Estimar norma do gradiente (a cada 5 steps) --
        # Calculo custoso - feito com parcimonia para nao dobrar o tempo
        grad_norm = 0.0
        if self.step_count % 5 == 0:
            grad_norm = self._estimate_grad_norm(cost_fn, new_params)

        # -- 5. Logica de decisao do otimizador --
        if self.cooldown_counter > 0:
            # Em cooldown apos SPSA - nao troca, so decrementa o timer
            self.cooldown_counter -= 1

        else:
            plateau_detectado = self._is_plateau_by_variance()

            if diff > 1e-3:
                # Melhora boa -> Adam (aprendizado rapido)
                self.state            = "adam"
                self.stagnation_count = 0

            elif diff > 1e-4:
                # Melhora lenta -> RMSProp (mais estavel em gradientes ruidosos)
                self.state            = "rms"
                self.stagnation_count = 0

            else:
                # Praticamente sem melhora
                self.stagnation_count += 1

                if plateau_detectado or grad_norm < 1e-5:
                    # Plateau confirmado -> SPSA + ruido com annealing [v3]
                    self.state            = "spsa"
                    self.cooldown_counter = self.cooldown

                    # [v3] Amplitude do ruido diminui com o tempo:
                    # inicio = exploracao intensa (0.05)
                    # fim    = refinamento suave  (0.001)
                    amp        = self._noise_amplitude()
                    noise      = np.random.normal(0, amp, new_params.shape)
                    new_params = new_params + noise

                elif self.stagnation_count > self.patience:
                    # Muitos steps sem melhora -> forcar SPSA
                    self.state            = "spsa"
                    self.cooldown_counter = self.cooldown
                    self.stagnation_count = 0

                    # [v3] Mesmo ruido annealing aqui
                    amp        = self._noise_amplitude()
                    noise      = np.random.normal(0, amp, new_params.shape)
                    new_params = new_params + noise

        # -- 6. Decay de LR (apenas a cada `decay_interval` steps) --
        if self.step_count % self.decay_interval == 0:
            self._adapt_lr()

        # -- 7. Cosine Annealing Warm Restart --
        self._cosine_restart_lr()

        # -- 8. Rollback suave (threshold 1.5x - menos agressivo) --
        if current_loss > self.best_loss * self.rollback_threshold:
            new_params = self.best_params.copy()

        # -- Atualizar last_loss --
        self.last_loss = float(current_loss)

        return new_params, current_loss

    def get_best(self):
        """
        Retorna os melhores parametros e o melhor loss encontrados.

        Retorna
        -------
        best_params : np.ndarray
        best_loss   : float
        """
        return self.best_params, self.best_loss

    def status(self):
        """
        Retorna um dicionario com o estado atual do otimizador.
        Util para logging e debug durante o treino.

        Retorna
        -------
        dict com: state, step_count, lr_adam, lr_rms, best_loss,
                  loss_ma, cooldown_counter, stagnation_count, noise_amp
        """
        # Converte para float puro antes do round -
        # PennyLane retorna tensors que nao implementam __round__
        def _to_float(v):
            try:
                return float(v)
            except Exception:
                return None

        best = _to_float(self.best_loss)
        ma   = _to_float(self.loss_ma)

        return {
            "state"            : self.state,
            "step_count"       : self.step_count,
            "lr_adam"          : round(_to_float(self.lr_adam), 6),
            "lr_rms"           : round(_to_float(self.lr_rms),  6),
            "best_loss"        : round(best, 6) if best is not None and best != float("inf") else None,
            "loss_ma"          : round(ma,   6) if ma   is not None else None,
            "cooldown_counter" : self.cooldown_counter,
            "stagnation_count" : self.stagnation_count,
            # [v3] amplitude atual do ruido - util para acompanhar o annealing
            "noise_amp"        : round(self._noise_amplitude(), 5),
        }