# Detecção de Fraudes em Cartão de Crédito com XGBoost e SHAP

Projeto de Machine Learning focado na detecção de transações fraudulentas em um cenário de **desbalanceamento extremo**, utilizando pipelines livres de vazamento de dados (*data leakage*), otimização de hiperparâmetros com `GridSearchCV`, ajuste de limiar de decisão (*threshold tuning*) e explicabilidade de modelo com **SHAP**.

---

## 1. Contexto e Problema de Negócio

O conjunto de dados contém **284.807 transações** realizadas por titulares de cartões europeus, das quais apenas **492 são fraudes (0,1727%)**. 

Em problemas financeiros dessa natureza, a acurácia tradicional é enganosa (um modelo que chutasse "normal" para tudo teria 99,83% de acurácia e zero utilidade). O foco técnico foi maximizar a **Revocação (Recall)** — garantindo que o maior número possível de fraudes reais seja interceptado — enquanto se analisa o impacto na **Precisão (Precision)** para evitar bloqueios indevidos de clientes legítimos.

---

## 2. Arquitetura e Metodologia

* **Engenharia de Atributos:** Aplicação de transformação logarítmica (`np.log1p`) na variável `Amount` (`Amount_log`) para suavizar o impacto de valores extremos (outliers).
* **Divisão Estratificada:** Separação de 80% para treino (227.845 registros) e 20% para teste (56.962 registros), preservando a proporção exata de 0,17% de fraudes em ambos os conjuntos.
* **Tratamento de Desbalanceamento:** Cálculo dinâmico do fator `scale_pos_weight = 577.29` (razão entre transações normais e fraudulentas no treino) aplicado diretamente na função de perda do **XGBoost**.
* **Prevenção de Data Leakage:** Uso de `ColumnTransformer` (`StandardScaler` aplicado apenas em `Time` e `Amount_log`, mantendo `V1` a `V28` intactas) encapsulado dentro de um `Pipeline` do Scikit-Learn durante a validação cruzada (`StratifiedKFold`).

---

## 3. Resultados Obtidos

| Modelo / Configuração | Precisão (Precision) | Revocação (Recall) | F1-Score | Comportamento Operacional |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost Base (Limiar 0.5)** | **87,00%** | 83,00% | **0,8500** | Interceptou 81 de 98 fraudes reais com apenas 12 falsos positivos. |
| **XGBoost Otimizado (Limiar 0.5)** | 10,24% | **89,80%** | 0,1839 | Hiperparâmetros: `max_depth=3`, `learning_rate=0.05`, `n_estimators=100`. |
| **XGBoost Otimizado (Limiar 0.3)** | 4,43% | **92,86%** | 0,0845 | Alta sensibilidade para triagem preventiva (ex.: envio de SMS de confirmação). |

> **Conclusão de Negócio:** O modelo base apresentou o melhor equilíbrio para bloqueio automático de transações (`F1-Score = 0.85`). Já o modelo otimizado via `GridSearchCV` (focado em `scoring='recall'`) elevou a captura de fraudes para quase **93%** no limiar `0.3`, sendo ideal para sistemas de alerta em duas etapas onde o custo de deixar uma fraude passar supera o custo de uma verificação adicional.

---

## 4. Explicabilidade do Modelo (SHAP)

Para evitar o efeito "caixa-preta" exigido em auditorias financeiras, foram geradas análises globais e locais via **TreeExplainer (SHAP)**:

* **Principais Variáveis Preditoras (Global):** As componentes **`V14`**, **`V4`**, **`V10`** e **`V12`** lideram o impacto nas decisões. Valores fortemente negativos em `V14` e `V10` e valores positivos elevados em `V4` empurram a probabilidade para fraude.
* **Auditoria Individual (Waterfall Plot):** Na análise de uma transação fraudulenta real do conjunto de teste (pontuação final $f(x) = 5.343$ contra uma base neutra de $0.002$), o fator determinante foi `V14 = -6.174`, que isoladamente adicionou **`+2.31`** ao índice de risco, seguido por `V10 = -4.881` (`+0.84`) e `V17 = -6.537` (`+0.52`).

---

## 5. Como Executar o Projeto

1. Clone o repositório e acesse a pasta do projeto:
   ```bash
   git clone [https://github.com/Cosme855/SEU-REPOSITORIO.git](https://github.com/Cosme855/SEU-REPOSITORIO.git)
   cd SEU-REPOSITORIO