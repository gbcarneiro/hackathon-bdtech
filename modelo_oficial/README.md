# Documentação Técnica - Modelo Heurístico

## Visão Geral

Este documento detalha a implementação técnica da heurística desenvolvida para previsão de demanda. O modelo combina padrões históricos, sazonalidade e tendências para gerar previsões precisas e eficientes.

## Arquitetura do Modelo

### Componentes Principais

O modelo heurístico combina três componentes fundamentais:

1. **Componente Recente (b)**: Baseado nas vendas das últimas semanas de 2022
2. **Componente Sazonal (a)**: Padrões históricos de janeiro com fallback hierárquico
3. **Componente de Tendência (slope)**: Tendência linear calculada a partir de semanas históricas

### Fórmula Principal

```
y_float = w_rec * b + w_jan * a + w_tr * (semana * slope)
```

Onde:
- `w_rec`, `w_jan`, `w_tr`: Pesos dos componentes (normalizados)
- `b`: Média das vendas recentes (últimas semanas de 2022)
- `a`: Padrão sazonal de janeiro com fallback hierárquico
- `slope`: Tendência linear por par (PDV, Produto)

## Implementação Detalhada

### 1. Preparação dos Dados (`prepare_bases`)

```python
def prepare_bases(pdvs, vendas, produtos):
    # Cria agregações semanais (ISO week)
    # Define grupos baseados em premise + categoria
    # Separa dados recentes, de janeiro e base de 2022
```

**Funcionalidades:**
- Conversão de datas para formato ISO week
- Criação de grupos para capturar padrões similares
- Agregação de vendas por semana, PDV e produto
- Separação de janelas temporais (recente, janeiro, histórico)

### 2. Cálculo de Fatores de Grupo (`gf`)

```python
# Fator de crescimento dezembro -> janeiro
gf_raw = (q_jan + alpha) / (q_dec + alpha)
gf_shrunk = (m / (m + k_gf)) * gf_raw + (k_gf / (m + k_gf)) * 1.0
gf = clip(gf_shrunk, GF_CAP[0], GF_CAP[1])
```

**Parâmetros:**
- `alpha`: Fator de suavização (padrão: 1.0)
- `k_gf`: Fator de encolhimento (padrão: 20.0)
- `GF_CAP`: Limites para o fator (padrão: 0.8-1.2)

### 3. Pesos Sazonais (`w_s`)

```python
# Distribuição de vendas por semana de janeiro
w_raw = quantity / q_j_total
w = (n / (n + beta)) * w_raw + (beta / (n + beta)) * (1/5)
w_s = w * 5  # Normalização para 5 semanas
```

**Parâmetros:**
- `beta`: Fator de suavização semanal (padrão: 10.0)

### 4. Fallback Hierárquico

O modelo implementa um sistema robusto de fallback para lidar com dados ausentes:

#### Para o componente recente (b):
```
b_pair -> b_prod -> b_pdv -> fill_value
```

#### Para o componente sazonal (a):
```
a_pair -> a_prod -> a_pdv -> a_grp -> 0.0
```

### 5. Gating de Pares

Apenas pares (PDV, Produto) que atendem aos critérios são considerados:

```python
gate_mask = (rec_sum > 0) | (jan_sum > 0) | (rec_cntpos >= min_support_pair)
```

**Critérios:**
- Vendas recentes > 0 OU
- Vendas em janeiro > 0 OU  
- Suporte mínimo nas vendas recentes

### 6. Cálculo de Probabilidade (`phi`)

```python
phi = sup_jan / (sup_jan + 5.0)
```

Onde `sup_jan` é o número de semanas com vendas > 0 em janeiro.

### 7. Geração de Previsões (`_generate_predictions`)

```python
# Combinação dos componentes
a_target = gf * b * w_s
a = phi * a_obs + (1 - phi) * a_target
y_float = w_rec * b + w_jan * a + w_tr * (semana * slope)
```

### 8. Sistema de Ranking Híbrido

Para seleção inteligente de submissões:

```python
if method == 'hybrid':
    score = y_float * (1 + gamma_phi * phi) * (1 + gamma_rec * (rec_cntpos / rec_norm))
    candidates = sort_by(score, y_float)
```

**Parâmetros:**
- `gamma_phi`: Peso da probabilidade (padrão: 0.40)
- `gamma_rec`: Peso da incidência recente (padrão: 0.10)

## Parâmetros Otimizados

### Parâmetros Principais (BEST_HEURISTIC_PARAMS)

```python
WEIGHTS = {
    "w_rec": 0.7222222222222222,  # Peso componente recente
    "w_jan": 0.2777777777777778,  # Peso componente sazonal
    "w_tr": 0.0                   # Peso componente tendência
}

SHRINK = {
    "k_gf": 20.0,        # Fator de encolhimento grupo
    "alpha_cnt": 1.0,    # Suavização contagem
    "beta_week": 10.0    # Suavização semanal
}

GF_CAP = (0.8, 1.2)  # Limites fator grupo

GATE = {
    "min_support_pair": 2,
    "allow_if_rec_or_jan": True
}

CAPS = {
    "pair_p95_mult": 1.5  # Multiplicador percentil 95
}

TREND = {
    "hist_weeks": [45, 46, 47, 48],
    "cap_quantile": 0.95,
    "min_support": 4
}
```

### Parâmetros de Fine-tuning

O script `v2_heuristic_hyperparams.py` otimiza:

1. **SHRINK.beta_week**: Suavização do peso semanal
2. **SHRINK.k_gf**: Shrink do fator grupo
3. **GF_CAP**: Limites para fator grupo
4. **CAPS.pair_p95_mult**: Cap por par
5. **TREND.cap_quantile**: Corte para slope
6. **RANKING.gamma_phi**: Peso probabilidade
7. **RANKING.gamma_rec**: Peso incidência recente

## Estratégia de Otimização

### Busca Coordenada

1. **Primeira passada**: Testa todos os parâmetros sequencialmente
2. **Segunda passada**: Refina os 2 parâmetros mais impactantes
3. **Critério de parada**: Melhoria < tolerância (1e-4)

### Avaliação

- **Métrica**: WMAPE (Weighted Mean Absolute Percentage Error)
- **Período**: Simulação de todo o ano de 2022
- **Validação**: Comparação com vendas reais

## Fluxo de Execução

1. **Carregamento**: Leitura dos arquivos parquet
2. **Preparação**: Criação de agregações e grupos
3. **Cálculo de fatores**: GF, pesos sazonais, fallbacks
4. **Geração de previsões**: Aplicação da fórmula principal
5. **Ranking e seleção**: Sistema híbrido de priorização
6. **Saída**: Arquivos de submissão e visualizações

## Otimizações de Performance

1. **Cache de bases**: Evita recálculo desnecessário
2. **Operações vetorizadas**: Uso eficiente do NumPy/Pandas
3. **Seleção inteligente**: Limite de 1.5M linhas de submissão
4. **Processamento em lotes**: Agregações otimizadas

## Tratamento de Casos Especiais

1. **Dados ausentes**: Sistema robusto de fallback
2. **Outliers**: Caps baseados em percentis
3. **Sazonalidade**: Pesos específicos por semana
4. **Sparsidade**: Gating baseado em suporte mínimo

## Monitoramento e Logging

- **Métricas**: WMAPE, tempo de execução, linhas processadas
- **Visualizações**: Gráficos de comparação real vs predito
- **Relatórios**: JSON com histórico de otimização
- **Validação**: Simulação completa de 2022

Este modelo representa um equilíbrio entre precisão, interpretabilidade e eficiência computacional, sendo adequado para ambientes de produção com restrições de tempo e recursos.
