# Hackathon BD Tech

## Introdução sobre o problema 

Este projeto aborda o desafio de previsão de demanda para produtos em pontos de venda (PDVs) específicos. O objetivo é prever a quantidade de vendas para as primeiras 5 semanas de janeiro de 2023, baseando-se nos dados históricos de vendas de 2022.

O problema envolve:
- **Previsão temporal**: Prever vendas futuras baseadas em padrões históricos
- **Granularidade específica**: Previsões por par (PDV, Produto) individual
- **Sazonalidade**: Considerar padrões sazonais, especialmente entre dezembro e janeiro
- **Escalabilidade**: Processar milhares de combinações PDV-Produto eficientemente

## Descrição da base de dados 

O dataset contém três tabelas principais:

1. **PDVs (Pontos de Venda)**: Informações sobre os estabelecimentos
   - `pdv`: Identificador único do PDV
   - `premise`: Tipo de estabelecimento
   - `categoria_pdv`: Categoria do PDV

2. **Produtos**: Catálogo de produtos
   - `produto`: Identificador único do produto
   - `label`: Nome/descrição do produto
   - `fabricante`: Fabricante do produto
   - `categoria`: Categoria do produto

3. **Vendas**: Transações históricas de 2022
   - `transaction_date`: Data da transação
   - `internal_store_id`: ID do PDV (relaciona com pdv)
   - `internal_product_id`: ID do produto (relaciona com produto)
   - `quantity`: Quantidade vendida

Os dados são processados para criar agregações semanais (ISO week) e grupos baseados em combinações de `premise` e `categoria` para capturar padrões de comportamento similares.

## Abordagem escolhida 

Após uma análise exploratória extensiva dos dados e testes com diversas abordagens (modelos de machine learning tradicionais, séries temporais, e outras heurísticas), a solução escolhida foi uma **heurística híbrida com fine-tuning de hiperparâmetros**.

### Por que esta abordagem?

1. **Eficiência computacional**: A heurística roda em aproximadamente 50 segundos, permitindo iterações rápidas
2. **Interpretabilidade**: A lógica é transparente e permite ajustes manuais quando necessário
3. **Robustez**: Funciona bem mesmo com dados esparsos ou ausentes
4. **Flexibilidade**: Permite incorporar conhecimento de domínio sobre sazonalidade e padrões de venda

### Estratégia de desenvolvimento:

1. **Análise exploratória**: Identificação de padrões sazonais, especialmente a transição dezembro-janeiro
2. **Heurística base**: Desenvolvimento de uma heurística que combina:
   - Padrões recentes (últimas semanas de 2022)
   - Padrões históricos de janeiro
   - Fatores de ajuste por grupo de produtos/PDVs
3. **Grid search inicial**: Otimização dos parâmetros principais da heurística
4. **Fine-tuning**: Refinamento adicional dos hiperparâmetros mais impactantes

A abordagem final combina três componentes principais:
- **Componente recente (b)**: Média das vendas nas últimas semanas de 2022
- **Componente sazonal (a)**: Padrões históricos de janeiro, com fallback hierárquico
- **Componente de tendência (slope)**: Tendência linear baseada em semanas históricas

## Como executar

O modelo foi desenvolvido de forma modular para facilitar a execução e manutenção:

### Pré-requisitos

1. **Instalar dependências**:
```bash
pip install -r requirements.txt
```

### Execução do modelo

#### Opção 1: Modelo Heurístico Base (Recomendado para uso rápido)

```bash
cd hackathon-bdtech/modelo_oficial
python v2_heuristic_model.py
```

**Características:**
- Usa parâmetros já otimizados através de grid search
- Execução rápida (~50 segundos)
- Gera arquivos de saída:
  - `submission_best.parquet`: Arquivo de submissão
  - `weekly_forecast_plot.png`: Gráfico de comparação
  - `tuning_like_metrics.json`: Métricas de avaliação

#### Opção 2: Fine-tuning Avançado (Para máxima performance)

```bash
cd hackathon-bdtech/modelo_oficial
python v2_heuristic_hyperparams.py
```

**Características:**
- Executa fine-tuning adicional dos hiperparâmetros
- Usa o modelo base como ponto de partida
- Busca coordenada para otimizar 8 parâmetros críticos
- **Tempo de execução**: ~30 minutos (devido ao processo de otimização)
- Gera arquivos de saída:
  - `submission_tuned.parquet`: Arquivo de submissão otimizado
  - `weekly_forecast_plot_tuned.png`: Gráfico de comparação
  - `tuning_report.json`: Relatório detalhado do tuning

**⚠️ Importante**: O modelo final submetido foi gerado através desta opção (fine-tuning), resultando na melhor performance possível mas com tempo de execução maior.

### Estrutura dos arquivos

- **`v2_heuristic_model.py`**: Modelo heurístico principal com parâmetros otimizados
- **`v2_heuristic_hyperparams.py`**: Script de fine-tuning que utiliza o modelo base
- **`README.md`** (na pasta modelo_oficial): Documentação técnica detalhada da implementação

### Saídas geradas

1. **Arquivo de submissão**: Formato parquet com colunas `semana`, `pdv`, `produto`, `quantidade`
2. **Gráfico de análise**: Comparação entre vendas reais de 2022 e previsões simuladas
3. **Métricas**: WMAPE (Weighted Mean Absolute Percentage Error) para avaliação

### Notas importantes

- Os arquivos de dados devem estar no formato parquet na pasta especificada no código
- O modelo processa até 1.5 milhões de linhas de submissão
- **Modelo submetido**: Foi utilizada a Opção 2 (fine-tuning) com tempo de execução de ~30 minutos
- A execução do fine-tuning leva aproximadamente 30 minutos devido ao processo de otimização de hiperparâmetros
- Para detalhes técnicos da implementação, consulte o README.md na pasta `modelo_oficial` 