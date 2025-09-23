# -*- coding: utf-8 -*-
"""
Modelo Heurístico Híbrido para Previsão de Demanda - Hackathon BD Tech

OBJETIVO:
Este script implementa uma heurística híbrida otimizada para prever a quantidade de vendas
de produtos em pontos de venda (PDVs) específicos para as primeiras 5 semanas de janeiro de 2023,
baseando-se nos dados históricos de vendas de 2022.

ABORDAGEM:
A solução combina três componentes principais:
- Componente recente (b): Média das vendas nas últimas semanas de 2022
- Componente sazonal (a): Padrões históricos de janeiro com fallback hierárquico
- Componente de tendência (slope): Tendência linear baseada em semanas históricas

CARACTERÍSTICAS:
- Execução rápida (~50 segundos)
- Parâmetros otimizados através de grid search
- Seleção inteligente de pares PDV-Produto baseada em probabilidade e incidência
- Geração de visualizações para análise de performance
"""

from pathlib import Path
from time import perf_counter
import json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===================== CONFIGURAÇÕES GERAIS =====================
MAX_ROWS_SUB = 1_500_000
WEEKS_TO_FORE = [1, 2, 3, 4, 5]  # Semanas para previsão futura (Jan/2023)
WEEKS_TO_SIMULATE = list(range(1, 53))  # Semanas para simulação (todo o ano 2022)

OUT_PATH = Path("submission_best.parquet")
PLOT_PATH = Path("weekly_forecast_plot.png")
METRICS_PATH = Path("tuning_like_metrics.json")

# Janelas temporais para análise
WIN_REC_RECENT = (46, 52)  # Janela de semanas recentes para análise de padrões
JAN_WEEKS = [1, 2, 3, 4, 5]  # Semanas de janeiro para análise sazonal
DEC_WEEKS = [49, 50, 51, 52]  # Semanas de dezembro para comparação sazonal

# Configurações de ranking e seleção inteligente de pares PDV-Produto
RANKING = {
    "method": "hybrid",  # Método de ranking: "yhat" (simples) ou "hybrid" (híbrido)
    "gamma_phi": 0.40,  # Peso para probabilidade de venda (phi)
    "gamma_rec": 0.10,  # Peso para incidência recente (rec_cntpos)
    "rec_norm_quantile": 0.99,  # Quantil para normalização robusta de rec_cntpos
}

# Parâmetros otimizados da heurística (resultado do grid search)
BEST_HEURISTIC_PARAMS = {
    "WEIGHTS": {"w_rec": 0.7222222222222222, "w_jan": 0.2777777777777778, "w_tr": 0.0},
    "SHRINK": {"k_gf": 20.0, "alpha_cnt": 1.0, "beta_week": 10.0},
    "GF_CAP": (0.8, 1.2),
    "GATE": {"min_support_pair": 2, "allow_if_rec_or_jan": True},
    "CAPS": {"pair_p95_mult": 1.5},
    "TREND": {"hist_weeks": [45, 46, 47, 48], "cap_quantile": 0.95, "min_support": 4},
    "FALLBACK_ZERO": True,
}

# ===================== FUNÇÕES AUXILIARES =====================

def wmape(y, yhat, eps=1e-9):
    """
    Calcula o Weighted Mean Absolute Percentage Error (WMAPE).
    
    Args:
        y: Valores reais
        yhat: Valores preditos
        eps: Valor mínimo para evitar divisão por zero
        
    Returns:
        float: WMAPE calculado
    """
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    return np.abs(y - yhat).sum() / max(np.abs(y).sum(), eps)

def _clip(x, lo, hi):
    """
    Aplica clipping aos valores entre os limites especificados.
    
    Args:
        x: Array de valores
        lo: Limite inferior
        hi: Limite superior
        
    Returns:
        Array com valores limitados entre lo e hi
    """
    return np.minimum(np.maximum(x, lo), hi)

def normalize_weights(wd):
    """
    Normaliza os pesos para que a soma seja igual a 1.
    
    Args:
        wd: Dicionário com pesos w_rec, w_jan, w_tr
        
    Returns:
        dict: Dicionário com pesos normalizados
    """
    s = float(wd.get('w_rec', 0) + wd.get('w_jan', 0) + wd.get('w_tr', 0))
    if s <= 0: return wd
    wd = dict(wd)
    wd['w_rec'] /= s; wd['w_jan'] /= s; wd['w_tr'] /= s
    return wd

# ===================== CARGA DOS DADOS =====================

def _try_read_parquet(paths):
    """
    Tenta ler arquivos parquet de uma lista de caminhos.
    
    Args:
        paths: Lista de caminhos para tentar ler
        
    Returns:
        pd.DataFrame: Primeiro arquivo parquet encontrado
        
    Raises:
        FileNotFoundError: Se nenhum arquivo for encontrado
    """
    for p in paths:
        try:
            if Path(p).exists(): return pd.read_parquet(Path(p))
        except Exception: continue
    raise FileNotFoundError(f"Não foi possível ler nenhum dos caminhos locais: {paths}")

def load_data():
    """
    Carrega os dados de PDVs, vendas e produtos dos arquivos parquet.
    
    Returns:
        tuple: (pdvs, vendas, produtos) - DataFrames carregados
    """
    # Caminhos para os arquivos de dados
    pdvs_paths = "/Users/gabrielcarneiro/Documents/bigdata_hackathon/hackathon_2025_templates 2/part-00000-tid-2779033056155408584-f6316110-4c9a-4061-ae48-69b77c7c8c36-4-1-c000.snappy.parquet"
    vendas_paths = "/Users/gabrielcarneiro/Documents/bigdata_hackathon/hackathon_2025_templates 2/part-00000-tid-5196563791502273604-c90d3a24-52f2-4955-b4ec-fb143aae74d8-4-1-c000.snappy.parquet"
    produtos_paths = "/Users/gabrielcarneiro/Documents/bigdata_hackathon/hackathon_2025_templates 2/part-00000-tid-7173294866425216458-eae53fbf-d19e-4130-ba74-78f96b9675f1-4-1-c000.snappy.parquet"

    print("Carregando arquivos de dados...")
    
    # Carrega os dados usando pyarrow para melhor performance
    pdvs = pd.read_parquet(pdvs_paths, engine="pyarrow")
    vendas = pd.read_parquet(vendas_paths, engine="pyarrow")
    produtos = pd.read_parquet(produtos_paths, engine="pyarrow")
    
    return pdvs, vendas, produtos

# ===================== PIPELINE HEURÍSTICA =====================

def prepare_bases(pdvs: pd.DataFrame, vendas: pd.DataFrame, produtos: pd.DataFrame):
    """
    Prepara as bases de dados para análise, criando agregações semanais e grupos.
    
    LÓGICA:
    Esta função processa os dados brutos de vendas, criando:
    1. Agregações semanais por par (PDV, Produto) para 2022
    2. Dados recentes (últimas semanas de 2022) para análise de padrões
    3. Dados de janeiro para análise sazonal
    4. Grupos baseados em premise + categoria para capturar padrões similares
    
    Args:
        pdvs: DataFrame com informações dos pontos de venda
        vendas: DataFrame com transações de vendas
        produtos: DataFrame com informações dos produtos
        
    Returns:
        dict: Dicionário com bases processadas (wk22, rec, jan22)
    """
    # Processa dados de vendas
    v = vendas.copy()
    v['transaction_date'] = pd.to_datetime(v['transaction_date'], errors='coerce', dayfirst=True)
    
    # Merge com informações de PDVs e produtos
    v = (v.merge(pdvs[['pdv', 'premise', 'categoria_pdv']], left_on='internal_store_id', right_on='pdv', how='left')
          .merge(produtos[['produto', 'label', 'fabricante', 'categoria']], left_on='internal_product_id', right_on='produto', how='left'))

    # Converte para calendário ISO (semanas)
    iso = v['transaction_date'].dt.isocalendar()
    v['iso_year'] = iso['year'].astype(int)
    v['iso_week'] = iso['week'].astype(int)

    # Agrega vendas por semana para 2022
    wk22 = (v[v['iso_year'] == 2022]
            .groupby(['pdv', 'produto', 'premise', 'categoria', 'iso_week'], as_index=False)
            .agg(quantity=('quantity', 'sum')))

    # Dados recentes (últimas semanas de 2022)
    rec_mask = wk22['iso_week'].between(WIN_REC_RECENT[0], WIN_REC_RECENT[1])
    rec = wk22[rec_mask]
    if rec.empty: rec = wk22[wk22['iso_week'].between(49, 52)]

    # Cria grupos para análise de padrões similares
    wk22['grupo'] = list(zip(
        wk22['premise'].astype('object').fillna('NA_PREMISE'),
        wk22['categoria'].astype('object').fillna('NA_CATEGORIA')
    ))
    
    # Dados de janeiro para análise sazonal
    jan22 = wk22[wk22['iso_week'].isin(JAN_WEEKS)].copy()

    return {'wk22': wk22, 'rec': rec, 'jan22': jan22}


def _generate_predictions(weeks_to_process, pair_meta, g_w, jan_bases, params):
    """
    Gera previsões para as semanas especificadas usando a heurística híbrida.
    
    LÓGICA:
    Esta função implementa o núcleo da heurística, combinando três componentes:
    1. Componente recente (b): Baseado nas vendas recentes
    2. Componente sazonal (a): Baseado nos padrões históricos de janeiro
    3. Componente de tendência: Baseado na tendência linear histórica
    
    A previsão final é uma combinação ponderada desses componentes, com fallback
    hierárquico para lidar com dados ausentes.
    
    Args:
        weeks_to_process: Lista de semanas para gerar previsões
        pair_meta: Metadados dos pares PDV-Produto
        g_w: Pesos semanais por grupo
        jan_bases: Bases de dados de janeiro para fallback
        params: Parâmetros da heurística
        
    Returns:
        pd.DataFrame: Previsões geradas com colunas semana, pdv, produto, y_float
    """
    WEIGHTS = normalize_weights(params['WEIGHTS'])
    
    # Cria grid de combinações (semanas x pares)
    semanas = pd.DataFrame({'semana': weeks_to_process})
    grid = (pair_meta[['pdv', 'produto', 'rec_cntpos', 'grupo']].assign(key=1)
            .merge(semanas.assign(key=1), on='key').drop(columns='key'))

    grid_v = grid.merge(pair_meta, on=['pdv', 'produto', 'rec_cntpos', 'grupo'], how='left')
    
    # Mapeia semanas para padrões de janeiro (ciclo de 5 semanas)
    week_map_for_ws = {w: ((w - 1) % len(JAN_WEEKS)) + 1 for w in weeks_to_process}
    grid_v['semana_ws'] = grid_v['semana'].map(week_map_for_ws)
    
    # Merge com pesos semanais
    g_w_for_merge = g_w.rename(columns={'semana': 'semana_ws'})
    grid_v = grid_v.merge(g_w_for_merge, on=['grupo', 'semana_ws'], how='left')
    
    # FALLBACK HIERÁRQUICO PARA COMPONENTE SAZONAL (a_obs)
    # Tenta encontrar padrão de janeiro em ordem decrescente de especificidade
    grid_v = grid_v.merge(jan_bases['a_pair_base'].rename(columns={'semana': 'semana_ws'}), on=['pdv', 'produto', 'semana_ws'], how='left')
    grid_v = grid_v.merge(jan_bases['a_prod_base'].rename(columns={'semana': 'semana_ws'}), on=['produto', 'semana_ws'], how='left')
    grid_v = grid_v.merge(jan_bases['a_pdv_base'].rename(columns={'semana': 'semana_ws'}), on=['pdv', 'semana_ws'], how='left')
    grid_v = grid_v.merge(jan_bases['a_grp_base'].rename(columns={'semana': 'semana_ws'}), on=['grupo', 'semana_ws'], how='left')
    
    # Aplica fallback hierárquico: par -> produto -> pdv -> grupo -> 0
    a_obs = (grid_v['a_pair']
             .fillna(grid_v['a_prod'])
             .fillna(grid_v['a_pdv'])
             .fillna(grid_v['a_grp'])
             .fillna(0.0))
    
    # Preenche pesos semanais ausentes
    grid_v['w_s'] = grid_v['w_s'].fillna(1.0)
    phi_eff = grid_v['phi']
    
    # Extrai pesos normalizados
    w_rec = float(WEIGHTS['w_rec'])
    w_jan = float(WEIGHTS['w_jan'])
    w_tr = float(WEIGHTS['w_tr'])
    
    # Calcula componente sazonal (a) com mistura de observado e target
    grid_v['a_target'] = grid_v['gf'] * grid_v['b'] * grid_v['w_s']
    grid_v['a'] = phi_eff * a_obs + (1.0 - phi_eff) * grid_v['a_target']

    # Combina os três componentes da heurística
    grid_v['y_float'] = (w_rec * grid_v['b'] +           # Componente recente
                         w_jan * grid_v['a'] +            # Componente sazonal
                         w_tr * (grid_v['semana'] * grid_v['slope']))  # Componente tendência

    # Aplica restrições de não-negatividade e cap
    grid_v['y_float'] = grid_v['y_float'].clip(lower=0.0)
    cap_mask = grid_v['cap'].fillna(0.0) > 0
    grid_v.loc[cap_mask, 'y_float'] = np.minimum(grid_v.loc[cap_mask, 'y_float'], grid_v.loc[cap_mask, 'cap'])
    
    return grid_v.drop(columns=['semana_ws', 'a_pair', 'a_prod', 'a_pdv', 'a_grp'])


def evaluate_params(params, bases, jan_bases, verbose=False):
    """
    Avalia os parâmetros da heurística e gera previsões finais.
    
    LÓGICA:
    Esta é a função principal que orquestra todo o processo de previsão:
    1. Calcula fatores de crescimento (GF) e pesos semanais por grupo
    2. Aplica filtros (gating) para selecionar pares PDV-Produto relevantes
    3. Calcula metadados para cada par (componente recente, tendência, caps)
    4. Gera previsões usando a heurística híbrida
    5. Aplica ranking inteligente para seleção de submissão
    6. Avalia performance através de simulação em 2022
    
    Args:
        params: Dicionário com parâmetros da heurística
        bases: Dicionário com bases processadas (wk22, rec, jan22)
        jan_bases: Dicionário com bases de janeiro para fallback
        verbose: Se True, imprime métricas de avaliação
        
    Returns:
        dict: Resultados contendo submissão, métricas e dados para visualização
    """
    # Extrai parâmetros para facilitar acesso
    GATE = params['GATE']
    TREND = params['TREND']
    CAPS = params['CAPS']
    SHRINK = params['SHRINK']
    GF_CAP = params['GF_CAP']
    FALLBACK_ZERO = bool(params['FALLBACK_ZERO'])
    
    base22 = bases['wk22']
    rec_l = bases['rec']
    jan22_l = bases['jan22']

    # ===================== 1. CÁLCULOS BASE (GF, w_s) =====================
    # Calcula fatores de crescimento sazonal por grupo (dezembro -> janeiro)
    dec22_l = base22[base22['iso_week'].isin(DEC_WEEKS)]
    g_dec = dec22_l.groupby('grupo', as_index=False)['quantity'].sum().rename(columns={'quantity': 'q_dec'})
    g_jan = jan22_l.groupby('grupo', as_index=False)['quantity'].sum().rename(columns={'quantity': 'q_jan'})
    g_base = pd.merge(g_dec, g_jan, on='grupo', how='outer').fillna(0.0)
    alpha = float(SHRINK['alpha_cnt']); k_gf = float(SHRINK['k_gf'])
    g_base['gf_raw'] = (g_base['q_jan'] + alpha) / (g_base['q_dec'] + alpha)
    m = g_base['q_dec'].clip(lower=0.0)
    g_base['gf_shrunk'] = (m / (m + k_gf)) * g_base['gf_raw'] + (k_gf / (m + k_gf)) * 1.0
    g_base['gf'] = _clip(g_base['gf_shrunk'], GF_CAP[0], GF_CAP[1])
    gf_df = g_base[['grupo', 'gf']]
    
    g_jan_week = jan22_l.groupby(['grupo', 'iso_week'], as_index=False)['quantity'].sum()
    tot_j = g_jan_week.groupby('grupo')['quantity'].sum().rename('q_j_total')
    g_jw = g_jan_week.merge(tot_j, on='grupo', how='left')
    g_jw['w_raw'] = g_jw['quantity'] / g_jw['q_j_total'].replace(0, np.nan)
    beta = float(SHRINK['beta_week']); n = g_jw['q_j_total']
    g_jw['w'] = (n / (n + beta)) * g_jw['w_raw'].fillna(0) + (beta / (n + beta)) * (1.0 / len(JAN_WEEKS))
    g_w = g_jw.rename(columns={'iso_week': 'semana'})[['grupo', 'semana', 'w']]
    g_w['w_s'] = g_w['w'] * len(JAN_WEEKS)

    # ===================== 2. GATING DE PARES =====================
    # Seleciona pares PDV-Produto relevantes baseado em critérios de suporte
    rec_pair_sum = rec_l.groupby(['pdv', 'produto'])['quantity'].sum()
    rec_pair_cntpos = rec_l[rec_l['quantity'] > 0].groupby(['pdv', 'produto']).size()
    jan_pair_sum = jan22_l.groupby(['pdv', 'produto'])['quantity'].sum()
    
    pairs_all = pd.DataFrame(index=rec_l.set_index(['pdv', 'produto']).index.unique()).reset_index()
    pairs_all = pairs_all.merge(rec_pair_sum.rename('rec_sum'), on=['pdv', 'produto'], how='left')
    pairs_all = pairs_all.merge(rec_pair_cntpos.rename('rec_cntpos'), on=['pdv', 'produto'], how='left')
    pairs_all = pairs_all.merge(jan_pair_sum.rename('jan_sum'), on=['pdv', 'produto'], how='left').fillna(0)
    gate_mask = (pairs_all['rec_sum'] > 0) | (pairs_all['jan_sum'] > 0) | (pairs_all['rec_cntpos'] >= GATE['min_support_pair'])
    pairs_all = pairs_all[gate_mask]

    # ===================== 3. METADADOS E ATRIBUTOS POR PAR =====================
    pair_group = base22.drop_duplicates(['pdv', 'produto'])[['pdv', 'produto', 'grupo']]
    pair_meta = pairs_all.merge(pair_group, on=['pdv', 'produto'], how='left')

    # FALLBACK HIERÁRQUICO PARA COMPONENTE RECENTE (b)
    # Calcula médias recentes em ordem decrescente de especificidade
    mean_recent_pair = rec_l.groupby(['pdv', 'produto'])['quantity'].mean().rename('b_pair')
    mean_recent_prod = rec_l.groupby('produto')['quantity'].mean().rename('b_prod')
    mean_recent_pdv  = rec_l.groupby('pdv')['quantity'].mean().rename('b_pdv')
    fill_b = 0.0 if FALLBACK_ZERO else rec_l['quantity'].mean()

    pair_meta = pair_meta.merge(mean_recent_pair, on=['pdv', 'produto'], how='left')
    pair_meta = pair_meta.merge(mean_recent_prod, on='produto', how='left')
    pair_meta = pair_meta.merge(mean_recent_pdv, on='pdv', how='left')
    pair_meta['b'] = pair_meta['b_pair'].fillna(pair_meta['b_prod']).fillna(pair_meta['b_pdv']).fillna(fill_b)
    pair_meta = pair_meta.drop(columns=['b_pair', 'b_prod', 'b_pdv'])
    # Calcula tendência linear baseada em semanas históricas
    
    hist = base22[base22['iso_week'].isin(TREND['hist_weeks'])]
    slopes = hist.groupby(['pdv', 'produto']).apply(
        lambda g: np.polyfit(g['iso_week'], g['quantity'], 1)[0] if len(g) >= TREND['min_support'] else 0.0
    ).rename('slope')
    s_cap = slopes.abs().quantile(TREND['cap_quantile']) if not slopes.empty else 0.0
    slopes = slopes.clip(-s_cap, s_cap)
    pair_meta = pair_meta.merge(slopes, on=['pdv', 'produto'], how='left').fillna({'slope': 0.0})

    # Calcula caps (limites superiores) baseados no percentil 95
    p95_pair = base22.groupby(['pdv', 'produto'])['quantity'].quantile(0.95).rename('cap')
    pair_meta = pair_meta.merge(p95_pair * CAPS['pair_p95_mult'], on=['pdv', 'produto'], how='left').fillna({'cap': 0.0})
    
    # Adiciona fatores de crescimento e probabilidade de venda
    pair_meta = pair_meta.merge(gf_df, on='grupo', how='left').fillna({'gf': 1.0})
    sup_jan = jan22_l[jan22_l['quantity'] > 0].groupby(['pdv', 'produto']).size().rename('sup_jan')
    pair_meta = pair_meta.merge(sup_jan, on=['pdv', 'produto'], how='left').fillna({'sup_jan': 0})
    pair_meta['phi'] = pair_meta['sup_jan'] / (pair_meta['sup_jan'] + 5.0)

    # ===================== 4. GERAÇÃO DAS PREVISÕES =====================
    preds_futuro_df = _generate_predictions(WEEKS_TO_FORE, pair_meta, g_w, jan_bases, params)
    
    # Filtra candidatos com previsão positiva
    cands = preds_futuro_df[['semana', 'pdv', 'produto', 'y_float', 'phi', 'rec_cntpos']]
    cands = cands[cands['y_float'] > 0]
    
    # Aplica ranking inteligente para seleção de submissão
    if RANKING['method'] == 'hybrid':
        # Ranking híbrido: combina previsão, probabilidade e incidência recente
        rec_norm = max(1.0, cands['rec_cntpos'].quantile(RANKING['rec_norm_quantile']) or 1.0)
        score = cands['y_float'] * (1.0 + RANKING['gamma_phi'] * cands['phi']) * (1.0 + RANKING['gamma_rec'] * (cands['rec_cntpos'] / rec_norm))
        cands['priority'] = score
        cands = cands.sort_values(['priority', 'y_float'], ascending=False)
    else:
        # Ranking simples: apenas por previsão
        cands = cands.sort_values('y_float', ascending=False)
    
    # Gera submissão final
    submission = cands.head(MAX_ROWS_SUB).copy()
    submission['quantidade'] = np.rint(submission['y_float']).astype('int64')
    submission = submission[['semana', 'pdv', 'produto', 'quantidade']]
    
    # ===================== 5. SIMULAÇÃO E AVALIAÇÃO =====================
    # Simula previsões para todo 2022 para avaliação
    preds_sim_df = _generate_predictions(WEEKS_TO_SIMULATE, pair_meta, g_w, jan_bases, params)
    pred_2022 = preds_sim_df[['semana', 'pdv', 'produto', 'y_float']].rename(columns={'semana': 'iso_week', 'y_float': 'yhat'})
    pred_2022['yhat'] = np.rint(pred_2022['yhat']).astype('int64')

    # Calcula WMAPE para avaliação
    eval_2022 = base22[['iso_week', 'pdv', 'produto', 'quantity']]
    eval_merged = eval_2022.merge(pred_2022, on=['iso_week', 'pdv', 'produto'], how='left').fillna({'yhat': 0.0})
    wmape_full = wmape(eval_merged['quantity'], eval_merged['yhat'])

    if verbose:
        print(f"WMAPE (simulação 2022): {wmape_full:.2%} | Linhas submissão: {len(submission):,}")

    # Prepara dados para visualização
    weekly_real_2022 = base22.groupby('iso_week')['quantity'].sum().reindex(range(1, 53), fill_value=0.0)
    weekly_pred_2022 = pred_2022.groupby('iso_week')['yhat'].sum().reindex(range(1, 53), fill_value=0.0)
    weekly_pred_jan_future = submission.groupby('semana')['quantidade'].sum().reindex(range(1, 6), fill_value=0.0)

    return {
        'submission': submission, 'wmape_full_year': float(wmape_full),
        'weekly_real_2022': weekly_real_2022, 'weekly_pred_2022': weekly_pred_2022,
        'weekly_pred_jan_future': weekly_pred_jan_future
    }

def plot_weekly_series(weekly_real_2022, weekly_pred_2022, weekly_pred_jan_future, savepath):
    """
    Gera gráfico comparativo das vendas semanais reais vs. previsões.
    
    Args:
        weekly_real_2022: Series com vendas reais de 2022 por semana
        weekly_pred_2022: Series com previsões simuladas de 2022 por semana
        weekly_pred_jan_future: Series com previsões para janeiro de 2023
        savepath: Caminho para salvar o gráfico
    """
    plt.figure(figsize=(15, 6))
    
    # Vendas reais de 2022
    plt.plot(weekly_real_2022.index, weekly_real_2022.values, 
             label='Real 2022 (semanal)', color='royalblue', linewidth=2)
    
    # Simulação da heurística para 2022
    plt.plot(weekly_pred_2022.index, weekly_pred_2022.values, 
             marker='o', linestyle='-', markersize=4, 
             label='Predito pela heurística (simulação 2022)', color='darkorange')
    
    # Previsões futuras para janeiro de 2023
    future_weeks_x = np.array(weekly_pred_jan_future.index) + 52
    plt.plot(future_weeks_x, weekly_pred_jan_future.values, 
             linestyle='--', marker='s', 
             label='Previsão Jan/2023 (semanas 53-57)', color='green')
    
    plt.xlabel('Semana ISO')
    plt.ylabel('Quantidade total')
    plt.title('Vendas Semanais: Real 2022 vs. Simulação Heurística e Previsão Futura')
    plt.grid(True, which='both', linestyle=':')
    plt.legend()
    plt.tight_layout()
    plt.savefig(savepath, dpi=120)
    plt.close()

if __name__ == '__main__':
    """
    Execução principal do modelo heurístico.
    
    FLUXO DE EXECUÇÃO:
    1. Carrega dados de PDVs, vendas e produtos
    2. Prepara bases com agregações semanais e grupos
    3. Executa heurística com parâmetros otimizados
    4. Gera arquivo de submissão
    5. Salva métricas e visualizações
    """
    print("Iniciando execução do modelo heurístico híbrido...")
    t_start = perf_counter()
    
    try:
        # ===================== 1. CARGA DOS DADOS =====================
        print("1. Carregando dados...")
        pdvs, vendas, produtos = load_data()
        print(f"   Dados carregados em {perf_counter() - t_start:.1f}s")

        # ===================== 2. PREPARAÇÃO DAS BASES =====================
        print("2. Preparando bases...")
        t1 = perf_counter()
        bases = prepare_bases(pdvs, vendas, produtos)
        
        # Pré-calcula bases de janeiro para fallback hierárquico
        jan22_l = bases['jan22']
        jan_bases = {
            'a_pair_base': jan22_l.rename(columns={'iso_week':'semana','quantity':'a_pair'})[['pdv','produto','semana','a_pair']],
            'a_prod_base': jan22_l.groupby(['produto','iso_week'])['quantity'].mean().reset_index().rename(columns={'iso_week':'semana','quantity':'a_prod'}),
            'a_pdv_base':  jan22_l.groupby(['pdv','iso_week'])['quantity'].mean().reset_index().rename(columns={'iso_week':'semana','quantity':'a_pdv'}),
            'a_grp_base':  jan22_l.groupby(['grupo','iso_week'])['quantity'].mean().reset_index().rename(columns={'iso_week':'semana','quantity':'a_grp'})
        }
        print(f"   Bases preparadas em {perf_counter() - t1:.1f}s")

        # ===================== 3. EXECUÇÃO DA HEURÍSTICA =====================
        print("3. Executando heurística com parâmetros otimizados...")
        t2 = perf_counter()
        results = evaluate_params(BEST_HEURISTIC_PARAMS, bases, jan_bases, verbose=True)
        print(f"   Heurística executada em {perf_counter() - t2:.1f}s")

        # ===================== 4. GERAÇÃO DE SAÍDAS =====================
        print(f"4. Salvando submissão em {OUT_PATH}...")
        results['submission'].to_parquet(OUT_PATH, index=False, engine='pyarrow')

        print(f"5. Salvando métricas em {METRICS_PATH}...")
        metrics_data = {'wmape_full_2022': results['wmape_full_year']}
        with open(METRICS_PATH, 'w') as f: 
            json.dump(metrics_data, f, indent=4)

        print(f"6. Gerando visualização em {PLOT_PATH}...")
        plot_weekly_series(
            results['weekly_real_2022'], 
            results['weekly_pred_2022'], 
            results['weekly_pred_jan_future'], 
            PLOT_PATH
        )
        
        print(f"\nExecução concluída com sucesso em {perf_counter() - t_start:.1f} segundos.")
        print(f"WMAPE (simulação 2022): {results['wmape_full_year']:.2%}")
        print(f"Arquivos gerados:")
        print(f"   - Submissão: {OUT_PATH}")
        print(f"   - Gráfico: {PLOT_PATH}")
        print(f"   - Métricas: {METRICS_PATH}")

    except FileNotFoundError as e:
        print(f"\nERRO: Arquivo de dados não encontrado.")
        print(f"   Certifique-se de que os arquivos parquet estão no caminho especificado.")
        print(f"   Detalhe: {e}")
    except Exception as e:
        import traceback
        print(f"\nERRO: Ocorreu um erro inesperado durante a execução: {e}")
        traceback.print_exc()