# -*- coding: utf-8 -*-
"""
Sistema de Fine-tuning Avançado para Modelo Heurístico Híbrido - Hackathon BD Tech

OBJETIVO:
Este script implementa um sistema de fine-tuning coordenado para otimizar hiperparâmetros
de alto impacto da heurística híbrida, mantendo os parâmetros já otimizados e focando
apenas nos parâmetros que podem gerar melhorias significativas na performance.

ESTRATÉGIA DE OTIMIZAÇÃO:
- Busca coordenada gananciosa (coordinate descent) com 2 passadas
- Mantém fixos os parâmetros já otimizados (WEIGHTS, GATE, TREND.hist_weeks, etc.)
- Otimiza apenas 8 hiperparâmetros de alto impacto:
  * SHRINK.beta_week: Suavização do peso semanal de janeiro
  * SHRINK.k_gf: Shrinkage do fator de crescimento por grupo
  * GF_CAP: Limites para fatores de crescimento
  * CAPS.pair_p95_mult: Multiplicador do cap por par PDV-Produto
  * TREND.cap_quantile: Quantil para corte de tendências
  * RANKING.gamma_phi: Peso da probabilidade de venda
  * RANKING.gamma_rec: Peso da incidência recente

CARACTERÍSTICAS:
- Execução otimizada com cache de dados
- Barras de progresso para acompanhamento
- Refinamento local nos 2 parâmetros mais impactantes
- Relatório detalhado de ganhos e histórico de otimização

SAÍDAS GERADAS:
- submission_tuned.parquet: Arquivo de submissão otimizado
- tuning_report.json: Relatório detalhado com métricas e parâmetros
- weekly_forecast_plot_tuned.png: Visualização das previsões otimizadas

"""

from __future__ import annotations
from pathlib import Path
import json
import copy
import importlib.util
from time import perf_counter

# ===================== IMPORTAÇÕES E CONFIGURAÇÕES =====================

# tqdm (opcional). Se não estiver instalado, cai em no-op
try:
    from tqdm import tqdm
except Exception:  # fallback sem barra de progresso
    def tqdm(x, *a, **k):
        return x

# Importação robusta do módulo v2_heuristic_model.py
V2_PATH = Path(__file__).with_name('v2_heuristic_model.py')
if not V2_PATH.exists():
    raise FileNotFoundError("v2_heuristic_model.py não encontrado na mesma pasta. Coloque este arquivo ao lado do v2_heuristic_model.py.")

spec = importlib.util.spec_from_file_location("v2", str(V2_PATH))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)  # type: ignore

# ===================== FUNÇÕES AUXILIARES =====================

def _safe_eval(params: dict) -> tuple[float, dict]:
    """
    Avalia parâmetros da heurística de forma segura com cache de dados.
    
    LÓGICA:
    Esta função implementa cache inteligente para evitar recarregar dados
    a cada avaliação durante o processo de fine-tuning. Os dados são
    carregados apenas uma vez e reutilizados em todas as avaliações.
    
    Args:
        params: Dicionário com parâmetros da heurística para avaliar
        
    Returns:
        tuple: (wmape_full, result_dict) - WMAPE e resultados da avaliação
    """
    # Cache global para evitar recarregar dados a cada avaliação
    global _CACHED
    if _CACHED is None:
        # Carrega dados apenas na primeira avaliação
        pdvs, vendas, produtos = v2.load_data()
        bases = v2.prepare_bases(pdvs, vendas, produtos)
        jan22_l = bases['jan22']
        
        # Pré-calcula bases de janeiro para fallback hierárquico
        jan_bases = {
            'a_pair_base': jan22_l.rename(columns={'iso_week':'semana','quantity':'a_pair'})[['pdv','produto','semana','a_pair']],
            'a_prod_base': jan22_l.groupby(['produto','iso_week'])['quantity'].mean().reset_index().rename(columns={'iso_week':'semana','quantity':'a_prod'}),
            'a_pdv_base':  jan22_l.groupby(['pdv','iso_week'])['quantity'].mean().reset_index().rename(columns={'iso_week':'semana','quantity':'a_pdv'}),
            'a_grp_base':  jan22_l.groupby(['grupo','iso_week'])['quantity'].mean().reset_index().rename(columns={'iso_week':'semana','quantity':'a_grp'}),
        }
        _CACHED = (bases, jan_bases)
    else:
        # Reutiliza dados já carregados
        bases, jan_bases = _CACHED

    # Avalia parâmetros e retorna WMAPE e resultados
    res = v2.evaluate_params(params, bases, jan_bases, verbose=False)
    return float(res['wmape_full_year']), res


def _coord_descent(start_params: dict, rank_cfg: dict, cand_sets: dict, max_passes: int = 2, tol_gain: float = 1e-4):
    """
    Implementa busca coordenada (coordinate descent) para otimização de hiperparâmetros.
    
    LÓGICA:
    Esta função implementa o algoritmo de busca coordenada, que otimiza um parâmetro
    por vez mantendo os demais fixos. Para cada parâmetro, testa todos os candidatos
    e seleciona o melhor valor. O processo é repetido por múltiplas passadas até
    convergência ou limite de iterações.
    
    ESTRATÉGIA:
    1. Para cada passada, itera sobre todos os parâmetros
    2. Para cada parâmetro, testa todos os valores candidatos
    3. Seleciona o valor que minimiza o WMAPE
    4. Atualiza o parâmetro com o melhor valor
    5. Repete até convergência ou limite de passadas
    
    Args:
        start_params: Parâmetros iniciais da heurística
        rank_cfg: Configuração de ranking inicial
        cand_sets: Dicionário com candidatos para cada parâmetro
        max_passes: Número máximo de passadas
        tol_gain: Tolerância mínima de ganho para continuar
        
    Returns:
        tuple: (best_params, best_ranking, best_score, history)
    """
    import copy as _copy

    # Inicializa com parâmetros de partida
    best_p = _copy.deepcopy(start_params)
    best_r = _copy.deepcopy(rank_cfg)

    # Injeta configuração de ranking no módulo v2
    v2.RANKING.update(best_r)
    best_score, _ = _safe_eval(best_p)
    history = [{"pass": 0, "param": None, "value": None, "wmape": best_score}]

    # Executa passadas de otimização
    for ps in range(1, max_passes + 1):
        improved_this_pass = False
        param_iter = tqdm(list(cand_sets.items()), desc=f"Passo {ps} • parâmetros", unit="param")
        
        for name, candidates in param_iter:
            cur_val = _get_value(best_p, best_r, name)
            tried = []
            local_best_score = best_score
            local_best_val = cur_val

            # Testa todos os candidatos para o parâmetro atual
            val_iter = tqdm(list(candidates), desc=f"{name}", unit="val", leave=False)
            for val in val_iter:
                if val == cur_val:
                    continue
                    
                # Aplica valor e avalia
                _set_value(best_p, best_r, name, val)
                v2.RANKING.update(best_r)
                score, _ = _safe_eval(best_p)
                tried.append((val, score))

                # Atualiza barra de progresso interna
                try:
                    val_iter.set_postfix(wmape=f"{score:.4f}", best=f"{local_best_score:.4f}")
                except Exception:
                    pass

                # Atualiza melhor valor local se houver melhoria
                if score + tol_gain < local_best_score:  # menor WMAPE = melhor
                    local_best_score = score
                    local_best_val = val

            # Fixa melhor valor para o parâmetro
            _set_value(best_p, best_r, name, local_best_val)
            v2.RANKING.update(best_r)
            history.append({"pass": ps, "param": name, "value": local_best_val, "wmape": local_best_score, "tried": tried})

            # Atualiza melhor score global se houver melhoria
            if local_best_score + tol_gain < best_score:
                best_score = local_best_score
                improved_this_pass = True

            # Atualiza barra de progresso externa
            try:
                param_iter.set_postfix(best_global=f"{best_score:.4f}")
            except Exception:
                pass

        # Para se não houve melhoria nesta passada
        if not improved_this_pass:
            break

    return best_p, best_r, best_score, history


def _get_value(p: dict, r: dict, name: str):
    """
    Obtém valor atual de um parâmetro específico.
    
    Args:
        p: Dicionário de parâmetros da heurística
        r: Dicionário de configuração de ranking
        name: Nome do parâmetro (formato 'CATEGORIA.parametro')
        
    Returns:
        Valor atual do parâmetro
        
    Raises:
        KeyError: Se o parâmetro não for reconhecido
    """
    if name == 'SHRINK.beta_week':
        return p['SHRINK']['beta_week']
    if name == 'SHRINK.k_gf':
        return p['SHRINK']['k_gf']
    if name == 'GF_CAP.low':
        return p['GF_CAP'][0]
    if name == 'GF_CAP.high':
        return p['GF_CAP'][1]
    if name == 'CAPS.pair_p95_mult':
        return p['CAPS']['pair_p95_mult']
    if name == 'TREND.cap_quantile':
        return p['TREND']['cap_quantile']
    if name == 'RANKING.gamma_phi':
        return r['gamma_phi']
    if name == 'RANKING.gamma_rec':
        return r['gamma_rec']
    raise KeyError(name)


def _set_value(p: dict, r: dict, name: str, val):
    """
    Define valor de um parâmetro específico.
    
    Args:
        p: Dicionário de parâmetros da heurística
        r: Dicionário de configuração de ranking
        name: Nome do parâmetro (formato 'CATEGORIA.parametro')
        val: Novo valor para o parâmetro
        
    Raises:
        KeyError: Se o parâmetro não for reconhecido
    """
    if name == 'SHRINK.beta_week':
        p['SHRINK']['beta_week'] = float(val)
        return
    if name == 'SHRINK.k_gf':
        p['SHRINK']['k_gf'] = float(val)
        return
    if name == 'GF_CAP.low':
        p['GF_CAP'] = (float(val), float(p['GF_CAP'][1]))
        return
    if name == 'GF_CAP.high':
        p['GF_CAP'] = (float(p['GF_CAP'][0]), float(val))
        return
    if name == 'CAPS.pair_p95_mult':
        p['CAPS']['pair_p95_mult'] = float(val)
        return
    if name == 'TREND.cap_quantile':
        p['TREND']['cap_quantile'] = float(val)
        return
    if name == 'RANKING.gamma_phi':
        r['gamma_phi'] = float(val)
        return
    if name == 'RANKING.gamma_rec':
        r['gamma_rec'] = float(val)
        return
    raise KeyError(name)


# ===================== REFINAMENTO LOCAL =====================

def _param_gains_from_history(history):
    """
    Calcula o melhor ganho por parâmetro a partir do histórico de otimização.
    
    Args:
        history: Lista com histórico de avaliações da primeira passada
        
    Returns:
        dict: Dicionário com ganhos por parâmetro
    """
    if not history:
        return {}
    gains = {}
    prev = history[0].get('wmape')
    for e in history[1:]:
        if e.get('param') is None:
            prev = e.get('wmape', prev)
            continue
        cur = e.get('wmape', prev)
        g = (prev - cur) if (prev is not None and cur is not None) else 0.0
        p = e['param']
        gains[p] = max(gains.get(p, 0.0), g)
        prev = cur
    return gains


def _pick_top2(history):
    """
    Seleciona os 2 parâmetros com maior ganho de performance.
    
    Args:
        history: Histórico de avaliações da primeira passada
        
    Returns:
        list: Lista com os 2 parâmetros mais impactantes
    """
    gains = _param_gains_from_history(history)
    if not gains:
        return []
    top = sorted(gains.items(), key=lambda x: x[1], reverse=True)
    return [t[0] for t in top[:2]]


def _refined_candidates(name, cur_val, low=None, high=None):
    """
    Gera grade fina de candidatos ao redor do melhor valor atual.
    
    LÓGICA:
    Esta função cria uma grade refinada de valores candidatos centrada no
    melhor valor encontrado na primeira passada. A grade é adaptada para cada
    tipo de parâmetro, considerando suas características específicas e limites
    de validade.
    
    Args:
        name: Nome do parâmetro
        cur_val: Valor atual (melhor encontrado)
        low: Limite inferior (não usado atualmente)
        high: Limite superior (não usado atualmente)
        
    Returns:
        list: Lista de valores candidatos refinados
        
    Raises:
        KeyError: Se o parâmetro não for reconhecido
    """
    if name == 'SHRINK.beta_week':
        # Para beta_week: variações inteiras ao redor do valor base
        base = int(round(cur_val))
        vals = sorted(set([max(1, base+d) for d in (-10,-5,-2,-1,0,1,2,5,10)]))
        return vals
        
    if name == 'SHRINK.k_gf':
        # Para k_gf: variações multiplicativas (mais sensível)
        base = float(cur_val)
        vals = [base/2, base/1.5, base/1.25, base, base*1.25, base*1.5, base*2]
        return sorted(set(round(v, 2) for v in vals if v > 0))
        
    if name == 'GF_CAP.low':
        # Para GF_CAP.low: variações pequenas com limite inferior
        base = float(cur_val)
        vals = [base-0.10, base-0.05, base-0.02, base, base+0.02, base+0.05]
        vals = [v for v in vals if 0.6 <= v <= 1.3]
        return sorted(set(round(v, 3) for v in vals))
        
    if name == 'GF_CAP.high':
        # Para GF_CAP.high: variações pequenas com limite superior
        base = float(cur_val)
        vals = [base-0.10, base-0.05, base-0.02, base, base+0.02, base+0.05, base+0.10]
        vals = [v for v in vals if 0.9 <= v <= 1.4]
        return sorted(set(round(v, 3) for v in vals))
        
    if name == 'CAPS.pair_p95_mult':
        # Para pair_p95_mult: combinação de variações e valores fixos
        base = float(cur_val)
        cand = [0.9*base, base, 1.1*base, 1.25, 1.5, 1.75, 2.0]
        vals = [max(1.0, v) for v in cand]
        return sorted(set(round(v, 3) for v in vals))
        
    if name == 'TREND.cap_quantile':
        # Para cap_quantile: variações pequenas com limites de quantil
        base = float(cur_val)
        vals = [base-0.05, base-0.02, base, base+0.02, base+0.05]
        vals = [min(max(v, 0.80), 0.995) for v in vals]
        return sorted(set(round(v, 3) for v in vals))
        
    if name == 'RANKING.gamma_phi':
        # Para gamma_phi: variações com limite [0,1]
        base = float(cur_val)
        vals = [base-0.2, base-0.1, base-0.05, base, base+0.05, base+0.1, base+0.2]
        vals = [min(max(v, 0.0), 1.0) for v in vals]
        return sorted(set(round(v, 3) for v in vals))
        
    if name == 'RANKING.gamma_rec':
        # Para gamma_rec: variações menores com limite [0,1]
        base = float(cur_val)
        vals = [base-0.1, base-0.05, base, base+0.05, base+0.1]
        vals = [min(max(v, 0.0), 1.0) for v in vals]
        return sorted(set(round(v, 3) for v in vals))
        
    raise KeyError(name)

# ===================== EXECUÇÃO PRINCIPAL =====================

_CACHED = None  # Cache global para (bases, jan_bases)

if __name__ == '__main__':
    """
    Execução principal do sistema de fine-tuning.
    
    FLUXO DE EXECUÇÃO:
    1. Carrega dados e prepara bases (apenas uma vez)
    2. Executa busca coordenada com candidatos iniciais
    3. Identifica 2 parâmetros mais impactantes
    4. Executa refinamento local nos parâmetros selecionados
    5. Gera arquivos de saída e relatório detalhado
    """
    t0 = perf_counter()
    print("Iniciando sistema de fine-tuning avançado...")
    print("(Carregando dados e preparando bases na primeira avaliação)")

    # ===================== 1. CONFIGURAÇÃO DE CANDIDATOS =====================
    # Conjunto inicial de candidatos para cada parâmetro (foco em alto impacto)
    candidates = {
        'SHRINK.beta_week':   [5, 10, 15, 25],      # Suavização do peso semanal
        'SHRINK.k_gf':        [10.0, 20.0, 40.0],   # Shrinkage do fator de crescimento
        'GF_CAP.low':         [0.75, 0.80, 0.85],   # Limite inferior do fator de crescimento
        'GF_CAP.high':        [1.15, 1.20, 1.25],   # Limite superior do fator de crescimento
        'CAPS.pair_p95_mult': [1.2, 1.5, 2.0],      # Multiplicador do cap por par
        'TREND.cap_quantile': [0.90, 0.95, 0.98],   # Quantil para corte de tendências
        'RANKING.gamma_phi':  [0.30, 0.40, 0.60],   # Peso da probabilidade de venda
        'RANKING.gamma_rec':  [0.05, 0.10, 0.20],   # Peso da incidência recente
    }

    # ===================== 2. BUSCA COORDENADA INICIAL =====================
    print("\nExecutando busca coordenada inicial...")
    best_params, best_rank, best_score, history = _coord_descent(
        start_params=v2.BEST_HEURISTIC_PARAMS,
        rank_cfg=v2.RANKING,
        cand_sets=candidates,
        max_passes=2,
        tol_gain=1e-4,
    )

    # ===================== 3. REFINAMENTO LOCAL =====================
    print("\nIdentificando parâmetros mais impactantes...")
    top2 = _pick_top2(history)
    if top2:
        print(f"Parâmetros selecionados para refinamento: {top2}")
        cand2 = {}
        for name in top2:
            cur = _get_value(best_params, best_rank, name)
            cand2[name] = _refined_candidates(name, cur)
            
        print("Executando refinamento local...")
        best_params2, best_rank2, best_score2, history2 = _coord_descent(
            start_params=best_params,
            rank_cfg=best_rank,
            cand_sets=cand2,
            max_passes=1,
            tol_gain=1e-4,
        )
        
        # Atualiza se houver melhoria significativa
        if best_score2 + 1e-4 < best_score:
            best_params, best_rank, best_score = best_params2, best_rank2, best_score2
            history.extend(history2)
            print(f"Refinamento local melhorou WMAPE para: {best_score:.4f}")

    # ===================== 4. AVALIAÇÃO FINAL E GERAÇÃO DE SAÍDAS =====================
    print(f"\nMelhor WMAPE 2022 encontrado: {best_score:.4f}")
    wmapebest, res = _safe_eval(best_params)

    # Define caminhos de saída
    out_sub = Path('submission_tuned.parquet')
    out_plot = Path('weekly_forecast_plot_tuned.png')
    out_json = Path('tuning_report.json')

    # Gera arquivo de submissão otimizado
    print(f"Salvando submissão otimizada em {out_sub}...")
    res['submission'].to_parquet(out_sub, index=False, engine='pyarrow')

    # Gera visualização com a função do v2
    print(f"Gerando visualização em {out_plot}...")
    v2.plot_weekly_series(
        res['weekly_real_2022'], 
        res['weekly_pred_2022'], 
        res['weekly_pred_jan_future'], 
        out_plot
    )

    # ===================== 5. RELATÓRIO DETALHADO =====================
    print(f"Gerando relatório detalhado em {out_json}...")
    base_score, _ = _safe_eval(v2.BEST_HEURISTIC_PARAMS)
    report = {
        'base_wmape_2022': base_score,
        'best_wmape_2022': best_score,
        'absolute_gain': base_score - best_score,
        'relative_gain_%': 100.0 * (base_score - best_score) / base_score if base_score > 0 else 0.0,
        'chosen_params': best_params,
        'chosen_ranking': best_rank,
        'history': history,
        'notes': 'WEIGHTS, GATE, TREND.hist_weeks/min_support e FALLBACK_ZERO foram mantidos fixos.'
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # ===================== 6. RESUMO FINAL =====================
    print(f"\nFine-tuning concluído em {perf_counter() - t0:.1f} segundos")
    print(f"WMAPE base: {base_score:.4f}")
    print(f"WMAPE otimizado: {best_score:.4f}")
    print(f"Ganho absoluto: {base_score - best_score:.4f}")
    print(f"Ganho relativo: {100.0 * (base_score - best_score) / base_score:.2f}%")
    print(f"\nArquivos gerados:")
    print(f"  - Submissão: {out_sub.resolve()}")
    print(f"  - Visualização: {out_plot.resolve()}")
    print(f"  - Relatório: {out_json.resolve()}")
