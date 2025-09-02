"""
Improved InternLM2 Scaling Law Model Configurations
Better parameter matching and scaling law compliance
"""

import math
import json
from typing import Dict, List, Any, Tuple

# Vocabulary size - kept constant across all models
VOCAB_SIZE = 92544

def calculate_transformer_params(d_model: int, n_layer: int, n_head: int) -> int:
    """
    Calculate transformer parameters (excluding embedding and lm_head)
    
    Components:
    - Attention: 4 * d_model^2 per layer (Q, K, V, O projections)
    - FFN: 8 * d_model^2 per layer (up and down projections, 4x expansion)
    - LayerNorm: 2 * d_model per layer (attention + ffn layer norms)
    """
    # Parameters per layer
    attention_params = 4 * d_model * d_model  # Q, K, V, O
    ffn_params = 8 * d_model * d_model       # up_proj + down_proj (4x intermediate)
    layernorm_params = 2 * d_model           # 2 layer norms per layer
    
    params_per_layer = attention_params + ffn_params + layernorm_params
    
    # Total transformer parameters
    transformer_params = n_layer * params_per_layer
    
    # Final layer norm
    final_layernorm = d_model
    
    return transformer_params + final_layernorm

def solve_for_config(target_params: int, max_error: float = 0.05) -> Dict[str, Any]:
    """
    Solve for optimal d_model and n_layer to match target parameters
    Uses mathematical approach based on parameter formula
    """
    best_config = None
    best_error = float('inf')
    
    # Based on scaling law research, determine reasonable ranges
    if target_params < 1e4:
        d_model_candidates = [32, 64, 96, 128]
        max_layers = 6
    elif target_params < 1e5:
        d_model_candidates = [64, 96, 128, 160, 192]
        max_layers = 8
    elif target_params < 1e6:
        d_model_candidates = [96, 128, 160, 192, 224, 256]
        max_layers = 12
    elif target_params < 1e7:
        d_model_candidates = [128, 192, 256, 320, 384]
        max_layers = 16
    elif target_params < 1e8:
        d_model_candidates = [256, 320, 384, 448, 512, 576]
        max_layers = 24
    else:
        d_model_candidates = [512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536]
        max_layers = 48
    
    for d_model in d_model_candidates:
        # Calculate n_head (keep d_head around 64)
        n_head = max(1, d_model // 64)
        if d_model % n_head != 0:
            continue
            
        # Solve for n_layer given d_model
        # transformer_params ≈ n_layer * (12 * d_model^2 + 2 * d_model)
        # n_layer ≈ target_params / (12 * d_model^2 + 2 * d_model)
        
        params_per_layer = 12 * d_model * d_model + 2 * d_model
        estimated_n_layer = target_params / params_per_layer
        
        # Try nearby integer values
        for n_layer in [max(1, int(estimated_n_layer)), 
                       max(1, int(estimated_n_layer) + 1),
                       max(1, int(estimated_n_layer) - 1)]:
            if n_layer > max_layers:
                continue
                
            actual_params = calculate_transformer_params(d_model, n_layer, n_head)
            error = abs(actual_params - target_params) / target_params
            
            if error < best_error and error <= max_error:
                best_error = error
                best_config = {
                    'd_model': d_model,
                    'n_layer': n_layer,
                    'n_head': n_head,
                    'actual_params': actual_params,
                    'error': error
                }
    
    # If no good match found within error tolerance, return best match
    if best_config is None:
        best_error = float('inf')
        for d_model in d_model_candidates:
            n_head = max(1, d_model // 64)
            if d_model % n_head != 0:
                continue
                
            params_per_layer = 12 * d_model * d_model + 2 * d_model
            estimated_n_layer = target_params / params_per_layer
            
            for n_layer in [max(1, int(estimated_n_layer)), 
                           max(1, int(estimated_n_layer) + 1)]:
                if n_layer > max_layers:
                    continue
                    
                actual_params = calculate_transformer_params(d_model, n_layer, n_head)
                error = abs(actual_params - target_params) / target_params
                
                if error < best_error:
                    best_error = error
                    best_config = {
                        'd_model': d_model,
                        'n_layer': n_layer,
                        'n_head': n_head,
                        'actual_params': actual_params,
                        'error': error
                    }
    
    return best_config

# Target parameters from OpenAI scaling law (excluding embedding)
TARGET_PARAMS = [
    1000,      # 1K
    3000,      # 3K  
    10000,     # 10K
    30000,     # 30K
    100000,    # 100K
    300000,    # 300K
    1000000,   # 1M
    3000000,   # 3M
    10000000,  # 10M
    30000000,  # 30M
    100000000, # 100M
    300000000, # 300M
    1000000000,# 1B
]

def generate_improved_configs() -> List[Dict[str, Any]]:
    """Generate improved model configurations with better parameter matching"""
    configs = []
    
    for target in TARGET_PARAMS:
        config = solve_for_config(target)
        
        if config is None:
            print(f"Warning: Could not find good configuration for {target} parameters")
            continue
        
        # Calculate embedding parameters (excluded from scaling)
        embedding_params = VOCAB_SIZE * config['d_model']
        lm_head_params = VOCAB_SIZE * config['d_model']  # Usually tied with embedding
        
        # Total parameters including embedding
        total_params = config['actual_params'] + embedding_params
        
        model_config = {
            'name': f"internlm2_{format_param_size(target)}",
            'target_params_non_embedding': target,
            'actual_params_non_embedding': config['actual_params'],
            'parameter_error': config['error'],
            'embedding_params': embedding_params,
            'lm_head_params': lm_head_params,
            'total_params': total_params,
            'd_model': config['d_model'],
            'n_layer': config['n_layer'],
            'n_head': config['n_head'],
            'd_head': config['d_model'] // config['n_head'],
            'intermediate_size': config['d_model'] * 4,
            'vocab_size': VOCAB_SIZE,
            'max_position_embeddings': 32768,
            'rms_norm_eps': 1e-5,
            'tie_word_embeddings': False,
            # Analysis metrics
            'd_model_per_layer': config['d_model'] / config['n_layer'],
            'params_per_layer': config['actual_params'] / config['n_layer'],
            'embedding_ratio': embedding_params / total_params,
        }
        
        configs.append(model_config)
    
    return configs

def format_param_size(params: int) -> str:
    """Format parameter count for model naming"""
    if params >= 1e9:
        return f"{params/1e9:.0f}B"
    elif params >= 1e6:
        return f"{params/1e6:.0f}M"
    elif params >= 1e3:
        return f"{params/1e3:.0f}K"
    else:
        return str(params)

def analyze_scaling_trends(configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze scaling trends in the configurations"""
    analysis = {
        'parameter_scaling': [],
        'd_model_scaling': [],
        'n_layer_scaling': [],
        'ratio_trends': []
    }
    
    for config in configs:
        target = config['target_params_non_embedding']
        analysis['parameter_scaling'].append({
            'target': target,
            'actual': config['actual_params_non_embedding'],
            'error': config['parameter_error']
        })
        
        analysis['d_model_scaling'].append({
            'params': target,
            'd_model': config['d_model'],
            'scaling_factor': config['d_model'] / (target ** 0.25)
        })
        
        analysis['n_layer_scaling'].append({
            'params': target,
            'n_layer': config['n_layer'],
            'scaling_factor': config['n_layer'] / (target ** 0.3)
        })
        
        analysis['ratio_trends'].append({
            'params': target,
            'd_model_per_layer': config['d_model_per_layer'],
            'embedding_ratio': config['embedding_ratio']
        })
    
    return analysis

# Generate improved configurations
IMPROVED_CONFIGS = generate_improved_configs()

def print_improved_summary():
    """Print summary of improved configurations"""
    print("Improved InternLM2 Scaling Configurations")
    print("=" * 90)
    print(f"{'Model':<15} {'Target':<10} {'Actual':<10} {'Error%':<8} {'d_model':<8} {'n_layer':<8} {'Ratio':<8}")
    print("-" * 90)
    
    for config in IMPROVED_CONFIGS:
        error_pct = config['parameter_error'] * 100
        ratio = config['d_model_per_layer']
        print(f"{config['name']:<15} "
              f"{config['target_params_non_embedding']:<10.0e} "
              f"{config['actual_params_non_embedding']:<10.0e} "
              f"{error_pct:<8.1f} "
              f"{config['d_model']:<8} "
              f"{config['n_layer']:<8} "
              f"{ratio:<8.1f}")

def export_configs_to_json(filename: str = "improved_internlm2_configs.json"):
    """Export configurations to JSON file"""
    data = {
        "metadata": {
            "description": "Improved InternLM2 Scaling Configurations",
            "based_on": "OpenAI Scaling Law with better parameter matching",
            "parameter_range": "10^3 to 10^9 (transformer only)",
            "vocab_size": VOCAB_SIZE,
            "embedding_excluded": True,
            "max_error_tolerance": "5%"
        },
        "models": IMPROVED_CONFIGS,
        "scaling_analysis": analyze_scaling_trends(IMPROVED_CONFIGS)
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"Configurations exported to {filename}")

if __name__ == "__main__":
    print_improved_summary()
    
    print("\n" + "="*50)
    print("Scaling Trend Analysis")
    print("="*50)
    
    analysis = analyze_scaling_trends(IMPROVED_CONFIGS)
    
    print("\nParameter Matching Accuracy:")
    for item in analysis['parameter_scaling']:
        error_pct = item['error'] * 100
        print(f"  Target: {item['target']:>10.0e}, Actual: {item['actual']:>10.0e}, Error: {error_pct:>5.1f}%")
    
    print("\nEmbedding Ratio Trends (should decrease with model size):")
    for item in analysis['ratio_trends']:
        print(f"  {format_param_size(item['params']):>6}: "
              f"d_model/n_layer = {item['d_model_per_layer']:>5.1f}, "
              f"embedding_ratio = {item['embedding_ratio']:>5.1f}%")
    
    # Export to JSON
    export_configs_to_json()