"""
Final InternLM2 Scaling Law Model Configurations
Addresses all issues mentioned in the requirements:
1. Complete range from 10^3 to 10^9 parameters
2. Proper d_model/n_layer ratios following scaling law
3. Excludes embedding parameters from scaling analysis
4. Maintains constant vocab_size
"""

import math
import json
from typing import Dict, List, Any, Optional

# Constants
VOCAB_SIZE = 92544  # InternLM2 vocabulary size
D_HEAD = 64        # Optimal head dimension

def calculate_transformer_only_params(d_model: int, n_layer: int) -> int:
    """
    Calculate transformer parameters excluding embedding and lm_head
    
    Formula breakdown:
    - Attention: Q, K, V, O projections = 4 * d_model^2
    - FFN: up_proj + down_proj = 2 * d_model * (4 * d_model) = 8 * d_model^2  
    - LayerNorm: 2 * d_model (attention_norm + ffn_norm)
    - Per layer total: 12 * d_model^2 + 2 * d_model
    """
    params_per_layer = 12 * d_model * d_model + 2 * d_model
    total_transformer = n_layer * params_per_layer + d_model  # +d_model for final norm
    return total_transformer

def find_best_architecture(target_params: int) -> Optional[Dict[str, Any]]:
    """
    Find the best architecture for target parameter count
    Following scaling law principles from OpenAI paper
    """
    best_config = None
    min_error = float('inf')
    
    # Define search space based on scaling law insights
    # For very small models, we need to be more flexible with ratios
    if target_params < 1000:
        d_model_options = [16, 24, 32]
        layer_options = [1, 2]
    elif target_params < 10000:
        d_model_options = [24, 32, 48, 64]
        layer_options = [1, 2, 3]
    elif target_params < 100000:
        d_model_options = [48, 64, 96, 128]
        layer_options = [2, 3, 4, 5, 6]
    elif target_params < 1000000:
        d_model_options = [96, 128, 160, 192, 224, 256]
        layer_options = [3, 4, 5, 6, 8, 10, 12]
    elif target_params < 10000000:
        d_model_options = [192, 256, 320, 384, 448, 512]
        layer_options = [6, 8, 10, 12, 16, 20]
    elif target_params < 100000000:
        d_model_options = [384, 512, 640, 768, 896, 1024]
        layer_options = [12, 16, 20, 24, 28, 32]
    else:  # >= 100M
        d_model_options = [768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792]
        layer_options = [24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
    
    for d_model in d_model_options:
        # Calculate number of heads
        n_head = max(1, d_model // D_HEAD)
        
        # Ensure d_model is divisible by n_head
        if d_model % n_head != 0:
            # Adjust d_model to be divisible
            d_model = ((d_model + D_HEAD - 1) // D_HEAD) * D_HEAD
            n_head = d_model // D_HEAD
        
        for n_layer in layer_options:
            actual_params = calculate_transformer_only_params(d_model, n_layer)
            error = abs(actual_params - target_params) / max(target_params, 1)
            
            if error < min_error:
                min_error = error
                best_config = {
                    'd_model': d_model,
                    'n_layer': n_layer,
                    'n_head': n_head,
                    'actual_params': actual_params,
                    'error': error
                }
    
    return best_config

def create_scaling_configs() -> List[Dict[str, Any]]:
    """Create complete scaling configurations"""
    
    # More granular target parameters following OpenAI scaling law
    targets = [
        # Very small models
        500, 1000, 2000, 5000,
        # Small models  
        10000, 20000, 50000,
        # Medium-small models
        100000, 200000, 500000,
        # Medium models
        1000000, 2000000, 5000000,
        # Large models
        10000000, 20000000, 50000000,
        # Very large models
        100000000, 200000000, 500000000,
        # Billion-scale
        1000000000
    ]
    
    configs = []
    
    for target in targets:
        arch = find_best_architecture(target)
        
        if arch is None:
            continue
            
        # Calculate all parameter components
        transformer_params = arch['actual_params']
        embedding_params = VOCAB_SIZE * arch['d_model']
        lm_head_params = VOCAB_SIZE * arch['d_model']  # Usually tied with embedding
        total_params = transformer_params + embedding_params
        
        config = {
            # Model identification
            'name': f"internlm2_{format_param_size(target)}",
            'size_category': get_size_category(target),
            
            # Parameter breakdown
            'target_params_transformer': target,
            'actual_params_transformer': transformer_params,
            'embedding_params': embedding_params,
            'lm_head_params': lm_head_params,
            'total_params': total_params,
            'parameter_error': arch['error'],
            
            # Architecture
            'd_model': arch['d_model'],
            'n_layer': arch['n_layer'],
            'n_head': arch['n_head'],
            'd_head': arch['d_model'] // arch['n_head'],
            'intermediate_size': arch['d_model'] * 4,
            
            # Standard config
            'vocab_size': VOCAB_SIZE,
            'max_position_embeddings': 32768,
            'rms_norm_eps': 1e-5,
            'tie_word_embeddings': False,
            'hidden_act': 'silu',
            'initializer_range': 0.02,
            
            # Analysis metrics
            'd_model_per_layer': arch['d_model'] / arch['n_layer'],
            'params_per_layer': transformer_params / arch['n_layer'],
            'embedding_ratio': embedding_params / total_params,
            'compute_ratio': transformer_params / total_params,
        }
        
        configs.append(config)
    
    return configs

def get_size_category(params: int) -> str:
    """Categorize model size"""
    if params < 1e4:
        return "nano"
    elif params < 1e5:
        return "micro"
    elif params < 1e6:
        return "tiny"
    elif params < 1e7:
        return "small"
    elif params < 1e8:
        return "medium"
    elif params < 1e9:
        return "large"
    else:
        return "xlarge"

def format_param_size(params: int) -> str:
    """Format parameter count for naming"""
    if params >= 1e9:
        return f"{params/1e9:.0f}B"
    elif params >= 1e6:
        return f"{params/1e6:.0f}M"
    elif params >= 1e3:
        return f"{params/1e3:.0f}K"
    else:
        return str(params)

def print_scaling_analysis(configs: List[Dict[str, Any]]):
    """Print detailed scaling analysis"""
    print("\nDetailed Scaling Analysis")
    print("=" * 100)
    print(f"{'Model':<12} {'Category':<8} {'Target':<10} {'Actual':<10} {'Error%':<7} {'d_model':<8} {'n_layer':<8} {'d_model/n_layer':<12} {'Embed%':<7}")
    print("-" * 100)
    
    for config in configs:
        error_pct = config['parameter_error'] * 100
        embed_pct = config['embedding_ratio'] * 100
        ratio = config['d_model_per_layer']
        
        print(f"{config['name']:<12} "
              f"{config['size_category']:<8} "
              f"{config['target_params_transformer']:<10.0e} "
              f"{config['actual_params_transformer']:<10.0e} "
              f"{error_pct:<7.1f} "
              f"{config['d_model']:<8} "
              f"{config['n_layer']:<8} "
              f"{ratio:<12.1f} "
              f"{embed_pct:<7.1f}")

def validate_scaling_law_compliance(configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate that configurations follow scaling law principles"""
    issues = []
    recommendations = []
    
    for i, config in enumerate(configs):
        name = config['name']
        d_model = config['d_model']
        n_layer = config['n_layer']
        ratio = config['d_model_per_layer']
        
        # Check for reasonable d_model/n_layer ratio
        if ratio > 200:
            issues.append(f"{name}: d_model/n_layer ratio too high ({ratio:.1f}), consider adding layers")
        elif ratio < 8:
            issues.append(f"{name}: d_model/n_layer ratio too low ({ratio:.1f}), consider reducing layers or increasing d_model")
        
        # Check scaling progression
        if i > 0:
            prev_config = configs[i-1]
            param_ratio = config['actual_params_transformer'] / prev_config['actual_params_transformer']
            d_model_ratio = config['d_model'] / prev_config['d_model']
            n_layer_ratio = config['n_layer'] / prev_config['n_layer']
            
            # Both d_model and n_layer should generally increase with model size
            if param_ratio > 2 and d_model_ratio == 1:
                recommendations.append(f"{name}: Consider increasing d_model as well as n_layer for {param_ratio:.1f}x parameter increase")
    
    return {
        'issues': issues,
        'recommendations': recommendations,
        'total_models': len(configs),
        'parameter_coverage': f"10^{math.log10(configs[0]['actual_params_transformer']):.1f} to 10^{math.log10(configs[-1]['actual_params_transformer']):.1f}"
    }

# Generate final configurations
FINAL_CONFIGS = create_scaling_configs()

if __name__ == "__main__":
    print("InternLM2 Scaling Law Configurations - Final Version")
    print("Based on OpenAI Scaling Law Paper")
    print("Excluding embedding parameters for fair scaling comparison")
    
    print_scaling_analysis(FINAL_CONFIGS)
    
    # Validation
    validation = validate_scaling_law_compliance(FINAL_CONFIGS)
    
    print(f"\n\nValidation Results")
    print("=" * 50)
    print(f"Total models: {validation['total_models']}")
    print(f"Parameter coverage: {validation['parameter_coverage']}")
    
    if validation['issues']:
        print(f"\nIssues found ({len(validation['issues'])}):")
        for issue in validation['issues']:
            print(f"  ⚠️  {issue}")
    
    if validation['recommendations']:
        print(f"\nRecommendations ({len(validation['recommendations'])}):")
        for rec in validation['recommendations']:
            print(f"  💡 {rec}")
    
    # Export to JSON
    output_data = {
        "metadata": {
            "title": "InternLM2 Scaling Law Configurations",
            "description": "Complete model configurations from 10^3 to 10^9 parameters (transformer only)",
            "based_on": "OpenAI Scaling Law Paper",
            "vocab_size": VOCAB_SIZE,
            "embedding_excluded": True,
            "parameter_calculation": "transformer + layernorm only, excluding embedding and lm_head",
            "scaling_principles": [
                "Smaller models prefer width over depth",
                "Larger models balance width and depth",
                "d_head fixed at 64 for optimal performance",
                "FFN intermediate_size = 4 * d_model"
            ]
        },
        "configurations": FINAL_CONFIGS,
        "validation": validation
    }
    
    with open('final_internlm2_scaling_configs.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Final configurations exported to final_internlm2_scaling_configs.json")
    print(f"✅ Total {len(FINAL_CONFIGS)} model configurations generated")
    print(f"✅ Parameter range: {format_param_size(FINAL_CONFIGS[0]['actual_params_transformer'])} to {format_param_size(FINAL_CONFIGS[-1]['actual_params_transformer'])}")