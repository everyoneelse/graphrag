"""
InternLM2 Scaling Law Model Configurations
Based on OpenAI scaling law paper with models from 10^3 to 10^9 parameters
Excludes embedding layer parameters for fair comparison
"""

import math
from typing import Dict, List, Any

# Vocabulary size - kept constant across all models
VOCAB_SIZE = 92544  # InternLM2 vocabulary size

def calculate_non_embedding_params(d_model: int, n_layer: int, n_head: int, vocab_size: int = VOCAB_SIZE) -> int:
    """
    Calculate model parameters excluding embedding layer
    
    Args:
        d_model: Model dimension
        n_layer: Number of layers
        n_head: Number of attention heads
        vocab_size: Vocabulary size (excluded from count)
    
    Returns:
        Number of parameters excluding embedding
    """
    # Attention weights: Q, K, V projections + output projection
    attention_params = 4 * d_model * d_model
    
    # Feed-forward network: typically 4 * d_model for intermediate size
    ffn_params = 2 * d_model * (4 * d_model)  # up and down projections
    
    # Layer norm parameters (2 per layer: attention + ffn)
    layernorm_params = 2 * d_model
    
    # Parameters per layer
    params_per_layer = attention_params + ffn_params + layernorm_params
    
    # Total transformer parameters (excluding embedding)
    transformer_params = n_layer * params_per_layer
    
    # Final layer norm
    final_layernorm = d_model
    
    # Output projection (lm_head) - this is often tied with embedding, but we count it
    output_projection = d_model * vocab_size
    
    total_params = transformer_params + final_layernorm + output_projection
    
    return total_params

def find_optimal_config(target_params: int, vocab_size: int = VOCAB_SIZE) -> Dict[str, int]:
    """
    Find optimal d_model and n_layer configuration for target parameter count
    Following scaling law principles from OpenAI paper
    
    Uses iterative search to find configuration closest to target parameters
    """
    
    best_config = None
    best_diff = float('inf')
    
    # Define search ranges based on target parameter size
    if target_params < 1e4:
        d_model_range = range(32, 256, 32)
        n_layer_range = range(1, 8)
    elif target_params < 1e5:
        d_model_range = range(64, 512, 32)
        n_layer_range = range(1, 12)
    elif target_params < 1e6:
        d_model_range = range(128, 768, 64)
        n_layer_range = range(2, 16)
    elif target_params < 1e7:
        d_model_range = range(192, 1024, 64)
        n_layer_range = range(2, 20)
    elif target_params < 1e8:
        d_model_range = range(256, 1536, 128)
        n_layer_range = range(4, 32)
    else:
        d_model_range = range(512, 2048, 128)
        n_layer_range = range(8, 48)
    
    for d_model in d_model_range:
        for n_layer in n_layer_range:
            # Determine appropriate number of heads
            # Keep d_head around 64-128 for optimal performance
            if d_model <= 256:
                n_head = max(1, d_model // 64)
            elif d_model <= 512:
                n_head = d_model // 64
            elif d_model <= 1024:
                n_head = d_model // 64
            else:
                n_head = d_model // 64
            
            # Ensure d_model is divisible by n_head
            if d_model % n_head != 0:
                continue
                
            actual_params = calculate_non_embedding_params(d_model, n_layer, n_head, vocab_size)
            diff = abs(actual_params - target_params)
            
            if diff < best_diff:
                best_diff = diff
                best_config = {
                    'd_model': d_model,
                    'n_layer': n_layer,
                    'n_head': n_head,
                    'actual_params': actual_params
                }
    
    return best_config

# Define target parameter counts based on OpenAI scaling law paper
# From 10^3 to 10^9 parameters (excluding embedding)
TARGET_PARAMS = [
    1e3,      # 1K
    3e3,      # 3K  
    1e4,      # 10K
    3e4,      # 30K
    1e5,      # 100K
    3e5,      # 300K
    1e6,      # 1M
    3e6,      # 3M
    1e7,      # 10M
    3e7,      # 30M
    1e8,      # 100M
    3e8,      # 300M
    1e9,      # 1B
]

def generate_all_configs() -> List[Dict[str, Any]]:
    """Generate all model configurations"""
    configs = []
    
    for target in TARGET_PARAMS:
        config = find_optimal_config(int(target))
        
        # Calculate embedding parameters (excluded from scaling)
        embedding_params = VOCAB_SIZE * config['d_model']
        
        # Total parameters including embedding
        total_params = config['actual_params'] + embedding_params
        
        model_config = {
            'name': f"internlm2_{int(target/1e6)}M" if target >= 1e6 else f"internlm2_{int(target/1e3)}K",
            'target_params_non_embedding': int(target),
            'actual_params_non_embedding': config['actual_params'],
            'embedding_params': embedding_params,
            'total_params': total_params,
            'd_model': config['d_model'],
            'n_layer': config['n_layer'],
            'n_head': config['n_head'],
            'intermediate_size': config['d_model'] * 4,  # Standard FFN expansion
            'vocab_size': VOCAB_SIZE,
            'max_position_embeddings': 32768,  # Standard for InternLM2
            'rms_norm_eps': 1e-5,
            'tie_word_embeddings': False,
            # Derived metrics
            'd_model_per_layer': config['d_model'] / config['n_layer'],
            'd_head': config['d_model'] // config['n_head'],
        }
        
        configs.append(model_config)
    
    return configs

# Generate all configurations
INTERNLM2_SCALING_CONFIGS = generate_all_configs()

def print_config_summary():
    """Print a summary of all configurations"""
    print("InternLM2 Scaling Configurations (excluding embedding parameters)")
    print("=" * 80)
    print(f"{'Model':<15} {'Target':<10} {'Actual':<10} {'d_model':<8} {'n_layer':<8} {'n_head':<7} {'d_model/n_layer':<12}")
    print("-" * 80)
    
    for config in INTERNLM2_SCALING_CONFIGS:
        print(f"{config['name']:<15} "
              f"{config['target_params_non_embedding']:<10.0e} "
              f"{config['actual_params_non_embedding']:<10.0e} "
              f"{config['d_model']:<8} "
              f"{config['n_layer']:<8} "
              f"{config['n_head']:<7} "
              f"{config['d_model_per_layer']:<12.1f}")

def get_config_by_name(name: str) -> Dict[str, Any]:
    """Get configuration by model name"""
    for config in INTERNLM2_SCALING_CONFIGS:
        if config['name'] == name:
            return config
    raise ValueError(f"Model {name} not found")

def get_config_by_params(target_params: int, tolerance: float = 0.1) -> Dict[str, Any]:
    """Get configuration by approximate parameter count"""
    for config in INTERNLM2_SCALING_CONFIGS:
        actual = config['actual_params_non_embedding']
        if abs(actual - target_params) / target_params <= tolerance:
            return config
    raise ValueError(f"No model found with approximately {target_params} parameters")

if __name__ == "__main__":
    print_config_summary()
    
    print("\n\nDetailed Configurations:")
    print("=" * 50)
    for config in INTERNLM2_SCALING_CONFIGS:
        print(f"\n{config['name']}:")
        for key, value in config.items():
            if key != 'name':
                if isinstance(value, float):
                    print(f"  {key}: {value:.2f}")
                elif isinstance(value, int) and value > 1000:
                    print(f"  {key}: {value:,}")
                else:
                    print(f"  {key}: {value}")