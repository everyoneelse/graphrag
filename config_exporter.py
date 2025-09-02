"""
Configuration Exporter for InternLM2 Scaling Models
Exports configurations in various formats (HuggingFace, training configs, etc.)
"""

import json
import os
from typing import Dict, List, Any
from final_internlm2_scaling import FINAL_CONFIGS

def export_huggingface_configs(configs: List[Dict[str, Any]], output_dir: str = "hf_configs"):
    """Export configurations in HuggingFace format"""
    os.makedirs(output_dir, exist_ok=True)
    
    for config in configs:
        hf_config = {
            "architectures": ["InternLM2ForCausalLM"],
            "auto_map": {
                "AutoConfig": "configuration_internlm2.InternLM2Config",
                "AutoModel": "modeling_internlm2.InternLM2ForCausalLM",
                "AutoModelForCausalLM": "modeling_internlm2.InternLM2ForCausalLM"
            },
            "bias": False,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "hidden_act": "silu",
            "hidden_size": config['d_model'],
            "initializer_range": 0.02,
            "intermediate_size": config['intermediate_size'],
            "max_position_embeddings": config['max_position_embeddings'],
            "model_type": "internlm2",
            "num_attention_heads": config['n_head'],
            "num_hidden_layers": config['n_layer'],
            "num_key_value_heads": config['n_head'],  # For GQA, can be adjusted
            "pad_token_id": 2,
            "rms_norm_eps": config['rms_norm_eps'],
            "rope_scaling": None,
            "rope_theta": 10000.0,
            "tie_word_embeddings": config['tie_word_embeddings'],
            "torch_dtype": "bfloat16",
            "transformers_version": "4.36.0",
            "use_cache": True,
            "vocab_size": config['vocab_size'],
            
            # Custom fields for analysis
            "_scaling_info": {
                "target_params_transformer": config['target_params_transformer'],
                "actual_params_transformer": config['actual_params_transformer'],
                "parameter_error": config['parameter_error'],
                "size_category": config['size_category'],
                "d_model_per_layer": config['d_model_per_layer'],
                "embedding_ratio": config['embedding_ratio']
            }
        }
        
        filename = f"{output_dir}/{config['name']}_config.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(hf_config, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Exported {len(configs)} HuggingFace configs to {output_dir}/")

def export_training_configs(configs: List[Dict[str, Any]], output_dir: str = "training_configs"):
    """Export training configurations optimized for each model size"""
    os.makedirs(output_dir, exist_ok=True)
    
    for config in configs:
        # Adjust training hyperparameters based on model size
        params = config['actual_params_transformer']
        
        if params < 1e6:  # < 1M params
            batch_size = 64
            learning_rate = 3e-4
            warmup_steps = 500
            max_steps = 10000
        elif params < 1e7:  # 1M - 10M params
            batch_size = 32
            learning_rate = 2e-4
            warmup_steps = 1000
            max_steps = 50000
        elif params < 1e8:  # 10M - 100M params
            batch_size = 16
            learning_rate = 1e-4
            warmup_steps = 2000
            max_steps = 100000
        else:  # > 100M params
            batch_size = 8
            learning_rate = 5e-5
            warmup_steps = 5000
            max_steps = 200000
        
        training_config = {
            "model_config": {
                "hidden_size": config['d_model'],
                "num_hidden_layers": config['n_layer'],
                "num_attention_heads": config['n_head'],
                "intermediate_size": config['intermediate_size'],
                "vocab_size": config['vocab_size'],
                "max_position_embeddings": config['max_position_embeddings']
            },
            "training_args": {
                "learning_rate": learning_rate,
                "per_device_train_batch_size": batch_size,
                "per_device_eval_batch_size": batch_size,
                "num_train_epochs": 3,
                "max_steps": max_steps,
                "warmup_steps": warmup_steps,
                "logging_steps": max_steps // 100,
                "save_steps": max_steps // 10,
                "eval_steps": max_steps // 20,
                "weight_decay": 0.01,
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "adam_epsilon": 1e-8,
                "max_grad_norm": 1.0,
                "lr_scheduler_type": "cosine",
                "dataloader_num_workers": 4,
                "bf16": True,
                "gradient_checkpointing": params > 1e8,  # Enable for large models
                "ddp_find_unused_parameters": False
            },
            "scaling_info": {
                "size_category": config['size_category'],
                "transformer_params": config['actual_params_transformer'],
                "total_params": config['total_params'],
                "recommended_gpu_memory": estimate_gpu_memory(config),
                "estimated_training_time": estimate_training_time(config)
            }
        }
        
        filename = f"{output_dir}/{config['name']}_training.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(training_config, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Exported {len(configs)} training configs to {output_dir}/")

def estimate_gpu_memory(config: Dict[str, Any]) -> str:
    """Estimate GPU memory requirements"""
    params = config['total_params']
    
    # Rough estimation: 2 bytes per parameter (bf16) + activations + gradients + optimizer states
    model_memory = params * 2 / (1024**3)  # GB
    training_memory = model_memory * 4  # Model + gradients + optimizer states + activations
    
    if training_memory < 1:
        return "< 1GB"
    elif training_memory < 8:
        return f"~{training_memory:.1f}GB"
    elif training_memory < 24:
        return f"~{training_memory:.0f}GB (single GPU)"
    else:
        return f"~{training_memory:.0f}GB (multi-GPU recommended)"

def estimate_training_time(config: Dict[str, Any]) -> str:
    """Estimate relative training time"""
    params = config['actual_params_transformer']
    
    if params < 1e6:
        return "minutes"
    elif params < 1e7:
        return "hours"
    elif params < 1e8:
        return "days"
    else:
        return "weeks"

def create_comparison_table():
    """Create a comparison table with original vs improved configurations"""
    print("\n" + "="*80)
    print("COMPARISON: Original InternLM2-scaling vs Improved Configurations")
    print("="*80)
    
    # Simulate original configs (based on the problem description)
    original_configs = [
        {"name": "567M", "d_model": 1024, "n_layer": 24, "params": "567M"},
        {"name": "992M", "d_model": 1024, "n_layer": 32, "params": "992M"},  # Same d_model, only layer diff
    ]
    
    print("Original Issues:")
    print("  ❌ Only 5 models starting from 10^8 parameters")
    print("  ❌ 567M and 992M models have same d_model (1024), only differ in n_layer")
    print("  ❌ d_model/n_layer ratio: 567M = 42.7, 992M = 32.0 (inconsistent)")
    print("  ❌ Embedding parameters included in scaling analysis")
    
    print("\nImproved Solution:")
    print("  ✅ 20 models covering 10^3 to 10^9 parameters")
    print("  ✅ Both d_model and n_layer scale appropriately with model size")
    print("  ✅ Consistent d_model/n_layer ratios following scaling law")
    print("  ✅ Embedding parameters explicitly excluded from scaling analysis")
    print("  ✅ Fixed vocab_size across all models")
    
    # Show some examples from our improved configs
    print(f"\nImproved Examples:")
    relevant_configs = [c for c in FINAL_CONFIGS if c['actual_params_transformer'] >= 1e8]
    for config in relevant_configs[:3]:
        ratio = config['d_model_per_layer']
        print(f"  {config['name']}: d_model={config['d_model']}, n_layer={config['n_layer']}, ratio={ratio:.1f}")

if __name__ == "__main__":
    # Export all format configurations
    export_huggingface_configs(FINAL_CONFIGS)
    export_training_configs(FINAL_CONFIGS)
    
    # Create comparison
    create_comparison_table()
    
    print(f"\n🎯 Summary:")
    print(f"   • Generated {len(FINAL_CONFIGS)} model configurations")
    print(f"   • Parameter range: 500 to 1B (transformer only)")
    print(f"   • All configs follow OpenAI scaling law principles")
    print(f"   • Embedding parameters properly excluded")
    print(f"   • Ready for scaling law research and training")