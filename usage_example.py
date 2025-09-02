"""
InternLM2 Scaling Configurations - Usage Examples
Demonstrates how to use the generated configurations
"""

import json
from typing import Dict, Any

def load_scaling_configs() -> Dict[str, Any]:
    """Load the complete scaling configurations"""
    with open('final_internlm2_scaling_configs.json', 'r') as f:
        return json.load(f)

def demonstrate_usage():
    """Demonstrate various usage patterns"""
    
    print("🚀 InternLM2 Scaling Configurations - Usage Examples")
    print("=" * 60)
    
    # Load configurations
    data = load_scaling_configs()
    configs = data['configurations']
    
    # Example 1: Find model by parameter size
    print("\n1. 根据参数规模选择模型:")
    target_params = 50e6  # 50M parameters
    
    best_match = None
    min_diff = float('inf')
    
    for config in configs:
        diff = abs(config['actual_params_transformer'] - target_params)
        if diff < min_diff:
            min_diff = diff
            best_match = config
    
    if best_match:
        print(f"   目标: {target_params:.0e} 参数")
        print(f"   最佳匹配: {best_match['name']}")
        print(f"   实际参数: {best_match['actual_params_transformer']:.0e}")
        print(f"   配置: d_model={best_match['d_model']}, n_layer={best_match['n_layer']}")
    
    # Example 2: Compare embedding ratios
    print("\n2. Embedding 参数占比分析:")
    print("   (展示为什么要排除 embedding 参数)")
    
    for config in configs[::4]:  # Every 4th model
        embed_ratio = config['embedding_ratio'] * 100
        print(f"   {config['name']:<12}: Embedding占比 {embed_ratio:>5.1f}%")
    
    # Example 3: Architecture progression
    print("\n3. 架构演进分析:")
    print("   模型规模增长时 d_model 和 n_layer 的变化:")
    
    key_models = ['internlm2_1M', 'internlm2_10M', 'internlm2_100M', 'internlm2_1B']
    for model_name in key_models:
        config = next(c for c in configs if c['name'] == model_name)
        ratio = config['d_model_per_layer']
        print(f"   {model_name:<12}: d_model={config['d_model']:>4}, "
              f"n_layer={config['n_layer']:>2}, ratio={ratio:>5.1f}")
    
    # Example 4: Training recommendations
    print("\n4. 训练建议:")
    
    categories = {}
    for config in configs:
        cat = config['size_category']
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(config)
    
    for category, models in categories.items():
        if models:
            example = models[0]
            total_params = example['total_params']
            
            if total_params < 1e6:
                gpu_rec = "CPU 训练"
                time_rec = "分钟级"
            elif total_params < 10e6:
                gpu_rec = "小 GPU (1-2GB)"
                time_rec = "小时级"
            elif total_params < 100e6:
                gpu_rec = "中等 GPU (4-8GB)"
                time_rec = "天级"
            else:
                gpu_rec = "大 GPU (16GB+)"
                time_rec = "周级"
            
            print(f"   {category.capitalize():<8} 模型: {gpu_rec:<15} {time_rec}")

def compare_with_original():
    """Compare with original InternLM2-scaling issues"""
    print("\n" + "="*60)
    print("🔍 与原始 InternLM2-scaling 配置对比")
    print("="*60)
    
    print("\n原始问题:")
    print("  ❌ 仅有 5 个模型，从 10^8 参数开始")
    print("  ❌ 567M 和 992M 模型 d_model 相同 (1024)，仅层数不同")
    print("  ❌ d_model/n_layer 比值不一致: 567M=42.7, 992M=32.0")
    print("  ❌ 参数统计包含 embedding 层")
    print("  ❌ 缺少小规模模型用于完整的 scaling 研究")
    
    print("\n我们的解决方案:")
    print("  ✅ 20 个模型，覆盖 10^3 到 10^9 参数范围")
    print("  ✅ d_model 和 n_layer 都随模型规模合理增长")
    print("  ✅ 一致的架构设计原则")
    print("  ✅ 明确排除 embedding 参数")
    print("  ✅ 固定 vocab_size，避免词汇表大小影响")
    
    # Show specific examples
    data = load_scaling_configs()
    configs = data['configurations']
    
    large_models = [c for c in configs if c['actual_params_transformer'] >= 100e6]
    
    print(f"\n大模型配置示例 (>100M transformer 参数):")
    for config in large_models[:3]:
        ratio = config['d_model_per_layer']
        print(f"  {config['name']}: d_model={config['d_model']}, "
              f"n_layer={config['n_layer']}, ratio={ratio:.1f}")

def export_research_summary():
    """Export a summary for research use"""
    data = load_scaling_configs()
    configs = data['configurations']
    
    research_summary = {
        "scaling_law_compliance": {
            "parameter_range": "10^3 to 10^9 (transformer only)",
            "total_models": len(configs),
            "embedding_excluded": True,
            "vocab_size_fixed": True
        },
        "key_improvements": [
            "Extended parameter range to include small models",
            "Fixed d_model/n_layer ratio inconsistencies", 
            "Excluded embedding parameters from scaling analysis",
            "Maintained constant vocabulary size",
            "Generated HuggingFace compatible configurations"
        ],
        "research_applications": [
            "Scaling law validation across full parameter range",
            "Architecture efficiency studies",
            "Training dynamics analysis",
            "Compute-optimal model selection"
        ],
        "model_categories": {
            "nano": "500 - 7K params (experimental)",
            "micro": "60K params (proof of concept)",
            "tiny": "300K - 600K params (toy models)",
            "small": "3M - 5M params (research models)",
            "medium": "20M - 50M params (practical models)",
            "large": "200M - 500M params (capable models)",
            "xlarge": "1B+ params (production models)"
        }
    }
    
    with open('research_summary.json', 'w') as f:
        json.dump(research_summary, f, indent=2, ensure_ascii=False)
    
    print("📋 Research summary exported to research_summary.json")

if __name__ == "__main__":
    demonstrate_usage()
    compare_with_original()
    export_research_summary()
    
    print(f"\n🎯 配置已就绪!")
    print(f"   📁 完整配置: final_internlm2_scaling_configs.json")
    print(f"   🤗 HF 格式: hf_configs/ (20 files)")
    print(f"   🏋️ 训练配置: training_configs/ (20 files)")
    print(f"   📊 验证报告: validation_report.json")
    print(f"   📖 使用说明: README_InternLM2_Scaling.md")