# Bonsai Geometry Analyzer

## Overview

This script applies the theoretical framework from **"Explosive Neural Networks via Higher-Order Interactions in Curved Statistical Manifolds"** (Aguilera et al., 2025) to analyze the internal geometry and higher-order interactions in the Bonsai ternary-weight language model.

## Theoretical Foundation

### Key Concepts from ENN Paper Applied to Bonsai:

1. **Curved Statistical Manifolds**: The ternary weights in Bonsai create curved activation landscapes, similar to the deformed maximum entropy principle in the ENN paper.

2. **Higher-Order Interactions**: Analysis of how attention heads and MLP neurons interact beyond simple pairwise relationships.

3. **Effective Temperature Dynamics**: Understanding how ternary quantization affects the "temperature" of neural dynamics.

4. **Explosive Phase Transitions**: Detecting sudden changes in activation patterns as model parameters vary.

5. **Memory Capacity Analysis**: Evaluating how ternary weights affect representational capacity.

## Features

### 1. Ternary Weight Geometry Analysis
- **Weight Curvature**: Measures how ternary quantization creates curved statistical manifolds
- **Activation Landscape Curvature**: Analyzes the geometry of activation spaces
- **Effective Temperature**: Computes the effective temperature based on quantization error
- **Ternary Efficiency**: Measures information preservation in ternary representation

### 2. Higher-Order Interaction Detection
- **Attention Interactions**: Analyzes multi-head attention mechanisms for higher-order effects
- **MLP Interactions**: Detects complex interactions in feed-forward layers
- **Cross-Layer Interactions**: Studies information flow and transformations across layers

### 3. Explosive Phase Transition Analysis
- **Temperature Sweep**: Analyzes model behavior across different effective temperatures
- **Phase Boundary Detection**: Identifies sudden transitions in model dynamics
- **Hysteresis Effects**: Measures asymmetry in model responses

### 4. Comprehensive Visualization
- Layer-wise curvature analysis
- Higher-order interaction heatmaps
- Phase transition diagrams
- Curvature vs efficiency scatter plots

## Usage

### Basic Usage

```python
from bonsai_geometry_analyzer import BonsaiGeometryAnalyzer

# Initialize analyzer
analyzer = BonsaiGeometryAnalyzer("path/to/bonsai/model")

# Load model
analyzer.load_model()

# Run complete analysis
sample_texts = [
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is transforming the world.",
    "Neural networks can learn complex patterns."
]

# Analyze ternary weight geometry
geometry_results = analyzer.analyze_ternary_weight_geometry()

# Detect higher-order interactions
hoi_results = analyzer.detect_higher_order_interactions(sample_texts)

# Analyze phase transitions
phase_results = analyzer.analyze_explosive_phase_transitions(sample_texts)

# Visualize results
analyzer.visualize_geometry_analysis(geometry_results)

# Generate report
report = analyzer.generate_analysis_report(geometry_results)
print(report)
```

### Advanced Usage

```python
# Analyze specific layers
geometry_results = analyzer.analyze_ternary_weight_geometry(
    layer_name="model.layers.0.self_attn.q_proj"
)

# Analyze specific layer indices for HOI detection
hoi_results = analyzer.detect_higher_order_interactions(
    sample_texts,
    layer_indices=[0, 1, 2, 3, 4]  # First 5 layers
)

# Custom temperature range for phase transition analysis
phase_results = analyzer.analyze_explosive_phase_transitions(
    sample_texts,
    temperature_range=(0.05, 3.0),
    num_temps=50
)
```

## Key Methods

### `analyze_ternary_weight_geometry(layer_name=None)`
Analyzes the geometry of ternary weights in Bonsai layers:
- Computes weight curvature metrics
- Measures activation landscape curvature
- Calculates effective temperature based on quantization error
- Evaluates ternary efficiency

### `detect_higher_order_interactions(text_inputs, layer_indices=None)`
Detects higher-order interactions in the model:
- **Attention Interactions**: Head interaction strength, attention curvature, multi-head coherence
- **MLP Interactions**: Activation curvature, neuron interaction strength, nonlinearity measures
- **Cross-Layer Interactions**: Layer transition curvature, information flow entropy, representational capacity

### `analyze_explosive_phase_transitions(text_inputs, temperature_range, num_temps)`
Analyzes explosive phase transitions:
- Sweeps effective temperature across specified range
- Detects phase boundaries in activation patterns
- Measures hysteresis effects
- Identifies sudden changes in model dynamics

### `visualize_geometry_analysis(results, save_path)`
Creates comprehensive visualizations:
- Ternary weight distribution plots
- Effective temperature distributions
- Higher-order interaction heatmaps
- Phase transition diagrams
- Curvature vs efficiency scatter plots

## Output Files

1. **`bonsai_geometry_analysis.png`**: Comprehensive visualization of all analysis results
2. **`bonsai_geometry_report.txt`**: Detailed text report with quantitative findings and conclusions

## Dependencies

```
torch
torchvision
transformers
numpy
matplotlib
seaborn
scipy
scikit-learn
```

## Theoretical Insights

### Curved Statistical Manifolds in Bonsai

The ternary weights in Bonsai create curved activation landscapes similar to the deformed exponential families in the ENN paper:

```
p_γ(x) = exp(-φ_γ) * [1 + γβ * Σ_a θ_a * f_a(x)]_{+}^{1/γ}
```

Where γ represents the curvature parameter introduced by ternary quantization.

### Higher-Order Interactions

The script detects interactions that cannot be reduced to pairwise relationships:

- **Attention Heads**: Multi-head attention creates complex interactions beyond simple linear combinations
- **MLP Neurons**: Feed-forward layers exhibit nonlinear interactions between neurons
- **Cross-Layer**: Information transforms nonlinearly across network depth

### Effective Temperature Dynamics

Ternary quantization introduces an effective temperature:

```
β_eff = β / (1 + γ * E(x))
```

Where E(x) is the quantization error and γ is the curvature parameter.

### Explosive Phase Transitions

The model can exhibit sudden changes in behavior as parameters vary:
- **Activation Transitions**: Sudden changes in activation patterns
- **Attention Transitions**: Abrupt shifts in attention mechanisms
- **Output Transitions**: Discontinuous changes in model outputs

## Interpretation Guidelines

### Curvature Metrics
- **High Curvature (>0.5)**: Model exhibits strong curved manifold properties
- **Moderate Curvature (0.2-0.5)**: Some curved characteristics present
- **Low Curvature (<0.2)**: Nearly flat manifold, similar to standard neural networks

### Effective Temperature
- **High Temperature (>0.7)**: Ternary quantization introduces significant dynamics
- **Moderate Temperature (0.4-0.7)**: Some dynamic effects from quantization
- **Low Temperature (<0.4)**: Minimal effects from ternary quantization

### Higher-Order Interactions
- **Strong Interactions**: Model exhibits complex, non-pairwise relationships
- **Moderate Interactions**: Some higher-order effects present
- **Weak Interactions**: Primarily pairwise relationships

### Phase Transitions
- **Multiple Transitions**: Model has rich dynamical behavior
- **Few Transitions**: Simpler dynamics
- **No Transitions**: Smooth, continuous behavior

## Applications

This analysis can be used for:

1. **Model Understanding**: Deep insights into how ternary weights affect model behavior
2. **Architecture Design**: Informing decisions about quantization strategies
3. **Performance Optimization**: Understanding efficiency vs. expressiveness trade-offs
4. **Theoretical Research**: Connecting practical models to theoretical frameworks
5. **Comparative Analysis**: Comparing different quantization approaches

## Future Extensions

Potential extensions to this analysis:

1. **Dynamic Analysis**: Real-time monitoring of geometry changes during training
2. **Comparative Studies**: Comparing Bonsai with other quantized models
3. **Biological Connections**: Relating findings to biological neural networks
4. **Optimization Applications**: Using geometry insights for model optimization
5. **Scaling Analysis**: Understanding how geometry changes with model size

## Citation

If you use this analysis in your research, please cite both:

1. The original ENN paper: Aguilera, M., Morales, P.A., Rosas, F.E., & Shimazaki, H. (2025). Explosive neural networks via higher-order interactions in curved statistical manifolds. Nature Communications.

2. The Bonsai model: [Bonsai paper reference when available]

## License

This code is provided under the same license as the main ENN implementation repository.
