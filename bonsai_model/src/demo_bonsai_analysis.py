#!/usr/bin/env python3
"""
Demo script for Bonsai Geometry Analyzer

This script demonstrates how to use the BonsaiGeometryAnalyzer to apply
the Explosive Neural Networks theory to analyze the Bonsai model.

Usage:
    python demo_bonsai_analysis.py
"""

import sys
import os
import torch

# Add the current directory to the path to import the analyzer
sys.path.append(os.path.dirname(__file__))

from bonsai_geometry_analyzer import BonsaiGeometryAnalyzer


def demo_quick_analysis():
    """Run a quick demonstration of the analyzer."""
    print("=" * 60)
    print("BONSAI GEOMETRY ANALYZER DEMO")
    print("Applying ENN Theory to Bonsai Model")
    print("=" * 60)
    
    # Check if model files exist
    model_path = "../bonsai_modelfiles"
    if not os.path.exists(model_path):
        print(f"Error: Model path '{model_path}' not found!")
        print("Please ensure the Bonsai model files are available.")
        return False
    
    try:
        # Initialize analyzer
        print("\n1. Initializing analyzer...")
        analyzer = BonsaiGeometryAnalyzer(model_path)
        
        # Load model
        print("2. Loading Bonsai model...")
        analyzer.load_model()
        
        # Sample texts for analysis
        sample_texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Artificial intelligence is transforming the world.",
            "Neural networks can learn complex patterns.",
            "Higher-order interactions are important for understanding complex systems.",
            "Ternary weights provide efficient computation in neural networks."
        ]
        
        print("3. Running geometry analysis...")
        
        # Analyze ternary weight geometry
        print("   - Analyzing ternary weight geometry...")
        geometry_results = analyzer.analyze_ternary_weight_geometry()
        
        # Detect higher-order interactions
        print("   - Detecting higher-order interactions...")
        hoi_results = analyzer.detect_higher_order_interactions(sample_texts[:3])  # Use fewer texts for demo
        geometry_results.update(hoi_results)
        
        # Analyze phase transitions (simplified for demo)
        print("   - Analyzing phase transitions...")
        phase_results = analyzer.analyze_explosive_phase_transitions(
            sample_texts[:2], 
            temperature_range=(0.5, 1.5), 
            num_temps=10
        )
        geometry_results.update(phase_results)
        
        print("4. Generating visualizations...")
        analyzer.visualize_geometry_analysis(geometry_results, "demo_bonsai_analysis.png")
        
        print("5. Generating analysis report...")
        report = analyzer.generate_analysis_report(geometry_results)
        
        # Save report
        with open("demo_bonsai_report.txt", "w") as f:
            f.write(report)
        
        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nFiles generated:")
        print("- demo_bonsai_analysis.png (visualization)")
        print("- demo_bonsai_report.txt (detailed report)")
        
        print("\nKey findings:")
        print("-" * 30)
        
        # Extract key metrics
        layer_curvatures = geometry_results['layer_curvatures']
        avg_curvature = sum(data['weight_curvature'] for data in layer_curvatures.values()) / len(layer_curvatures)
        avg_eff_temp = sum(data['effective_temperature'] for data in layer_curvatures.values()) / len(layer_curvatures)
        avg_efficiency = sum(geometry_results['ternary_efficiency'].values()) / len(geometry_results['ternary_efficiency'])
        
        print(f"• Average Weight Curvature: {avg_curvature:.4f}")
        print(f"• Average Effective Temperature: {avg_eff_temp:.4f}")
        print(f"• Average Ternary Efficiency: {avg_efficiency:.4f}")
        print(f"• Number of QLinear layers analyzed: {len(layer_curvatures)}")
        
        if avg_curvature > 0.5:
            print("• High curvature detected - strong curved manifold properties")
        elif avg_curvature > 0.2:
            print("• Moderate curvature - some curved characteristics")
        else:
            print("• Low curvature - nearly flat manifold")
            
        if avg_eff_temp > 0.7:
            print("• High effective temperature - significant quantization dynamics")
        elif avg_eff_temp > 0.4:
            print("• Moderate effective temperature - some quantization effects")
        else:
            print("• Low effective temperature - minimal quantization effects")
            
        if avg_efficiency > 0.8:
            print("• High ternary efficiency - good information preservation")
        elif avg_efficiency > 0.6:
            print("• Moderate ternary efficiency - some information loss")
        else:
            print("• Low ternary efficiency - significant information loss")
        
        print("\nFor detailed analysis, see the generated report file.")
        
        return True
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        print("\nThis might be due to:")
        print("- Missing model files")
        print("- Insufficient memory")
        print("- CUDA/GPU issues")
        print("- Missing dependencies")
        return False


def demo_advanced_analysis():
    """Run an advanced demonstration with more detailed analysis."""
    print("\n" + "=" * 60)
    print("ADVANCED BONSAI ANALYSIS DEMO")
    print("=" * 60)
    
    try:
        # Initialize analyzer
        analyzer = BonsaiGeometryAnalyzer("../bonsai_modelfiles")
        analyzer.load_model()
        
        # More comprehensive text samples
        comprehensive_texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Artificial intelligence is transforming the world of technology.",
            "Neural networks can learn complex patterns from data.",
            "Higher-order interactions are crucial for understanding complex systems.",
            "Ternary weights provide efficient computation in neural networks.",
            "Machine learning models require careful optimization.",
            "Deep learning has revolutionized artificial intelligence.",
            "Quantization techniques reduce model size and improve efficiency.",
            "Attention mechanisms enable models to focus on relevant information.",
            "Transformers have become the foundation of modern NLP."
        ]
        
        print("Running comprehensive analysis...")
        
        # 1. Detailed geometry analysis
        print("1. Analyzing geometry of all layers...")
        geometry_results = analyzer.analyze_ternary_weight_geometry()
        
        # 2. Higher-order interactions with more layers
        print("2. Detecting higher-order interactions...")
        hoi_results = analyzer.detect_higher_order_interactions(
            comprehensive_texts, 
            layer_indices=list(range(min(6, analyzer.model.config.num_hidden_layers)))  # First 6 layers
        )
        geometry_results.update(hoi_results)
        
        # 3. Detailed phase transition analysis
        print("3. Analyzing explosive phase transitions...")
        phase_results = analyzer.analyze_explosive_phase_transitions(
            comprehensive_texts[:5],
            temperature_range=(0.1, 2.0),
            num_temps=20
        )
        geometry_results.update(phase_results)
        
        # 4. Generate comprehensive visualization
        print("4. Creating detailed visualization...")
        analyzer.visualize_geometry_analysis(geometry_results, "advanced_bonsai_analysis.png")
        
        # 5. Generate detailed report
        print("5. Generating comprehensive report...")
        report = analyzer.generate_analysis_report(geometry_results)
        
        with open("advanced_bonsai_report.txt", "w") as f:
            f.write(report)
        
        print("\nAdvanced analysis completed!")
        print("Files generated:")
        print("- advanced_bonsai_analysis.png")
        print("- advanced_bonsai_report.txt")
        
        return True
        
    except Exception as e:
        print(f"Error in advanced analysis: {str(e)}")
        return False


def main():
    """Main demo function."""
    print("Bonsai Geometry Analyzer Demo")
    print("This demo applies Explosive Neural Networks theory to analyze the Bonsai model.")
    print("\nChoose demo type:")
    print("1. Quick demo (faster, basic analysis)")
    print("2. Advanced demo (slower, comprehensive analysis)")
    print("3. Both")
    
    try:
        choice = input("\nEnter choice (1/2/3): ").strip()
        
        if choice == "1":
            demo_quick_analysis()
        elif choice == "2":
            demo_advanced_analysis()
        elif choice == "3":
            demo_quick_analysis()
            demo_advanced_analysis()
        else:
            print("Invalid choice. Running quick demo...")
            demo_quick_analysis()
            
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
    except Exception as e:
        print(f"Demo error: {str(e)}")


if __name__ == "__main__":
    main()
