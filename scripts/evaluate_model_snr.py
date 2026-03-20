#!/usr/bin/env python3
"""
SNR Model Evaluator Script
Evaluates trained model performance across different SNR levels.
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_loader import DataLoader

class SNREvaluator:
    def __init__(self, model_path, dataset_path, output_dir):
        """
        Initialize SNR Evaluator
        
        Args:
            model_path (str): Path to trained Keras model
            dataset_path (str): Path to HDF5 dataset
            output_dir (str): Output directory for results
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Setup logging
        self.logger = logging.getLogger('snr_evaluator')
        
        # Load model
        self.model = self._load_model()
        
        # Initialize data loader
        self.data_loader = DataLoader(
            train_dataset_path=dataset_path,
            samples_per_class=100,  # Reduced for SNR analysis
            combine_am=True,
            random_state=42
        )
        
        # Define SNR levels to evaluate
        self.snr_levels = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        
        # Results storage
        self.results = []
        
    def _load_model(self):
        """Load the trained Keras model"""
        try:
            self.logger.info(f"Loading model from {self.model_path}")
            model = keras.models.load_model(self.model_path)
            self.logger.info("Model loaded successfully")
            return model
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evaluate model performance for a specific SNR level
        
        Args:
            snr_level (float): SNR level in dB
            max_samples_per_class (int): Maximum samples per class
            
        Returns:
            dict: Evaluation results for this SNR level
        """
        self.logger.info(f"Evaluating SNR level: {snr_level} dB")
        
        try:
            # Load data for this SNR level
            X, y = self.data_loader.load_data_by_snr(snr_level, max_samples_per_class)
            
            if len(X) == 0:
                self.logger.warning(f"No data available for SNR {snr_level} dB")
                return {
                    'snr_level': snr_level,
                    'samples': 0,
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1_score': 0.0,
                    'loss': float('inf'),
                    'am_accuracy': 0.0,
                    'am_precision': 0.0,
                    'am_recall': 0.0,
                    'am_f1': 0.0,
                    'error': 'No data available'
                }
            
            # Encode labels
            label_encoder = LabelEncoder()
            if not hasattr(label_encoder, 'classes_'):
                label_encoder.fit(y)
            y_encoded = label_encoder.transform(y)
            
            # Make predictions
            try:
                predictions = self.model.predict(X, verbose=0)
                predicted_classes = np.argmax(predictions, axis=1)
                
                # Calculate loss
                loss = self.model.evaluate(X, y_encoded, verbose=0)
                if isinstance(loss, list):
                    loss = loss[0]  # Take first element if it's a list
                
            except Exception as e:
                self.logger.error(f"Error during model evaluation: {e}")
                return {
                    'snr_level': snr_level,
                    'samples': len(X),
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1_score': 0.0,
                    'loss': float('inf'),
                    'am_accuracy': 0.0,
                    'am_precision': 0.0,
                    'am_recall': 0.0,
                    'am_f1': 0.0,
                    'error': str(e)
                }
            
            # Calculate metrics
            accuracy = accuracy_score(y_encoded, predicted_classes)
            precision, recall, f1_score, _ = precision_recall_fscore_support(
                y_encoded, predicted_classes, average='weighted', zero_division=0
            )
            
            # Calculate AM-specific metrics
            am_metrics = self._calculate_am_metrics(y, predicted_classes, label_encoder)
            
            # Create confusion matrix
            cm = confusion_matrix(y_encoded, predicted_classes)
            
            # Save confusion matrix plot
            self._save_confusion_matrix(cm, label_encoder.classes_, snr_level)
            
            results = {
                'snr_level': snr_level,
                'samples': len(X),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'loss': loss,
                'am_accuracy': am_metrics['accuracy'],
                'am_precision': am_metrics['precision'],
                'am_recall': am_metrics['recall'],
                'am_f1': am_metrics['f1'],
                'class_distribution': dict(zip(*np.unique(y, return_counts=True)))
            }
            
            self.logger.info(f"SNR {snr_level} dB - Accuracy: {accuracy:.4f}, AM Accuracy: {am_metrics['accuracy']:.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error evaluating SNR {snr_level} dB: {e}")
            return {
                'snr_level': snr_level,
                'samples': 0,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'loss': float('inf'),
                'am_accuracy': 0.0,
                'am_precision': 0.0,
                'am_recall': 0.0,
                'am_f1': 0.0,
                'error': str(e)
            }
    
    def _calculate_am_metrics(self, true_labels, predicted_labels, label_encoder):
        """Calculate AM-specific metrics"""
        try:
            # Find AM_combined class index
            am_class_name = 'AM_combined'
            if am_class_name in label_encoder.classes_:
                am_class_idx = np.where(label_encoder.classes_ == am_class_name)[0][0]
                
                # Create binary labels for AM vs non-AM
                true_binary = (true_labels == am_class_name).astype(int)
                pred_binary = (predicted_labels == am_class_idx).astype(int)
                
                # Calculate AM-specific metrics
                am_accuracy = accuracy_score(true_binary, pred_binary)
                am_precision, am_recall, am_f1, _ = precision_recall_fscore_support(
                    true_binary, pred_binary, average='binary', zero_division=0
                )
                
                return {
                    'accuracy': am_accuracy,
                    'precision': am_precision,
                    'recall': am_recall,
                    'f1': am_f1
                }
            else:
                return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
                
        except Exception as e:
            self.logger.warning(f"Error calculating AM metrics: {e}")
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    def _save_confusion_matrix(self, cm, classes, snr_level):
        """Save confusion matrix plot"""
        try:
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=classes, yticklabels=classes)
            plt.title(f'Confusion Matrix - SNR {snr_level} dB')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            
            # Save plot
            plot_path = os.path.join(self.output_dir, f'confusion_matrix_snr_{snr_level}.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            self.logger.warning(f"Error saving confusion matrix for SNR {snr_level} dB: {e}")
    
    def evaluate_all_snr_levels(self):
        """Evaluate model performance across all SNR levels"""
        self.logger.info("Starting SNR evaluation across all levels")
        
        for snr_level in self.snr_levels:
            result = self.evaluate_snr_level(snr_level)
            self.results.append(result)
        
        # Save results
        self._save_results()
        
        # Create visualizations
        self._create_visualizations()
        
        self.logger.info("SNR evaluation completed!")
    
    def _save_results(self):
        """Save evaluation results to files"""
        # Save CSV
        df = pd.DataFrame(self.results)
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        self.logger.info(f"Saved CSV results to {csv_path}")
        
        # Save JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        def _to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=_to_serializable)
        self.logger.info(f"Saved JSON results to {json_path}")
        
        # Create LaTeX table
        self._create_latex_table()
        
        # Create summary report
        self._create_summary_report()
    
    def _create_visualizations(self):
        """Create SNR vs performance visualizations"""
        try:
            # Filter out results with errors
            valid_results = [r for r in self.results if 'error' not in r]
            
            if not valid_results:
                self.logger.warning("No valid results for visualization")
                return
            
            df = pd.DataFrame(valid_results)
            
            # Create SNR vs Accuracy plot
            plt.figure(figsize=(12, 8))
            
            # Main accuracy
            plt.subplot(2, 2, 1)
            plt.plot(df['snr_level'], df['accuracy'], 'bo-', linewidth=2, markersize=8, label='Overall Accuracy')
            plt.xlabel('SNR (dB)')
            plt.ylabel('Accuracy')
            plt.title('SNR vs Overall Accuracy')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # AM accuracy
            plt.subplot(2, 2, 2)
            plt.plot(df['snr_level'], df['am_accuracy'], 'ro-', linewidth=2, markersize=8, label='AM Accuracy')
            plt.xlabel('SNR (dB)')
            plt.ylabel('AM Accuracy')
            plt.title('SNR vs AM Signal Accuracy')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # F1 Score
            plt.subplot(2, 2, 3)
            plt.plot(df['snr_level'], df['f1_score'], 'go-', linewidth=2, markersize=8, label='Overall F1')
            plt.plot(df['snr_level'], df['am_f1'], 'mo-', linewidth=2, markersize=8, label='AM F1')
            plt.xlabel('SNR (dB)')
            plt.ylabel('F1 Score')
            plt.title('SNR vs F1 Score')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # Loss
            plt.subplot(2, 2, 4)
            plt.plot(df['snr_level'], df['loss'], 'co-', linewidth=2, markersize=8, label='Loss')
            plt.xlabel('SNR (dB)')
            plt.ylabel('Loss')
            plt.title('SNR vs Loss')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            plt.tight_layout()
            
            # Save plot
            plot_path = os.path.join(self.output_dir, 'snr_vs_accuracy.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Saved SNR visualization to {plot_path}")
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations: {e}")
    
    def _create_latex_table(self):
        """Create LaTeX table for paper"""
        try:
            # Filter valid results
            valid_results = [r for r in self.results if 'error' not in r]
            df = pd.DataFrame(valid_results)
            
            latex_path = os.path.join(self.output_dir, 'latex_table.txt')
            with open(latex_path, 'w') as f:
                f.write("\\begin{table}[h]\n")
                f.write("\\centering\n")
                f.write("\\caption{Model Performance Across SNR Levels}\n")
                f.write("\\label{tab:snr_performance}\n")
                f.write("\\begin{tabular}{|c|c|c|c|c|c|}\n")
                f.write("\\hline\n")
                f.write("SNR (dB) & Accuracy & F1-Score & AM Accuracy & AM F1 & Samples \\\\\n")
                f.write("\\hline\n")
                
                for _, row in df.iterrows():
                    f.write(f"{row['snr_level']} & {row['accuracy']:.3f} & {row['f1_score']:.3f} & "
                           f"{row['am_accuracy']:.3f} & {row['am_f1']:.3f} & {row['samples']} \\\\\n")
                
                f.write("\\hline\n")
                f.write("\\end{tabular}\n")
                f.write("\\end{table}\n")
            
            self.logger.info(f"Saved LaTeX table to {latex_path}")
            
        except Exception as e:
            self.logger.error(f"Error creating LaTeX table: {e}")
    
    def _create_summary_report(self):
        """Create summary report"""
        try:
            valid_results = [r for r in self.results if 'error' not in r]
            
            if not valid_results:
                return
            
            df = pd.DataFrame(valid_results)
            
            summary_path = os.path.join(self.output_dir, 'snr_summary.txt')
            with open(summary_path, 'w') as f:
                f.write("SNR PERFORMANCE ANALYSIS SUMMARY\n")
                f.write("=" * 50 + "\n\n")
                
                f.write("Overall Performance:\n")
                f.write(f"- Best SNR level: {df.loc[df['accuracy'].idxmax(), 'snr_level']} dB "
                       f"(Accuracy: {df['accuracy'].max():.4f})\n")
                f.write(f"- Worst SNR level: {df.loc[df['accuracy'].idxmin(), 'snr_level']} dB "
                       f"(Accuracy: {df['accuracy'].min():.4f})\n")
                f.write(f"- Average accuracy: {df['accuracy'].mean():.4f}\n")
                f.write(f"- Standard deviation: {df['accuracy'].std():.4f}\n\n")
                
                f.write("AM Signal Performance:\n")
                f.write(f"- Best AM SNR level: {df.loc[df['am_accuracy'].idxmax(), 'snr_level']} dB "
                       f"(AM Accuracy: {df['am_accuracy'].max():.4f})\n")
                f.write(f"- Worst AM SNR level: {df.loc[df['am_accuracy'].idxmin(), 'snr_level']} dB "
                       f"(AM Accuracy: {df['am_accuracy'].min():.4f})\n")
                f.write(f"- Average AM accuracy: {df['am_accuracy'].mean():.4f}\n\n")
                
                f.write("Performance Trends:\n")
                if len(df) > 1:
                    # Calculate trend
                    snr_trend = np.polyfit(df['snr_level'], df['accuracy'], 1)
                    f.write(f"- Overall accuracy trend: {snr_trend[0]:.4f} per dB\n")
                    
                    am_trend = np.polyfit(df['snr_level'], df['am_accuracy'], 1)
                    f.write(f"- AM accuracy trend: {am_trend[0]:.4f} per dB\n")
                
                f.write("\nDetailed Results:\n")
                for _, row in df.iterrows():
                    f.write(f"SNR {row['snr_level']} dB: Accuracy={row['accuracy']:.4f}, "
                           f"AM Accuracy={row['am_accuracy']:.4f}, Samples={row['samples']}\n")
            
            self.logger.info(f"Saved summary report to {summary_path}")
            
        except Exception as e:
            self.logger.error(f"Error creating summary report: {e}")

def main():
    """Main function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Configuration
    model_path = "results/models/best_model.h5"
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    # Check if model exists
    if not os.path.exists(model_path):
        logging.error(f"Model not found at {model_path}")
        return
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        logging.error(f"Dataset not found at {dataset_path}")
        return
    
    # Create evaluator and run evaluation
    evaluator = SNREvaluator(model_path, dataset_path, output_dir)
    evaluator.evaluate_all_snr_levels()

if __name__ == "__main__":
    main() 