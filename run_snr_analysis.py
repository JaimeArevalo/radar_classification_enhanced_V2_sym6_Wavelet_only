#!/usr/bin/env python3
"""
SNR Analysis Pipeline
Automated pipeline for SNR analysis in radar signal classification.
"""

import os
import sys
import subprocess
import logging
import time
import json

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def run_command(command, description):
    """
    Run a command and log the result
    
    Args:
        command (str): Command to run
        description (str): Description of what the command does
    """
    logger = logging.getLogger('pipeline')
    logger.info(f"Running: {description}")
    logger.info(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info(f"✅ {description} completed successfully")
            if result.stdout:
                logger.debug(f"Output: {result.stdout}")
        else:
            logger.error(f"❌ {description} failed")
            logger.error(f"Error: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error running {description}: {e}")
        return False
    
    return True

def check_output_files():
    """Check if all required output files were created"""
    logger = logging.getLogger('pipeline')
    
    required_files = [
        "results/snr_analysis/snr_analysis.json",
        "results/snr_analysis/snr_summary.txt",
        "results/snr_analysis/snr_performance.csv",
        "results/snr_analysis/snr_performance.json",
        "results/snr_analysis/snr_vs_accuracy.png",
        "results/snr_analysis/latex_table.txt"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        logger.warning(f"Missing output files: {missing_files}")
        return False
    else:
        logger.info("✅ All required output files created successfully")
        return True

def print_summary():
    """Print summary of the analysis"""
    logger = logging.getLogger('pipeline')
    
    try:
        # Load SNR analysis results
        snr_analysis_path = "results/snr_analysis/snr_analysis.json"
        if os.path.exists(snr_analysis_path):
            with open(snr_analysis_path, 'r') as f:
                snr_analysis = json.load(f)
            
            logger.info("📊 SNR Structure Analysis Results:")
            logger.info(f"   - Total keys analyzed: {snr_analysis.get('analyzed_keys', 'N/A')}")
            logger.info(f"   - Unique SNR indices: {len(snr_analysis.get('unique_snr_indices', []))}")
            logger.info(f"   - Available SNR levels: {snr_analysis.get('snr_mapping', {})}")
        
        # Load performance results
        performance_path = "results/snr_analysis/snr_performance.csv"
        if os.path.exists(performance_path):
            import pandas as pd
            df = pd.read_csv(performance_path)
            
            logger.info("📈 SNR Performance Analysis Results:")
            logger.info(f"   - SNR levels evaluated: {len(df)}")
            if len(df) > 0:
                logger.info(f"   - Best accuracy: {df['accuracy'].max():.4f} at SNR {df.loc[df['accuracy'].idxmax(), 'snr_level']} dB")
                logger.info(f"   - Worst accuracy: {df['accuracy'].min():.4f} at SNR {df.loc[df['accuracy'].idxmin(), 'snr_level']} dB")
                logger.info(f"   - Average accuracy: {df['accuracy'].mean():.4f}")
        
        logger.info("🎯 Analysis completed successfully!")
        logger.info("📁 Results saved in: results/snr_analysis/")
        logger.info("📄 Files created:")
        logger.info("   - snr_performance.csv: Detailed metrics by SNR")
        logger.info("   - snr_vs_accuracy.png: Performance visualization")
        logger.info("   - latex_table.txt: LaTeX table for paper")
        logger.info("   - snr_summary.txt: Detailed analysis report")
        
    except Exception as e:
        logger.error(f"Error printing summary: {e}")

def main():
    """Main pipeline function"""
    setup_logging()
    logger = logging.getLogger('pipeline')
    
    start_time = time.time()
    
    logger.info("🚀 Starting SNR Analysis Pipeline")
    logger.info("=" * 50)
    
    # Step 1: Analyze SNR structure
    logger.info("STEP 1: Analyzing SNR structure in dataset...")
    success = run_command(
        "python scripts/snr_structure_analysis.py",
        "SNR structure analysis"
    )
    
    if not success:
        logger.error("❌ Pipeline failed at SNR structure analysis")
        return
    
    # Step 2: Evaluate model performance by SNR
    logger.info("STEP 2: Evaluating model performance across SNR levels...")
    success = run_command(
        "python scripts/evaluate_model_snr.py",
        "SNR model evaluation"
    )
    
    if not success:
        logger.error("❌ Pipeline failed at SNR model evaluation")
        return
    
    # Step 3: Verify outputs
    logger.info("STEP 3: Verifying output files...")
    if not check_output_files():
        logger.warning("⚠️ Some output files are missing")
    
    # Step 4: Print summary
    logger.info("STEP 4: Generating summary...")
    print_summary()
    
    # Calculate total time
    total_time = time.time() - start_time
    logger.info(f"⏱️ Total execution time: {total_time:.2f} seconds")
    
    logger.info("🎉 SNR Analysis Pipeline completed successfully!")
    logger.info("=" * 50)

if __name__ == "__main__":
    main() 