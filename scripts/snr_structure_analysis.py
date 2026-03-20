#!/usr/bin/env python3
"""
SNR Structure Analysis Script
Analyzes the SNR structure in the HDF5 dataset keys and creates SNR mapping.
"""

import h5py
import numpy as np
import ast
import logging
import os
from collections import defaultdict
import json

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def analyze_snr_structure(dataset_path):
    """
    Analyze the SNR structure in the HDF5 dataset keys
    
    Args:
        dataset_path (str): Path to the HDF5 dataset
        
    Returns:
        dict: SNR mapping and analysis results
    """
    logger = logging.getLogger('snr_analysis')
    logger.info(f"Analyzing SNR structure in {dataset_path}")
    
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset file not found: {dataset_path}")
        return None
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            # Get all keys
            all_keys = list(f.keys())
            logger.info(f"Total keys in the HDF5 file: {len(all_keys)}")
            
            # Analyze key structure
            snr_indices = set()
            modulation_types = set()
            signal_types = set()
            key_structure = []
            
            for i, key in enumerate(all_keys[:1000]):  # Sample first 1000 keys for analysis
                try:
                    # Parse key as tuple
                    if isinstance(key, str) and '(' in key:
                        key_tuple = ast.literal_eval(key)
                    else:
                        key_tuple = key if isinstance(key, tuple) else (key,)
                    
                    # Extract components
                    if len(key_tuple) >= 4:
                        modulation = key_tuple[0]
                        signal_type = key_tuple[1]
                        param1 = key_tuple[2]
                        snr_index = key_tuple[3]
                        
                        modulation_types.add(modulation)
                        signal_types.add(signal_type)
                        snr_indices.add(snr_index)
                        
                        key_structure.append({
                            'key': key,
                            'modulation': modulation,
                            'signal_type': signal_type,
                            'param1': param1,
                            'snr_index': snr_index
                        })
                        
                except Exception as e:
                    logger.warning(f"Could not parse key {key}: {e}")
                    continue
            
            # Create SNR mapping
            snr_mapping = {}
            for snr_idx in sorted(snr_indices):
                # Mapeo cíclico: índice -> SNR dB
                snr_dB = -20 + (snr_idx % 20) * 2
                snr_mapping[snr_idx] = snr_dB
            
            # Count SNR levels
            snr_counts = defaultdict(int)
            for item in key_structure:
                snr_counts[item['snr_index']] += 1
            
            # Analysis results
            results = {
                'total_keys': len(all_keys),
                'analyzed_keys': len(key_structure),
                'unique_snr_indices': sorted(list(snr_indices)),
                'snr_mapping': snr_mapping,
                'modulation_types': sorted(list(modulation_types)),
                'signal_types': sorted(list(signal_types)),
                'snr_distribution': dict(snr_counts),
                'key_structure_sample': key_structure[:10]  # First 10 for verification
            }
            
            logger.info(f"Found {len(snr_indices)} unique SNR indices")
            logger.info(f"SNR mapping: {snr_mapping}")
            logger.info(f"Modulation types: {list(modulation_types)}")
            logger.info(f"Signal types: {list(signal_types)}")
            
            return results
            
    except Exception as e:
        logger.error(f"Error analyzing dataset: {e}")
        return None

def save_snr_summary(results, output_dir):
    """
    Save SNR analysis summary to files
    
    Args:
        results (dict): Analysis results
        output_dir (str): Output directory
    """
    logger = logging.getLogger('snr_analysis')
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON results
    json_path = os.path.join(output_dir, 'snr_analysis.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved SNR analysis to {json_path}")
    
    # Save text summary
    summary_path = os.path.join(output_dir, 'snr_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("SNR STRUCTURE ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Dataset Analysis:\n")
        f.write(f"- Total keys: {results['total_keys']}\n")
        f.write(f"- Analyzed keys: {results['analyzed_keys']}\n")
        f.write(f"- Unique SNR indices: {len(results['unique_snr_indices'])}\n\n")
        
        f.write("SNR Mapping (Index -> SNR dB):\n")
        for idx, snr_dB in results['snr_mapping'].items():
            f.write(f"  {idx} -> {snr_dB} dB\n")
        f.write("\n")
        
        f.write("SNR Distribution:\n")
        for idx, count in sorted(results['snr_distribution'].items()):
            snr_dB = results['snr_mapping'][idx]
            f.write(f"  SNR {snr_dB} dB (index {idx}): {count} samples\n")
        f.write("\n")
        
        f.write("Available SNR Levels:\n")
        snr_levels = sorted(set(results['snr_mapping'].values()))
        f.write(f"  {snr_levels}\n\n")
        
        f.write("Modulation Types:\n")
        for mod in results['modulation_types']:
            f.write(f"  - {mod}\n")
        f.write("\n")
        
        f.write("Signal Types:\n")
        for sig in results['signal_types']:
            f.write(f"  - {sig}\n")
    
    logger.info(f"Saved SNR summary to {summary_path}")

def main():
    """Main function"""
    setup_logging()
    logger = logging.getLogger('snr_analysis')
    
    # Dataset path (update this path as needed)
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found at {dataset_path}")
        logger.info("Please update the dataset_path variable in this script")
        return
    
    # Analyze SNR structure
    results = analyze_snr_structure(dataset_path)
    
    if results:
        # Save results
        output_dir = "results/snr_analysis"
        save_snr_summary(results, output_dir)
        
        logger.info("SNR structure analysis completed successfully!")
        logger.info(f"Results saved to {output_dir}/")
    else:
        logger.error("SNR structure analysis failed!")

if __name__ == "__main__":
    main() 