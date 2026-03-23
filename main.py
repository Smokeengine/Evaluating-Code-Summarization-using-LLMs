import os
import argparse
import pandas as pd
import json
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
import logging
from datetime import datetime

from src.code_summarizer import CodeSummarizer
from src.data_loader import DataLoader
from src.result_analyzer import ResultAnalyzer
from src.data_manager import ExampleManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/main.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('main')

def setup_directories():
    """Create necessary directories for project outputs"""
    required_directories = [
        'logs',
        'results/plots',
        'results/reports',
        'results/exports',
        'data/codexglue/python',
        'data/codexglue/java'
    ]
    
    for directory in required_directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

def process_samples(summarizer: CodeSummarizer, samples: list) -> list:
    """Process code samples with both zero-shot and few-shot approaches"""
    all_results = []
    
    language_examples = {}
    for lang in set(sample.language for sample in samples):
        try:
            language_examples[lang] = summarizer.get_training_examples(lang)
            logger.info(f"Loaded {len(language_examples[lang])} examples for {lang}")
        except Exception as e:
            logger.error(f"Error loading examples for {lang}: {str(e)}")
            language_examples[lang] = []
    
    for sample in tqdm(samples, desc="Processing samples"):
        try:
            logger.info(f"Processing sample: {sample.language}")
            
            examples = language_examples.get(sample.language, [])
            
            sample_results = summarizer.process_sample(sample, examples)
            if sample_results:
                all_results.extend(sample_results)
                
        except Exception as e:
            logger.error(f"Error processing sample: {str(e)}")
            continue
    
    return all_results

def save_execution_metadata(output_dir: Path, args: argparse.Namespace, sample_count: int):
    """Save metadata about the execution run"""
    metadata = {
        'execution_timestamp': datetime.now().isoformat(),
        'samples_per_language': args.samples,
        'total_samples_processed': sample_count,
        'models_used': ['GPT-3.5', 'GPT-4', 'Claude'],
        'prompt_types': ['zero-shot', 'few-shot']
    }
    
    metadata_path = output_dir / 'execution_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

def main():
    try:
        parser = argparse.ArgumentParser(description='Code Summarization Evaluation')
        parser.add_argument('--samples', type=int, default=5,
                          help='Number of samples per language')
        args = parser.parse_args()

        setup_directories()
        load_dotenv()
        
        logger.info("Initializing components...")
        summarizer = CodeSummarizer()
        data_loader = DataLoader()
        
        logger.info(f"Loading {args.samples} samples per language...")
        python_samples = data_loader.load_samples('python', args.samples)
        java_samples = data_loader.load_samples('java', args.samples)
        all_samples = python_samples + java_samples
        
        logger.info("Processing samples...")
        results = process_samples(summarizer, all_samples)
        
        logger.info(f"Processing complete. Generated {len(results)} results")
        
        results_df = pd.DataFrame(results)
        analyzer = ResultAnalyzer(results_df)
        
        logger.info("Generating analysis outputs...")
        analyzer.plot_results()
        analyzer.generate_detailed_report()
        
        output_dir = Path('results/exports')
        output_dir.mkdir(parents=True, exist_ok=True)
        analyzer.save_results(str(output_dir / 'summarization_results.csv'))
        save_execution_metadata(output_dir, args, len(all_samples))
        
        logger.info("Evaluation completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        raise

if __name__ == "__main__":
    main()