import json
import logging
from typing import List, Optional, Dict
from pathlib import Path
from dataclasses import asdict
import numpy as np
from tqdm import tqdm
from .code_summarizer import CodeSample

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/data_loader.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class DataLoader:
    """Class for loading and managing code samples from the CodeXGLUE dataset"""
    
    def __init__(self, base_path: str = "data/codexglue"):
        """
        Initialize the DataLoader
        
        Args:
            base_path (str): Path to the CodeXGLUE dataset directory
        """
        self.base_path = Path(base_path)
        self.supported_languages = {'python', 'java'}
        self._validate_data_directory()
        self.cache = {}  
        
    def _validate_data_directory(self) -> None:
        """Validate that the data directory exists and has required structure"""
        try:
            if not self.base_path.exists():
                raise FileNotFoundError(f"Data directory not found: {self.base_path}")
            
            for lang in self.supported_languages:
                lang_dir = self.base_path / lang
                if not lang_dir.exists():
                    raise FileNotFoundError(f"Language directory not found: {lang_dir}")
                
                test_file = lang_dir / "test.jsonl"
                if not test_file.exists():
                    raise FileNotFoundError(f"Test file not found: {test_file}")
                    
            logger.info("Data directory validation successful")
            
        except Exception as e:
            logger.error(f"Data directory validation failed: {str(e)}")
            raise

    def _calculate_complexity(self, code: str, language: str) -> int:
        """
        Calculate code complexity score (1-5)
        
        Args:
            code (str): Source code
            language (str): Programming language
            
        Returns:
            int: Complexity score
        """
        score = 1
        lines = code.splitlines()
        
        # Length-based complexity
        if len(lines) > 30: score += 1
        if len(lines) > 50: score += 1
        
        # Feature-based complexity
        complexity_features = {
            'python': {
                'decorators': '@',
                'class_definition': 'class ',
                'exception_handling': 'try:',
                'comprehensions': ['for', 'in'],
                'async_features': ['async ', 'await '],
            },
            'java': {
                'class_definition': 'class ',
                'exception_handling': 'try {',
                'interfaces': 'interface ',
                'annotations': '@',
                'generics': '<',
            }
        }
        
        features = complexity_features.get(language, {})
        code_str = ' '.join(lines)
        
        feature_count = sum(
            1 for feature in features.values()
            if isinstance(feature, str) and feature in code_str
            or isinstance(feature, list) and all(f in code_str for f in feature)
        )
        
        score += min(feature_count, 2)
        
        # Cyclomatic complexity approximation
        control_structures = ['if', 'for', 'while', 'case']
        control_count = sum(code_str.count(keyword) for keyword in control_structures)
        if control_count > 5: score += 1
        
        return min(score, 5)

    def _validate_sample(self, code: str, docstring: str) -> bool:
        """
        Validate if a code sample is suitable for inclusion
        
        Args:
            code (str): Source code
            docstring (str): Reference summary
            
        Returns:
            bool: True if sample is valid
        """
        if not code or not docstring:
            return False
        
        # Check code length
        code_lines = len(code.splitlines())
        if not (10 <= code_lines <= 100):
            return False
        
        # Check docstring quality
        docstring = docstring.strip()
        if len(docstring.split()) < 5 or len(docstring.split()) > 100:
            return False
        
        return True

    def load_samples(self, language: str, num_samples: int, cache: bool = True) -> List[CodeSample]:
        """Load code samples from the dataset"""
        if language not in self.supported_languages:
            raise ValueError(f"Unsupported language: {language}")
        
        cache_key = f"{language}_{num_samples}"
        if cache and cache_key in self.cache:
            logger.info(f"Returning {num_samples} {language} samples from cache")
            return self.cache[cache_key]
        
        samples = []
        file_path = self.base_path / language / "test.jsonl"
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc=f"Loading {language} samples"):
                    if len(samples) >= num_samples:
                        break
                    
                    data = json.loads(line)
                    code = data.get('code', '').strip()
                    docstring = data.get('docstring', '').strip()
                    
                    if self._validate_sample(code, docstring):
                        samples.append(CodeSample(
                            code=code,
                            reference_summary=docstring,
                            language=language,
                            complexity=self._calculate_complexity(code, language)
                        ))
            
            if cache:
                self.cache[cache_key] = samples
                
            logger.info(f"Loaded {len(samples)} {language} samples")
            return samples
            
        except Exception as e:
            logger.error(f"Error loading samples: {str(e)}")
            raise

    def get_similar_examples(self, 
                           sample: CodeSample, 
                           num_examples: int = 4,
                           similarity_threshold: float = 0.3) -> List[CodeSample]:
        """
        Get similar code samples for few-shot prompting
        
        Args:
            sample (CodeSample): Target code sample
            num_examples (int): Number of examples to return
            similarity_threshold (float): Minimum similarity threshold
            
        Returns:
            List[CodeSample]: List of similar code samples
        """
        try:
            # Load additional samples if needed
            all_samples = self.load_samples(sample.language, 100)
            
            # Remove the target sample if it's in the loaded samples
            all_samples = [s for s in all_samples if s.code != sample.code]
            
            # Calculate complexity difference scores
            complexity_scores = [
                abs(s.complexity - sample.complexity) for s in all_samples
            ]
            
            # Calculate code length similarity
            length_scores = [
                abs(len(s.code.splitlines()) - len(sample.code.splitlines())) 
                for s in all_samples
            ]
            
            # Normalize scores
            complexity_scores = np.array(complexity_scores) / max(max(complexity_scores), 1)
            length_scores = np.array(length_scores) / max(max(length_scores), 1)
            
            # Combined similarity score (lower is better)
            similarity_scores = 0.6 * complexity_scores + 0.4 * length_scores
            
            # Get the most similar examples
            similar_indices = np.argsort(similarity_scores)[:num_examples]
            similar_samples = [all_samples[i] for i in similar_indices 
                             if similarity_scores[i] < similarity_threshold]
            
            logger.info(f"Found {len(similar_samples)} similar examples")
            return similar_samples[:num_examples]
            
        except Exception as e:
            logger.error(f"Error finding similar examples: {str(e)}")
            raise

    def save_samples(self, samples: List[CodeSample], filepath: str) -> None:
        """
        Save code samples to a JSON file
        
        Args:
            samples (List[CodeSample]): Samples to save
            filepath (str): Output file path
        """
        try:
            output_path = Path(filepath)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            samples_data = [asdict(sample) for sample in samples]
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(samples_data, f, indent=2)
                
            logger.info(f"Saved {len(samples)} samples to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving samples: {str(e)}")
            raise

    def load_saved_samples(self, filepath: str) -> List[CodeSample]:
        """
        Load code samples from a saved JSON file
        
        Args:
            filepath (str): Input file path
            
        Returns:
            List[CodeSample]: Loaded code samples
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                samples_data = json.load(f)
                
            samples = [CodeSample(**sample_dict) for sample_dict in samples_data]
            logger.info(f"Loaded {len(samples)} samples from {filepath}")
            return samples
            
        except Exception as e:
            logger.error(f"Error loading saved samples: {str(e)}")
            raise