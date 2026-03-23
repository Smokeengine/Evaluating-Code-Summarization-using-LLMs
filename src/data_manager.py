# src/data_manager.py
import json
from pathlib import Path
from typing import List, Optional
import logging
from .code_summarizer import CodeSample

logger = logging.getLogger(__name__)

class ExampleManager:
    """Manages example code samples for few-shot prompting"""
    
    def __init__(self, base_path: str = "data/codexglue"):
        self.base_path = Path(base_path)
        self._load_examples()
    
    def _load_examples(self) -> None:
        """Load and cache example code samples"""
        self.examples = {'python': [], 'java': []}
        
        for language in ['python', 'java']:
            example_path = self.base_path / language / "train.jsonl"
            if not example_path.exists():
                logger.warning(f"No training examples found for {language}")
                continue
                
            try:
                with open(example_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        data = json.loads(line)
                        sample = CodeSample(
                            code=data['code'],
                            reference_summary=data['docstring'],
                            language=language,
                            complexity=self._calculate_complexity(data['code'])
                        )
                        self.examples[language].append(sample)
                        
                logger.info(f"Loaded {len(self.examples[language])} examples for {language}")
                
            except Exception as e:
                logger.error(f"Error loading examples for {language}: {str(e)}")
    
    def get_examples(self, target: CodeSample, num_examples: int = 3) -> List[CodeSample]:
        """Retrieve relevant examples for few-shot prompting"""
        if not self.examples.get(target.language):
            logger.warning(f"No examples available for {target.language}")
            return []
            
        matching_examples = [
            ex for ex in self.examples[target.language]
            if abs(ex.complexity - target.complexity) <= 1
        ]
        
        selected = matching_examples[:num_examples]
        
        return selected

    @staticmethod
    def _calculate_complexity(code: str) -> int:
        """Calculate code complexity score"""
        score = 1
        lines = code.splitlines()
        
        if len(lines) > 30: score += 1
        if len(lines) > 50: score += 1
        if 'class' in code: score += 1
        if any(kw in code for kw in ['try', 'except', 'finally']): score += 1
        
        return min(score, 5)