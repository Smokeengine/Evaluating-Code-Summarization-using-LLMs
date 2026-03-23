import os
import time
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
from dataclasses import dataclass
from tqdm import tqdm
import openai
from anthropic import Anthropic
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from .examples_data import get_examples_for_language, CodeSample

# Load environment variables
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('code_summarization.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

@dataclass
class CodeSample:
    """Class for storing code samples and their metadata"""
    code: str
    reference_summary: str
    language: str
    complexity: int  
    file_path: Optional[str] = None

class ModelConfig:
    """Configuration for different LLM models"""
    def __init__(self):
        self.MODELS = {
            "GPT-3.5": "gpt-3.5-turbo",
            "GPT-4": "gpt-4-turbo",
            "Claude": "claude-3-opus-20240229"
        }

        if self.MODELS == "GPT-4":
            self.TEMPERATURE = 0.05
            self.MAX_TOKENS = 150
        else:
            self.TEMPERATURE = 0.1
            self.MAX_TOKENS = 100
        self.MAX_EXAMPLES = 5  

class CodeSummarizer:
    def __init__(self):
        """Initialize the summarizer with API keys and verify data"""
        self.openai_client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.anthropic_client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model_config = ModelConfig()
        self.sentence_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.smoothing = SmoothingFunction().method4
        self.verify_training_data()
        logger.info("CodeSummarizer initialized successfully")

    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        logger.info("Successfully downloaded NLTK resources")
    except Exception as e:
        logger.error(f"Error downloading NLTK resources: {str(e)}")
        raise
 

    def verify_training_data(self):
        """Verify training data format and availability"""
        for language in ['python', 'java']:
            train_path = Path(f"data/codexglue/{language}/train.jsonl")
            if train_path.exists():
                try:
                    with open(train_path, 'r', encoding='utf-8') as f:
                        for i, line in enumerate(f):
                            if i >= 3:  
                                break
                            data = json.loads(line)
                            if not all(key in data for key in ['code', 'docstring']):
                                logger.error(f"Invalid format in {language} training data")
                            else:
                                logger.info(f"Verified {language} training data format")
                except Exception as e:
                    logger.error(f"Error reading {language} training data: {e}")
            else:
                logger.error(f"Training data not found for {language}")

    def preprocess_code(self, code: str) -> str:
        """Remove comments and normalize whitespace"""
        try:
            lines = []
            in_multiline_comment = False
            
            for line in code.split('\n'):
                # Handle multi-line comments
                if '/*' in line:
                    in_multiline_comment = True
                    line = line[:line.index('/*')]
                if '*/' in line:
                    in_multiline_comment = False
                    line = line[line.index('*/') + 2:]
                if in_multiline_comment:
                    continue
                
                # Remove inline comments
                if '#' in line:
                    line = line[:line.index('#')]
                if '//' in line:
                    line = line[:line.index('//')]
                
                if line.strip():
                    lines.append(line.rstrip())
            
            return '\n'.join(lines)
        except Exception as e:
            logger.error(f"Error preprocessing code: {str(e)}")
            raise

    def generate_zero_shot_prompt(self, code: str, language: str) -> str:
        """Generate an optimized zero-shot prompt with clear instructions"""
        return f"""As an expert {language} developer, create a technical summary of the following code. 
        Focus on these key aspects in order of importance:

        1. Primary Purpose: What is the main functionality or purpose?
        2. Key Components: What are the essential methods/classes/functions?
        3. Technical Details: Important parameters, return values, or algorithms used
        4. Implementation Notes: Any notable patterns, optimizations, or error handling

        Code to summarize:
        ```{language}
        {code}
        ```

        Format your response as a concise, technical summary using correct terminology.
        Start with the main purpose, then provide additional technical details if significant."""

    def generate_few_shot_prompt(self, code: str, examples: List[CodeSample], language: str) -> str:
        """Generate an optimized few-shot prompt with carefully selected examples"""
        prompt = f"""As an expert {language} developer, analyze code examples and create similar technical summaries.

        Example Format:
        1. Main functionality (one sentence)
        2. Key technical components
        3. Important implementation details

        Examples:
        """
        # Add examples with increasing complexity
        for i, example in enumerate(examples, 1):
            prompt += f"""
            Example {i} Code:
            ```{language}
            {example.code}
            ```
            Technical Summary: {example.reference_summary}
            
            Key Elements in Summary:
            - Clear statement of purpose
            - Technical terminology
            - Essential implementation details
            """

        prompt += f"""
        Now, using the same style and format, create a technical summary for this code:
        ```{language}
        {code}
        ```

        Follow these guidelines:
        1. Start with the primary purpose
        2. Use precise technical terminology
        3. Include important implementation details
        4. Keep it concise but technically complete"""

        return prompt

    def get_gpt_summary(self, code: str, model: str, prompt: str) -> Tuple[str, float]:
        """Get summary from GPT models"""
        try:
            start_time = time.time()
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.model_config.MAX_TOKENS,
                temperature=self.model_config.TEMPERATURE
            )
            generation_time = time.time() - start_time
            return response.choices[0].message.content.strip(), generation_time
        except Exception as e:
            logger.error(f"Error getting GPT summary: {str(e)}")
            raise

    def get_claude_summary(self, code: str, prompt: str) -> Tuple[str, float]:
        """Get summary from Claude model"""
        try:
            start_time = time.time()
            response = self.anthropic_client.messages.create(
                model=self.model_config.MODELS["Claude"],
                max_tokens=self.model_config.MAX_TOKENS,
                temperature=self.model_config.TEMPERATURE,
                messages=[{"role": "user", "content": prompt}]
            )
            generation_time = time.time() - start_time
            return response.content[0].text.strip(), generation_time
        except Exception as e:
            logger.error(f"Error getting Claude summary: {str(e)}")
            raise


    def process_sample(self, sample: CodeSample, examples: Optional[List[CodeSample]] = None) -> List[Dict]:
        """Process a single code sample using both zero-shot and few-shot approaches"""
        results = []
        preprocessed_code = self.preprocess_code(sample.code)

        # Zero-shot processing
        try:
            logger.info(f"Starting zero-shot processing for {sample.language}")
            zero_shot_results = self._process_zero_shot(preprocessed_code, sample)
            results.extend(zero_shot_results)
            logger.info(f"Completed zero-shot processing for {sample.language}")
        except Exception as e:
            logger.error(f"Error in zero-shot processing: {str(e)}")

        # Few-shot processing
        try:
            logger.info(f"Starting few-shot processing for {sample.language}")
            if examples is None:
                examples = self.get_training_examples(sample.language)
                
            if examples:
                few_shot_results = self._process_few_shot(preprocessed_code, sample, examples)
                results.extend(few_shot_results)
                logger.info(f"Completed few-shot processing for {sample.language}")
            else:
                logger.warning(f"No examples available for few-shot processing of {sample.language}")
        except Exception as e:
            logger.error(f"Error in few-shot processing: {str(e)}")
        
        return results


    def _process_zero_shot(self, preprocessed_code: str, sample: CodeSample) -> List[Dict]:
        """Handle zero-shot processing for all models"""
        results = []
        prompt = self.generate_zero_shot_prompt(preprocessed_code, sample.language)

        for model_name, model_id in self.model_config.MODELS.items():
            try:
                if model_name == "Claude":
                    summary, time_taken = self.get_claude_summary(preprocessed_code, prompt)
                else:
                    summary, time_taken = self.get_gpt_summary(preprocessed_code, model_id, prompt)

                results.append({
                    'language': sample.language,
                    'model': model_name,
                    'prompt_type': 'zero-shot',
                    'bleu_score': self.calculate_bleu(sample.reference_summary, summary),
                    'sbed_score': self.calculate_sbed(sample.reference_summary, summary),
                    'generation_time': time_taken,
                    'reference_summary': sample.reference_summary,
                    'generated_summary': summary
                })
                logger.info(f"Zero-shot processing completed for {model_name}")
            except Exception as e:
                logger.error(f"Error in zero-shot processing with {model_name}: {str(e)}")

        return results

    def _process_few_shot(self, preprocessed_code: str, sample: CodeSample, examples: List[CodeSample]) -> List[Dict]:
        """Handle few-shot processing for all models"""
        results = []
        prompt = self.generate_few_shot_prompt(preprocessed_code, examples, sample.language)

        for model_name, model_id in self.model_config.MODELS.items():
            try:
                if model_name == "Claude":
                    summary, time_taken = self.get_claude_summary(preprocessed_code, prompt)
                else:
                    summary, time_taken = self.get_gpt_summary(preprocessed_code, model_id, prompt)

                results.append({
                    'language': sample.language,
                    'model': model_name,
                    'prompt_type': 'few-shot',
                    'bleu_score': self.calculate_bleu(sample.reference_summary, summary),
                    'sbed_score': self.calculate_sbed(sample.reference_summary, summary),
                    'generation_time': time_taken,
                    'reference_summary': sample.reference_summary,
                    'generated_summary': summary
                })
                logger.info(f"Few-shot processing completed for {model_name}")
            except Exception as e:
                logger.error(f"Error in few-shot processing with {model_name}: {str(e)}")

        return results

   

    def _calculate_complexity(self, code: str) -> int:
        """Calculate code complexity score"""
        score = 1
        lines = code.splitlines()
        
        if len(lines) > 30: score += 1
        if len(lines) > 50: score += 1
        if 'class' in code: score += 1
        if any(kw in code for kw in ['try', 'except', 'finally']): score += 1
        
        return min(score, 5)

    def _create_result_entry(self, sample: CodeSample, model: str, prompt_type: str, 
                           summary: str, time_taken: float) -> Dict:
        """Create a standardized result entry"""
        return {
            'language': sample.language,
            'model': model,
            'prompt_type': prompt_type,
            'bleu_score': self.calculate_bleu(sample.reference_summary, summary),
            'sbed_score': self.calculate_sbed(sample.reference_summary, summary),
            'generation_time': time_taken,
            'reference_summary': sample.reference_summary,
            'generated_summary': summary
        }

    def calculate_bleu(self, reference: str, candidate: str) -> float:
        """Calculate BLEU score between a reference and a candidate summary."""
        try:
    
            reference = reference.lower().strip()
            candidate = candidate.lower().strip()

            try:
                from nltk.tokenize import word_tokenize
                reference_tokens = word_tokenize(reference)
                candidate_tokens = word_tokenize(candidate)
            except:
                reference_tokens = reference.split()
                candidate_tokens = candidate.split()

            # Calculate BLEU score with smoothing and scale to 0–100
            bleu_score = sentence_bleu(
                [reference_tokens], 
                candidate_tokens, 
                smoothing_function=self.smoothing
            ) * 100

            return bleu_score
        except Exception as e:
            logger.error(f"Error calculating BLEU score: {str(e)}")
            return 0.0

    def _preprocess_summary(self, text: str) -> str:
        """Preprocess summary text for better comparison"""

        tokens = word_tokenize(text.lower())
        
        tokens = [token for token in tokens if token not in self.stop_words and token.isalnum()]
        
        return ' '.join(tokens)



    def calculate_sbed(self, reference: str, candidate: str) -> float:
        """Calculate SBED score"""
        try:
            reference_embedding = self.sentence_model.encode([reference])[0]
            candidate_embedding = self.sentence_model.encode([candidate])[0]
            similarity = np.dot(reference_embedding, candidate_embedding) / (
                np.linalg.norm(reference_embedding) * np.linalg.norm(candidate_embedding)
            )
            return (1 - similarity) * 100
        except Exception as e:
            logger.error(f"Error calculating SBED score: {str(e)}")
            raise

    def get_training_examples(self, language: str) -> List[CodeSample]:
        """Get examples for few-shot prompting"""
        try:
            # Get examples from examples_data.py
            examples = get_examples_for_language(
                language=language,
                num_examples=self.model_config.MAX_EXAMPLES
            )
            logger.info(f"Loaded {len(examples)} examples for {language}")
            return examples
        except Exception as e:
            logger.error(f"Error loading examples for {language}: {str(e)}")
            return []