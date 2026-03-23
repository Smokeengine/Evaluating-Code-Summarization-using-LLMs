import pytest
import asyncio
import os
from pathlib import Path
import tempfile
from unittest.mock import patch, MagicMock
import pandas as pd
from src.code_summarizer import CodeSummarizer, CodeSample
from src.data_loader import DataLoader
from src.result_analyzer import ResultAnalyzer
from src.utils import ConfigurationManager
import main

@pytest.fixture
def temp_project_dir():
    """Fixture for temporary project directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        original_dir = os.getcwd()
        os.chdir(tmpdir)
        
        Path('data/codexglue/python').mkdir(parents=True)
        Path('data/codexglue/java').mkdir(parents=True)
        Path('results').mkdir()

        for lang in ['python', 'java']:
            with open(f'data/codexglue/{lang}/test.jsonl', 'w') as f:
                f.write('{"code": "def test(): pass", "docstring": "Test function"}\\n')
        
        yield Path(tmpdir)
        os.chdir(original_dir)

@pytest.fixture
def mock_environment():
    """Fixture for environment variables"""
    with patch.dict(os.environ, {
        'OPENAI_API_KEY': 'test_key',
        'ANTHROPIC_API_KEY': 'test_key'
    }):
        yield

@pytest.mark.asyncio
async def test_process_samples():
    """Test sample processing functionality"""
    summarizer = CodeSummarizer()
    sample = CodeSample(
        code="def test(): pass",
        reference_summary="Test function",
        language="python",
        complexity=1
    )
    
    config = ConfigurationManager()
    
    with patch.object(summarizer, 'get_gpt_summary', return_value=("Test summary", 0.1)), \
         patch.object(summarizer, 'get_claude_summary', return_value=("Test summary", 0.1)):
        results = await main.process_samples(summarizer, [sample], config)
        
        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(r, dict) for r in results)

@pytest.mark.asyncio
async def test_main_execution(temp_project_dir, mock_environment):
    """Test main execution flow"""
    with patch('src.code_summarizer.CodeSummarizer') as mock_summarizer, \
         patch('src.data_loader.DataLoader') as mock_loader, \
         patch('src.result_analyzer.ResultAnalyzer') as mock_analyzer:

        mock_loader.return_value.load_samples.return_value = [
            CodeSample("def test(): pass", "Test function", "python", 1)
        ]
        
        mock_summarizer.return_value.process_sample.return_value = [{
            'language': 'python',
            'model': 'GPT-4',
            'prompt_type': 'zero-shot',
            'bleu_score': 80.0,
            'sbed_score': 20.0,
            'generation_time': 0.5,
            'summary': 'Test summary'
        }]

        await main.main()
        
        mock_summarizer.assert_called_once()
        mock_loader.assert_called_once()
        mock_analyzer.assert_called_once()

        assert Path('results/exports').exists()
        assert len(list(Path('results/exports').glob('*.csv'))) > 0

def test_argument_parsing():
    """Test command line argument parsing"""
    with patch('sys.argv', ['main.py', '--samples', '50']):
        with patch('asyncio.run'):
            main.main()

@pytest.mark.asyncio
async def test_error_handling(temp_project_dir, mock_environment):
    """Test error handling in main execution"""
    with patch.dict(os.environ, {'OPENAI_API_KEY': ''}), \
         pytest.raises(Exception):
        await main.main()
    
    with patch('src.data_loader.DataLoader.load_samples', 
              side_effect=FileNotFoundError):
        with pytest.raises(Exception):
            await main.main()

@pytest.mark.asyncio
async def test_results_generation(temp_project_dir, mock_environment):
    """Test complete results generation pipeline"""
    with patch('src.code_summarizer.CodeSummarizer') as mock_summarizer, \
         patch('src.data_loader.DataLoader') as mock_loader, \
         patch('src.result_analyzer.ResultAnalyzer') as mock_analyzer:
        
        mock_loader.return_value.load_samples.return_value = [
            CodeSample("def test(): pass", "Test function", "python", 1)
        ]
        
        mock_summarizer.return_value.process_sample.return_value = [{
            'language': 'python',
            'model': 'GPT-4',
            'prompt_type': 'zero-shot',
            'bleu_score': 80.0,
            'sbed_score': 20.0,
            'generation_time': 0.5,
            'summary': 'Test summary'
        }]
        
        await main.main()
        
        results_dir = Path('results')
        assert results_dir.exists()
        assert (results_dir / 'exports').exists()
        assert (results_dir / 'plots').exists()
        assert (results_dir / 'reports').exists()