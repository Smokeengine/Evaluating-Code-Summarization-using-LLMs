import pytest
import asyncio
from unittest.mock import Mock, patch
import numpy as np
from src.code_summarizer import CodeSummarizer, CodeSample, ModelConfig

@pytest.fixture
def code_summarizer():
    """Fixture for CodeSummarizer instance"""
    return CodeSummarizer()

@pytest.fixture
def sample_code():
    """Fixture for sample code"""
    return 
def calculate_average(numbers):
    """Calculate the average of a list of numbers."""
    if not numbers:
        return 0
    return sum(numbers) / len(numbers)


@pytest.fixture
def code_sample():
    """Fixture for CodeSample instance"""
    return CodeSample(
        code="def add(a, b):\n    return a + b",
        reference_summary="Adds two numbers and returns the result",
        language="python",
        complexity=1
    )

class TestCodeSummarizer:
    def test_init(self):
        """Test initialization of CodeSummarizer"""
        summarizer = CodeSummarizer()
        assert summarizer.model_config is not None
        assert summarizer.smoothing is not None
        assert summarizer.sentence_model is not None

    def test_preprocess_code(self, code_summarizer, sample_code):
        """Test code preprocessing"""
        processed = code_summarizer.preprocess_code(sample_code)
        assert '"""Calculate' not in processed
        assert 'def calculate_average' in processed
        assert 'return sum(numbers)' in processed

    def test_generate_zero_shot_prompt(self, code_summarizer, sample_code):
        """Test zero-shot prompt generation"""
        prompt = code_summarizer.generate_zero_shot_prompt(sample_code, "python")
        assert "following python code" in prompt.lower()
        assert sample_code in prompt
        assert "main purpose" in prompt.lower()

    @pytest.mark.asyncio
    async def test_get_gpt_summary(self, code_summarizer, sample_code):
        """Test GPT summary generation"""
        with patch('openai.OpenAI') as mock_openai:
            mock_response = Mock()
            mock_response.choices = [Mock(message=Mock(content="Test summary"))]
            mock_openai.return_value.chat.completions.create.return_value = mock_response
            
            summary, time = await code_summarizer.get_gpt_summary(
                sample_code,
                code_summarizer.model_config.GPT4_MODEL,
                "Test prompt"
            )
            
            assert summary == "Test summary"
            assert isinstance(time, float)

    @pytest.mark.asyncio
    async def test_get_claude_summary(self, code_summarizer, sample_code):
        """Test Claude summary generation"""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_response = Mock()
            mock_response.content = [Mock(text="Test summary")]
            mock_anthropic.return_value.messages.create.return_value = mock_response
            
            summary, time = await code_summarizer.get_claude_summary(
                sample_code,
                "Test prompt"
            )
            
            assert summary == "Test summary"
            assert isinstance(time, float)

    def test_calculate_bleu(self, code_summarizer):
        """Test BLEU score calculation"""
        reference = "This is a test reference"
        candidate = "This is a test"
        score = code_summarizer.calculate_bleu(reference, candidate)
        assert isinstance(score, float)
        assert 0 <= score <= 100

    def test_calculate_sbed(self, code_summarizer):
        """Test SBED score calculation"""
        reference = "This is a test reference"
        candidate = "This is a different text"
        score = code_summarizer.calculate_sbed(reference, candidate)
        assert isinstance(score, float)
        assert 0 <= score <= 100

    @pytest.mark.asyncio
    async def test_process_sample(self, code_summarizer, code_sample):
        """Test sample processing"""
        with patch.object(code_summarizer, 'get_gpt_summary') as mock_gpt, \
             patch.object(code_summarizer, 'get_claude_summary') as mock_claude:
                
            mock_gpt.return_value = ("GPT summary", 0.1)
            mock_claude.return_value = ("Claude summary", 0.1)
            
            results = await code_summarizer.process_sample(code_sample)
            
            assert isinstance(results, list)
            assert len(results) > 0
            for result in results:
                assert 'model' in result
                assert 'bleu_score' in result
                assert 'sbed_score' in result

    def test_model_config(self):
        """Test ModelConfig initialization"""
        config = ModelConfig()
        assert config.GPT4_MODEL == "gpt-4-1106-preview"
        assert config.TEMPERATURE == 0.1
        assert config.MAX_TOKENS == 100

    def test_code_sample_validation(self):
        """Test CodeSample validation"""
        with pytest.raises(ValueError):
            CodeSample(
                code="",
                reference_summary="test",
                language="python",
                complexity=1
            )
        
        with pytest.raises(ValueError):
            CodeSample(
                code="test",
                reference_summary="test",
                language="python",
                complexity=6  
            )