import pytest
from pathlib import Path
import json
import tempfile
import shutil
from src.data_loader import DataLoader
from src.code_summarizer import CodeSample

@pytest.fixture
def temp_dataset_dir():
    """Fixture for temporary dataset directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_path = Path(tmpdir)
        for lang in ['python', 'java']:
            lang_dir = base_path / lang
            lang_dir.mkdir()
            
            with open(lang_dir / 'test.jsonl', 'w') as f:
                samples = [
                    {
                        'code': 'def test():\n    return True',
                        'docstring': 'Test function that returns True',
                        'language': lang
                    },
                    {
                        'code': 'class TestClass:\n    def method(self):\n        pass',
                        'docstring': 'Test class with a method',
                        'language': lang
                    }
                ]
                for sample in samples:
                    f.write(json.dumps(sample) + '\n')
        
        yield base_path

@pytest.fixture
def data_loader(temp_dataset_dir):
    """Fixture for DataLoader instance"""
    return DataLoader(base_path=str(temp_dataset_dir))

class TestDataLoader:
    def test_init(self, temp_dataset_dir):
        """Test DataLoader initialization"""
        loader = DataLoader(base_path=str(temp_dataset_dir))
        assert loader.base_path == Path(temp_dataset_dir)
        assert loader.supported_languages == {'python', 'java'}

    def test_validate_data_directory(self, temp_dataset_dir):
        """Test data directory validation"""
        DataLoader(base_path=str(temp_dataset_dir))

        with pytest.raises(FileNotFoundError):
            DataLoader(base_path="nonexistent_dir")

    def test_calculate_complexity(self, data_loader):
        """Test code complexity calculation"""
        simple_code = "def test():\n    return True"
        assert data_loader._calculate_complexity(simple_code, "python") == 1

        complex_code = """
class TestClass:
    def __init__(self):
        self.value = 0
    
    async def process(self):
        try:
            for i in range(10):
                if i % 2 == 0:
                    yield i
        except Exception:
            pass
        """
        complexity = data_loader._calculate_complexity(complex_code, "python")
        assert complexity > 1
        assert complexity <= 5

    def test_validate_sample(self, data_loader):
        """Test sample validation"""
        assert data_loader._validate_sample(
            "def test():\n    return True\n" * 5,  
            "Test function description"
        )
        
        assert not data_loader._validate_sample("", "description")  
        assert not data_loader._validate_sample("code", "") 
        
        long_code = "def test():\n    pass\n" * 101
        assert not data_loader._validate_sample(long_code, "description")

    def test_load_samples(self, data_loader):
        """Test loading samples"""
        python_samples = data_loader.load_samples('python', num_samples=2)
        assert len(python_samples) > 0
        assert all(isinstance(sample, CodeSample) for sample in python_samples)
        assert all(sample.language == 'python' for sample in python_samples)
        
        java_samples = data_loader.load_samples('java', num_samples=2)
        assert len(java_samples) > 0
        assert all(isinstance(sample, CodeSample) for sample in java_samples)
        assert all(sample.language == 'java' for sample in java_samples)
        
        with pytest.raises(ValueError):
            data_loader.load_samples('invalid_language', num_samples=1)

    def test_get_similar_examples(self, data_loader):
        """Test getting similar examples"""
        sample = CodeSample(
            code="def test():\n    return True",
            reference_summary="Test function",
            language="python",
            complexity=1
        )

        similar = data_loader.get_similar_examples(sample, num_examples=2)
        assert len(similar) <= 2
        assert all(isinstance(s, CodeSample) for s in similar)
        assert all(s.language == sample.language for s in similar)

    def test_save_and_load_samples(self, data_loader, temp_dataset_dir):
        """Test saving and loading samples"""
        samples = data_loader.load_samples('python', num_samples=2)
        
        save_path = temp_dataset_dir / 'saved_samples.json'
        data_loader.save_samples(samples, str(save_path))
        
        loaded_samples = data_loader.load_saved_samples(str(save_path))
        
        assert len(loaded_samples) == len(samples)
        assert all(isinstance(s, CodeSample) for s in loaded_samples)
        
        for original, loaded in zip(samples, loaded_samples):
            assert original.code == loaded.code
            assert original.reference_summary == loaded.reference_summary
            assert original.language == loaded.language
            assert original.complexity == loaded.complexity

    def test_caching(self, data_loader):
        """Test sample caching"""
        samples1 = data_loader.load_samples('python', num_samples=2, cache=True)
        
        samples2 = data_loader.load_samples('python', num_samples=2, cache=True)
        
        assert len(samples1) == len(samples2)
        assert all(s1.code == s2.code for s1, s2 in zip(samples1, samples2))
        
        samples3 = data_loader.load_samples('python', num_samples=2, cache=False)
        assert len(samples3) == len(samples1)