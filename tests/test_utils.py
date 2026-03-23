import pytest
import os
import logging
from pathlib import Path
import json
import yaml
import tempfile
from datetime import datetime
from src.utils import (
    setup_logging,
    save_json,
    load_json,
    create_directory_structure,
    backup_results,
    load_config,
    get_project_root,
    Timer,
    clean_directory,
    validate_environment,
    ConfigurationManager
)

@pytest.fixture
def temp_dir():
    """Fixture for temporary directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)

@pytest.fixture
def sample_config(temp_dir):
    """Fixture for sample configuration file"""
    config_path = temp_dir / 'config.yaml'
    config = {
        'model_settings': {
            'max_tokens': 100,
            'temperature': 0.1
        },
        'data_settings': {
            'min_lines': 10,
            'max_lines': 100
        }
    }
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    return config_path

class TestUtils:
    def test_setup_logging(self, temp_dir):
        """Test logging setup"""
        logger = setup_logging('test_logger', log_dir=str(temp_dir))
        assert isinstance(logger, logging.Logger)
        assert len(logger.handlers) == 2  
        
        
        test_message = "Test log message"
        logger.info(test_message)
        
        log_files = list(temp_dir.glob("*.log"))
        assert len(log_files) == 1
        with open(log_files[0], 'r') as f:
            assert test_message in f.read()

    def test_json_operations(self, temp_dir):
        """Test JSON save and load operations"""
        test_data = {'key': 'value', 'number': 42}
        json_path = temp_dir / 'test.json'
        
        save_json(test_data, str(json_path))
        assert json_path.exists()
        
        loaded_data = load_json(str(json_path))
        assert loaded_data == test_data

    def test_directory_structure(self, temp_dir):
        """Test directory structure creation"""
        create_directory_structure(str(temp_dir))
        
        required_dirs = [
            'data/codexglue/python',
            'data/codexglue/java',
            'logs',
            'results/plots',
            'results/reports',
            'results/exports',
            'tests'
        ]
        
        for dir_path in required_dirs:
            assert (temp_dir / dir_path).exists()

    def test_backup_results(self, temp_dir):
        """Test results backup functionality"""
        results_dir = temp_dir / 'results'
        results_dir.mkdir()
        (results_dir / 'test.txt').write_text('test data')
        
        backup_results(str(results_dir))
        
        backups = list(temp_dir.glob('results_backup_*'))
        assert len(backups) == 1
        assert (backups[0] / 'test.txt').exists()

    def test_config_manager(self, sample_config):
        """Test configuration manager"""
        config_manager = ConfigurationManager(str(sample_config))
        
        assert config_manager.config is not None
        assert 'model_settings' in config_manager.config
        
        max_tokens = config_manager.get_setting('model_settings', 'max_tokens')
        assert max_tokens == 100
        with pytest.raises(KeyError):
            config_manager.get_setting('invalid_key')

    def test_timer(self, temp_dir):
        """Test timer context manager"""
        logger = setup_logging('timer_test', log_dir=str(temp_dir))
        
        with Timer("Test operation"):
            for _ in range(1000000):
                pass
        
        log_files = list(temp_dir.glob("*.log"))
        with open(log_files[0], 'r') as f:
            content = f.read()
            assert "Test operation completed in" in content

    def test_clean_directory(self, temp_dir):
        """Test directory cleaning"""
        (temp_dir / 'test1.txt').write_text('test')
        (temp_dir / 'test2.txt').write_text('test')
        (temp_dir / 'keep.json').write_text('keep')
        
        clean_directory(str(temp_dir), "*.txt")
        
        assert not (temp_dir / 'test1.txt').exists()
        assert not (temp_dir / 'test2.txt').exists()
        assert (temp_dir / 'keep.json').exists()

    def test_validate_environment(self, monkeypatch):
        """Test environment validation"""
        with pytest.raises(EnvironmentError):
            validate_environment()
        
        monkeypatch.setenv('OPENAI_API_KEY', 'test_key')
        monkeypatch.setenv('ANTHROPIC_API_KEY', 'test_key')
        validate_environment()  

    def test_get_project_root(self, temp_dir):
        """Test project root detection"""
        project_dir = temp_dir / 'code_summarization'
        project_dir.mkdir()
        
        os.chdir(project_dir)
        
        root = get_project_root()
        assert root.name == 'code_summarization'