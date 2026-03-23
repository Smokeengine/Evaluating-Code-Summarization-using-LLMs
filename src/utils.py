import os
import json
import logging
from typing import Any, Dict, Optional
from pathlib import Path
import yaml
from datetime import datetime
import shutil

def setup_logging(
    name: str,
    log_dir: str = "logs",
    level: int = logging.INFO
) -> logging.Logger:
    """
    Set up logging configuration
    
    Args:
        name (str): Logger name
        log_dir (str): Directory for log files
        level (int): Logging level
        
    Returns:
        logging.Logger: Configured logger
    """
    try:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
   
        logger = logging.getLogger(name)
        logger.setLevel(level)
    
        logger.handlers = []
  
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            log_path / f"{name}_{timestamp}.log"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
        
    except Exception as e:
        raise Exception(f"Error setting up logging: {str(e)}")

def save_json(data: Dict[str, Any], filepath: str, indent: int = 2) -> None:
    """
    Save data to JSON file
    
    Args:
        data (Dict[str, Any]): Data to save
        filepath (str): Output file path
        indent (int): JSON indentation level
    """
    try:
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent)
            
    except Exception as e:
        raise Exception(f"Error saving JSON: {str(e)}")

def load_json(filepath: str) -> Dict[str, Any]:
    """
    Load data from JSON file
    
    Args:
        filepath (str): Input file path
        
    Returns:
        Dict[str, Any]: Loaded data
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
            
    except Exception as e:
        raise Exception(f"Error loading JSON: {str(e)}")

def create_directory_structure(base_dir: str = ".") -> None:
    """
    Create project directory structure
    
    Args:
        base_dir (str): Base directory for the project
    """
    try:
        directories = [
            "data/codexglue/python",
            "data/codexglue/java",
            "logs",
            "results/plots",
            "results/reports",
            "results/exports",
            "tests"
        ]
        
        for directory in directories:
            Path(base_dir, directory).mkdir(parents=True, exist_ok=True)
            
    except Exception as e:
        raise Exception(f"Error creating directory structure: {str(e)}")

def backup_results(source_dir: str = "results", backup_name: Optional[str] = None) -> None:
    """
    Create a backup of results directory
    
    Args:
        source_dir (str): Source directory to backup
        backup_name (Optional[str]): Custom backup name
    """
    try:
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = backup_name or f"backup_{timestamp}"
        backup_path = source_path.parent / f"{source_path.name}_{backup_name}"
        
        shutil.copytree(source_path, backup_path)
        
    except Exception as e:
        raise Exception(f"Error creating backup: {str(e)}")

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path (str): Path to config file
        
    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        return config
        
    except Exception as e:
        raise Exception(f"Error loading config: {str(e)}")

def get_project_root() -> Path:
    """
    Get the project root directory
    
    Returns:
        Path: Project root path
    """
    current_path = Path.cwd()
    while current_path.name != "code_summarization" and current_path.parent != current_path:
        current_path = current_path.parent
    
    if current_path.name != "code_summarization":
        raise Exception("Project root not found")
        
    return current_path

class Timer:
    """Context manager for timing code execution"""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
        self.logger = logging.getLogger(__name__)
    
    def __enter__(self):
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        self.logger.info(f"{self.description} completed in {duration:.2f} seconds")

def clean_directory(directory: str, pattern: str = "*") -> None:
    """
    Clean up files in a directory matching a pattern
    
    Args:
        directory (str): Directory to clean
        pattern (str): File pattern to match
    """
    try:
        path = Path(directory)
        if not path.exists():
            return
            
        for item in path.glob(pattern):
            if item.is_file():
                item.unlink()
                
    except Exception as e:
        raise Exception(f"Error cleaning directory: {str(e)}")

def validate_environment() -> None:
    """Validate required environment variables"""
    required_vars = ['OPENAI_API_KEY', 'ANTHROPIC_API_KEY']
    
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing_vars)}"
        )

class ConfigurationManager:
    """Manager for handling project configuration"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config.yaml"
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration"""
        if not Path(self.config_path).exists():
            self.create_default_config()
        return load_config(self.config_path)
    
    def create_default_config(self) -> None:
        """Create default configuration file"""
        default_config = {
            'model_settings': {
                'max_tokens': 100,
                'temperature': 0.1,
                'retry_attempts': 3,
                'retry_delay': 2
            },
            'data_settings': {
                'min_lines': 10,
                'max_lines': 100,
                'cache_samples': True
            },
            'logging': {
                'level': 'INFO',
                'backup_count': 5
            }
        }
        
        save_json(default_config, self.config_path)
    
    def get_setting(self, *keys: str) -> Any:
        """Get a specific setting from the configuration"""
        value = self.config
        for key in keys:
            value = value.get(key)
            if value is None:
                raise KeyError(f"Configuration key not found: {'.'.join(keys)}")
        return value