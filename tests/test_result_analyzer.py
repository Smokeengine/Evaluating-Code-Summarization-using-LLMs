import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
from datetime import datetime
from src.result_analyzer import ResultAnalyzer

@pytest.fixture
def sample_results_df():
    """Fixture for sample results DataFrame"""
    return pd.DataFrame({
        'language': ['python', 'python', 'java', 'java'] * 3,
        'model': ['GPT-4', 'GPT-3.5', 'GPT-4', 'GPT-3.5'] * 3,
        'prompt_type': ['zero-shot', 'zero-shot', 'few-shot', 'few-shot'] * 3,
        'bleu_score': np.random.uniform(0, 100, 12),
        'sbed_score': np.random.uniform(0, 100, 12),
        'generation_time': np.random.uniform(0.1, 2.0, 12),
        'reference_summary': ['Test reference'] * 12,
        'generated_summary': ['Test generation'] * 12
    })

@pytest.fixture
def result_analyzer(sample_results_df):
    """Fixture for ResultAnalyzer instance"""
    return ResultAnalyzer(sample_results_df)

@pytest.fixture
def temp_output_dir():
    """Fixture for temporary output directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)

class TestResultAnalyzer:
    def test_init(self, sample_results_df):
        """Test ResultAnalyzer initialization"""
        analyzer = ResultAnalyzer(sample_results_df)
        assert analyzer.df is not None
        assert not analyzer.df.empty
        assert 'token_efficiency' in analyzer.df.columns
        
    def test_validate_dataframe(self):
        """Test DataFrame validation"""
        invalid_df = pd.DataFrame({
            'language': ['python'],
            'model': ['GPT-4']
        })
        
        with pytest.raises(ValueError):
            ResultAnalyzer(invalid_df)

    def test_preprocess_data(self, result_analyzer):
        """Test data preprocessing"""
        assert 'summary_length' in result_analyzer.df.columns
        assert 'token_efficiency' in result_analyzer.df.columns
        assert 'relative_improvement' in result_analyzer.df.columns
        
        assert all(result_analyzer.df['summary_length'] > 0)
        assert all(result_analyzer.df['token_efficiency'] >= 0)

    def test_generate_summary_statistics(self, result_analyzer):
        """Test summary statistics generation"""
        stats = result_analyzer.generate_summary_statistics()
        
        assert 'overall_metrics' in stats
        assert 'by_model' in stats
        assert 'by_language' in stats
        assert 'best_performing_configs' in stats
        
        assert isinstance(stats['overall_metrics']['avg_bleu'], float)
        assert isinstance(stats['overall_metrics']['avg_sbed'], float)
        assert isinstance(stats['overall_metrics']['avg_generation_time'], float)

    def test_plot_results(self, result_analyzer, temp_output_dir):
        """Test results plotting"""
        result_analyzer.plot_results(str(temp_output_dir))
        
        expected_files = [
            'bleu_scores.png',
            'sbed_scores.png',
            'generation_time.png',
            'relative_improvement.png'
        ]
        
        for file in expected_files:
            assert (temp_output_dir / file).exists()

    def test_generate_detailed_report(self, result_analyzer, temp_output_dir):
        """Test detailed report generation"""
        result_analyzer.generate_detailed_report(str(temp_output_dir))
        
        report_files = list(temp_output_dir.glob("analysis_report_*.md"))
        assert len(report_files) > 0
        
        with open(report_files[0], 'r') as f:
            content = f.read()
            assert "Code Summarization Analysis Report" in content
            assert "Overall Metrics" in content
            assert "Performance by Model" in content

    def test_export_results(self, result_analyzer, temp_output_dir):
        """Test results export"""
        result_analyzer.export_results(str(temp_output_dir))
        
        assert len(list(temp_output_dir.glob("full_results_*.csv"))) > 0
        assert len(list(temp_output_dir.glob("summary_by_model_*.csv"))) > 0
        assert len(list(temp_output_dir.glob("summary_by_language_*.csv"))) > 0

    def test_get_best_examples(self, result_analyzer):
        """Test getting best examples"""
        n = 3
        best_examples = result_analyzer.get_best_examples(n)
        
        assert len(best_examples) == n
        
        assert all(best_examples.iloc[i]['bleu_score'] >= best_examples.iloc[i+1]['bleu_score'] 
                  for i in range(len(best_examples)-1))

    def test_best_performing_configs(self, result_analyzer):
        """Test identification of best performing configurations"""
        stats = result_analyzer.generate_summary_statistics()
        best_configs = stats['best_performing_configs']
        
        assert 'highest_bleu' in best_configs
        assert 'lowest_sbed' in best_configs
        assert 'best_efficiency' in best_configs
        
        assert isinstance(best_configs['highest_bleu']['score'], float)
        assert isinstance(best_configs['lowest_sbed']['score'], float)
        assert isinstance(best_configs['best_efficiency']['score'], float)

    def test_relative_improvement_calculation(self, result_analyzer):
        """Test relative improvement calculation"""
        improvements = result_analyzer.df['relative_improvement'].dropna()
        
        assert len(improvements) > 0
        
        assert all(isinstance(x, (int, float)) for x in improvements)

    def test_error_handling(self, sample_results_df):
        """Test error handling for invalid operations"""
        with pytest.raises(ValueError):
            ResultAnalyzer(pd.DataFrame())
        
        analyzer = ResultAnalyzer(sample_results_df)
        with pytest.raises(Exception):
            analyzer.plot_results('/nonexistent/directory')

    def test_statistical_analysis(self, result_analyzer):
        """Test statistical analysis methods"""
        stats = result_analyzer.generate_summary_statistics()
        assert 0 <= stats['overall_metrics']['avg_bleu'] <= 100
        assert 0 <= stats['overall_metrics']['avg_sbed'] <= 100
        assert stats['overall_metrics']['avg_generation_time'] > 0
        
        for model_stats in stats['by_model'].values():
            assert all(0 <= v <= 100 for v in model_stats['bleu_score'])
            assert all(0 <= v <= 100 for v in model_stats['sbed_score'])