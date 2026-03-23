import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore
from pathlib import Path
import logging
from datetime import datetime
import json

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/result_analyzer.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class ResultAnalyzer:
    """Class for analyzing and visualizing code summarization results"""
    
    def __init__(self, results_df: pd.DataFrame):
        """
        Initialize the analyzer with results
        
        Args:
            results_df (pd.DataFrame): DataFrame containing results
        """
        self.df = results_df.copy()
        self._validate_dataframe()
        self._preprocess_data()
        
    def _validate_dataframe(self) -> None:
        """Validate that the DataFrame has required columns"""
        required_columns = [
            'language', 'model', 'prompt_type', 'bleu_score',
            'sbed_score', 'generation_time', 'reference_summary',
            'generated_summary'
        ]
        
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

    def _preprocess_data(self) -> None:
        """Preprocess the results data"""
        try:
            self.df['summary_length'] = self.df['generated_summary'].str.split().str.len()
            self.df['token_efficiency'] = self.df['bleu_score'] / self.df['summary_length']
            
            for lang in self.df['language'].unique():
                for model in self.df['model'].unique():
                    mask = (self.df['language'] == lang) & (self.df['model'] == model)
                    zero_shot = self.df[mask & (self.df['prompt_type'] == 'zero-shot')]['bleu_score'].mean()
                    few_shot = self.df[mask & (self.df['prompt_type'] == 'few-shot')]['bleu_score'].mean()
                    if zero_shot > 0:
                        self.df.loc[mask, 'relative_improvement'] = (few_shot - zero_shot) / zero_shot * 100
            
            logger.info("Data preprocessing completed successfully")
            
        except Exception as e:
            logger.error(f"Error preprocessing data: {str(e)}")
            raise

    
    def generate_summary_statistics(self) -> Dict:
        """
        Generate comprehensive summary statistics
            
        Returns:
            Dict: Summary statistics
        """
        try:
            model_stats = self.df.groupby('model').agg({
                'bleu_score': ['mean', 'std'],
                'sbed_score': ['mean', 'std'],
                'generation_time': 'mean'
            })
            
            model_stats_dict = {}
            for model in model_stats.index:
                model_stats_dict[model] = {
                    'bleu_score': {
                        'mean': float(model_stats.loc[model, ('bleu_score', 'mean')]),
                        'std': float(model_stats.loc[model, ('bleu_score', 'std')])
                    },
                    'sbed_score': {
                        'mean': float(model_stats.loc[model, ('sbed_score', 'mean')]),
                        'std': float(model_stats.loc[model, ('sbed_score', 'std')])
                    },
                    'generation_time': float(model_stats.loc[model, ('generation_time', 'mean')])
                }

            stats = {
                'overall_metrics': {
                    'avg_bleu': float(self.df['bleu_score'].mean()),
                    'avg_sbed': float(self.df['sbed_score'].mean()),
                    'avg_generation_time': float(self.df['generation_time'].mean()),
                    'total_samples': len(self.df)
                },
                'by_model': model_stats_dict,
                'by_language': {
                    lang: {
                        'bleu_score': float(group['bleu_score'].mean()),
                        'sbed_score': float(group['sbed_score'].mean())
                    }
                    for lang, group in self.df.groupby('language')
                },
                'best_performing_configs': self._get_best_configs()
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error generating summary statistics: {str(e)}")
            raise

    def generate_detailed_report(self, output_dir: str = "results/reports") -> None:
        """
        Generate a detailed analysis report
        
        Args:
            output_dir (str): Directory to save the report
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = output_path / f"analysis_report_{timestamp}.md"
            
            stats = self.generate_summary_statistics()
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("# Code Summarization Analysis Report\n\n")
                f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write("## Overall Metrics\n")
                for metric, value in stats['overall_metrics'].items():
                    if isinstance(value, float):
                        f.write(f"- {metric}: {value:.2f}\n")
                    else:
                        f.write(f"- {metric}: {value}\n")
                
                # Performance by Model
                f.write("\n## Performance by Model\n")
                f.write("| Model | BLEU Score (mean ± std) | SBED Score (mean ± std) | Generation Time |\n")
                f.write("|-------|----------------------|---------------------|----------------|\n")
                
                for model, metrics in stats['by_model'].items():
                    bleu_mean = metrics['bleu_score']['mean']
                    bleu_std = metrics['bleu_score']['std']
                    sbed_mean = metrics['sbed_score']['mean']
                    sbed_std = metrics['sbed_score']['std']
                    gen_time = metrics['generation_time']
                    
                    f.write(f"| {model} | {bleu_mean:.2f} ± {bleu_std:.2f} | "
                        f"{sbed_mean:.2f} ± {sbed_std:.2f} | {gen_time:.2f}s |\n")
                
                # Performance by Language
                f.write("\n## Performance by Language\n")
                f.write("| Language | BLEU Score | SBED Score |\n")
                f.write("|----------|------------|------------|\n")
                for lang, metrics in stats['by_language'].items():
                    f.write(f"| {lang} | {metrics['bleu_score']:.2f} | {metrics['sbed_score']:.2f} |\n")
            
            # Save statistics as JSON
            with open(output_path / f"analysis_stats_{timestamp}.json", 'w') as f:
                json.dump(stats, f, indent=2)
            
            logger.info(f"Generated detailed report at {report_path}")
            
        except Exception as e:
            logger.error(f"Error generating detailed report: {str(e)}")
            raise            


    def _get_best_configs(self) -> Dict:
        """
        Identify best performing configurations
        
        Returns:
            Dict: Best configurations by different criteria
        """
        return {
            'highest_bleu': {
                'score': float(self.df['bleu_score'].max()),
                'config': self.df.loc[self.df['bleu_score'].idxmax()].to_dict()
            },
            'lowest_sbed': {
                'score': float(self.df['sbed_score'].min()),
                'config': self.df.loc[self.df['sbed_score'].idxmin()].to_dict()
            },
            'best_efficiency': {
                'score': float(self.df['token_efficiency'].max()),
                'config': self.df.loc[self.df['token_efficiency'].idxmax()].to_dict()
            }
        }

    def plot_results(self, output_dir: str = "results/plots") -> None:
        """Generate comprehensive visualizations including both box plots and line graphs"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            plt.style.use('default')
            plt.rcParams.update({'figure.figsize': (12, 6)})

            # 1. Box plots with prompt type comparison
            self._create_boxplot('bleu_score', 'BLEU Scores', output_path)
            self._create_boxplot('sbed_score', 'SBED Scores', output_path)
            self._create_boxplot('generation_time', 'Generation Time (s)', output_path)

            # 2. Line plots showing trends
            self._create_lineplot('bleu_score', 'BLEU Score Trends', output_path)
            self._create_lineplot('sbed_score', 'SBED Score Trends', output_path)
            self._create_lineplot('generation_time', 'Generation Time Trends', output_path)

            # 3. Comparative analysis plots
            self._create_prompt_comparison_plot(output_path)
            self._create_language_comparison_plot(output_path)

            logger.info(f"Generated visualization plots in {output_dir}")

        except Exception as e:
            logger.error(f"Error generating plots: {str(e)}")
            raise

    def _create_boxplot(self, metric: str, title: str, output_path: Path) -> None:
        """Create detailed box plot with prompt type comparison"""
        plt.figure()
        sns.boxplot(data=self.df, x='model', y=metric, hue='prompt_type')
        plt.title(f'{title} by Model and Prompt Type')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_path / f'{metric}_boxplot.png')
        plt.close()

    def _create_lineplot(self, metric: str, title: str, output_path: Path) -> None:
        """Create line plot showing trends across models"""
        plt.figure()
        for prompt_type in self.df['prompt_type'].unique():
            data = self.df[self.df['prompt_type'] == prompt_type].groupby('model')[metric].mean()
            plt.plot(data.index, data.values, marker='o', label=prompt_type)
        
        plt.title(title)
        plt.xlabel('Model')
        plt.ylabel(metric.replace('_', ' ').title())
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_path / f'{metric}_lineplot.png')
        plt.close()

    def _create_prompt_comparison_plot(self, output_path: Path) -> None:
        """Create plot comparing zero-shot vs few-shot performance"""
        improvement_data = self.df.pivot_table(
            values='bleu_score',
            index='model',
            columns='prompt_type',
            aggfunc='mean'
        )
        
        plt.figure()
        improvement_data.plot(kind='bar', width=0.8)
        plt.title('Zero-shot vs Few-shot Performance Comparison')
        plt.xlabel('Model')
        plt.ylabel('BLEU Score')
        plt.legend(title='Prompt Type')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / 'prompt_comparison.png')
        plt.close()

    def _create_language_comparison_plot(self, output_path: Path) -> None:
        """Create plot comparing performance across programming languages"""
        language_data = self.df.pivot_table(
            values=['bleu_score', 'sbed_score'],
            index=['model', 'prompt_type'],
            columns='language',
            aggfunc='mean'
        )
        
        plt.figure(figsize=(14, 7))
        language_data.plot(kind='bar')
        plt.title('Performance Comparison Across Programming Languages')
        plt.xlabel('Model / Prompt Type')
        plt.ylabel('Score')
        plt.legend(title='Language / Metric')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / 'language_comparison.png')
        plt.close()

    def _create_bleu_score_plot(self, output_path: Path) -> None:
        """Generate BLEU score visualization"""
        plt.figure()
        plt.boxplot([self.df[self.df['model'] == model]['bleu_score'] 
                    for model in self.df['model'].unique()],
                   labels=self.df['model'].unique())
        plt.title('BLEU Scores by Model')
        plt.ylabel('BLEU Score')
        plt.xticks(rotation=45)
        plt.savefig(output_path / 'bleu_scores.png')
        plt.close()

    def _create_sbed_score_plot(self, output_path: Path) -> None:
        """Generate SBED score visualization"""
        plt.figure()
        plt.boxplot([self.df[self.df['model'] == model]['sbed_score']
                    for model in self.df['model'].unique()],
                   labels=self.df['model'].unique())
        plt.title('SBED Scores by Model')
        plt.ylabel('SBED Score')
        plt.xticks(rotation=45)
        plt.savefig(output_path / 'sbed_scores.png')
        plt.close()

    def _create_generation_time_plot(self, output_path: Path) -> None:
        """Generate generation time visualization"""
        plt.figure()
        plt.boxplot([self.df[self.df['model'] == model]['generation_time']
                    for model in self.df['model'].unique()],
                   labels=self.df['model'].unique())
        plt.title('Generation Time by Model')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45)
        plt.savefig(output_path / 'generation_time.png')
        plt.close()

    def _create_model_comparison_report(self, output_path: Path) -> None:
        """Generate comprehensive model comparison report"""
        summary = self.df.groupby('model').agg({
            'bleu_score': ['mean', 'std', 'min', 'max'],
            'sbed_score': ['mean', 'std', 'min', 'max'],
            'generation_time': ['mean', 'std']
        }).round(2)

        with open(output_path / 'model_comparison_report.txt', 'w') as f:
            f.write("Model Performance Comparison Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(summary.to_string())
            f.write("\n\n")
            
            f.write("\nPerformance by Programming Language\n")
            f.write("-" * 40 + "\n")
            lang_summary = self.df.groupby(['model', 'language'])['bleu_score'].mean().round(2)
            f.write(lang_summary.to_string())


    def export_results(self, output_dir: str = "results/exports") -> None:
        """
        Export processed results in various formats
        
        Args:
            output_dir (str): Directory to save exports
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            self.df.to_csv(output_path / f"full_results_{timestamp}.csv", index=False)
            
            summary_by_model = self.df.groupby('model').agg({
                'bleu_score': ['mean', 'std', 'min', 'max'],
                'sbed_score': ['mean', 'std', 'min', 'max'],
                'generation_time': ['mean', 'std']
            })
            summary_by_model.to_csv(output_path / f"summary_by_model_{timestamp}.csv")
 
            summary_by_language = self.df.groupby('language').agg({
                'bleu_score': ['mean', 'std', 'min', 'max'],
                'sbed_score': ['mean', 'std', 'min', 'max']
            })
            summary_by_language.to_csv(output_path / f"summary_by_language_{timestamp}.csv")
            
            logger.info(f"Exported results to {output_dir}")
            
        except Exception as e:
            logger.error(f"Error exporting results: {str(e)}")
            raise

    def get_best_examples(self, n: int = 5) -> pd.DataFrame:
        """
        Get the best performing examples
        
        Args:
            n (int): Number of examples to return
            
        Returns:
            pd.DataFrame: Top performing examples
        """
        try:

            best_examples = self.df.nlargest(n, 'bleu_score')[
                ['language', 'model', 'prompt_type', 'bleu_score',
                 'sbed_score', 'reference_summary', 'generated_summary']
            ]
            
            return best_examples
            
        except Exception as e:
            logger.error(f"Error getting best examples: {str(e)}")
            raise

    def save_results(self, filepath: str) -> None:
        """
        Save the analysis results to a CSV file
        
        Args:
            filepath (str): Path where the results CSV file will be saved
        """
        try:
            output_path = Path(filepath)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.df.to_csv(filepath, index=False)
            
            summary_path = output_path.parent / f"{output_path.stem}_summary.csv"
            summary_df = self.df.groupby(['model', 'language', 'prompt_type']).agg({
                'bleu_score': ['mean', 'std'],
                'sbed_score': ['mean', 'std'],
                'generation_time': 'mean'
            }).round(3)
            
            summary_df.to_csv(summary_path)
            
            logger.info(f"Full results saved to {filepath}")
            logger.info(f"Summary results saved to {summary_path}")
            
        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")
            raise