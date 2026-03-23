# Code Summarization Evaluation

This project evaluates the performance of Large Language Models (GPT-4, GPT-3.5, and Claude-3-Opus) in generating accurate code summaries for Python and Java code.

## Project Structure

```
code_summarization/
├── .env                 # Environment variables
├── requirements.txt     # Project dependencies
├── src/                # Source code
├── tests/             # Test files
├── data/              # Dataset directory
├── results/           # Output directory
└── main.py            # Main execution file
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd code_summarization
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables in `.env`:
```
OPENAI_API_KEY=your-openai-key
ANTHROPIC_API_KEY=your-anthropic-key
```

5. Download the CodeXGLUE dataset:
```bash
python scripts/download_dataset.py
```

## Usage

Run the main evaluation:
```bash
python main.py --samples 100
```

Options:
- `--samples`: Number of samples per language (default: 100)
- `--config`: Path to configuration file (default: config.yaml)

## Testing

Run tests:
```bash
pytest tests/
```

## Results

Results are saved in the `results/` directory:
- `exports/`: CSV files with detailed results
- `plots/`: Visualization plots
- `reports/`: Analysis reports

## Components

1. **CodeSummarizer**: Handles code summary generation using different LLMs
2. **DataLoader**: Manages dataset loading and preprocessing
3. **ResultAnalyzer**: Analyzes and visualizes results
4. **Utils**: Utility functions for logging, file operations, etc.

## Configuration

The project uses a YAML configuration file (`config.yaml`) for model and data settings:
```yaml
model_settings:
For Gpt-4:
  max_tokens: 100
  temperature: 0.1
For Claude, GPT-3.5:
  max_tokens: 100
  temperature: 0.1
data_settings:
  min_lines: 10
  max_lines: 100
```

## Metrics

- BLEU Score (0-100): Measures textual similarity
- SBED Score (0-100): Measures semantic similarity
- Generation Time: Summary generation latency

## Contributing