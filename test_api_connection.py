# test_models.py
import os
from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv
import time

def test_model(client, model_name, sample_code):
    """Test a specific model"""
    print(f"\nTesting {model_name}...")
    try:
        start_time = time.time()
        
        if "gpt" in model_name.lower():
            response = client.chat.completions.create(
                model=model_name,
                messages=[{
                    "role": "user",
                    "content": f"Summarize this code:\n{sample_code}"
                }],
                max_tokens=100
            )
            summary = response.choices[0].message.content
        else:  # Claude
            response = client.messages.create(
                model=model_name,
                messages=[{
                    "role": "user",
                    "content": f"Summarize this code:\n{sample_code}"
                }],
                max_tokens=100
            )
            summary = response.content[0].text
            
        duration = time.time() - start_time
        
        print(f"✓ Success! ({duration:.2f}s)")
        print(f"Summary: {summary}\n")
        return True
        
    except Exception as e:
        print(f"✗ Failed: {str(e)}\n")
        return False

def main():
    load_dotenv()
    
    openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    anthropic_client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
    
    sample_code = """
    def calculate_average(numbers):
        if not numbers:
            return 0
        return sum(numbers) / len(numbers)
    """
    
    print("Starting model tests...")
    results = {
        "GPT-3.5": test_model(openai_client, "gpt-3.5-turbo", sample_code),
        "GPT-4": test_model(openai_client, "gpt-4", sample_code),
        "Claude": test_model(anthropic_client, "claude-3-opus-20240229", sample_code)
    }
    
    print("Test Summary:")
    for model, success in results.items():
        print(f"{model:8}: {'✓' if success else '✗'}")

if __name__ == "__main__":
    main()