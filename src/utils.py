"""
Utility functions for AIMO 2 Solution
Contains helper functions used across the project
"""

import os
import re
import json
import random
import warnings
import numpy as np
import torch
from typing import List, Tuple, Optional, Dict, Any
from collections import Counter
import matplotlib.pyplot as plt

def seed_everything(seed: int = 42):
    """
    Set random seeds for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # Also set seed for transformers if available
    try:
        import transformers
        transformers.set_seed(seed)
    except ImportError:
        pass

def extract_boxed_text(text: str) -> str:
    """
    Extract text within \boxed{} LaTeX command
    
    Args:
        text: Input text containing potential \boxed{} content
    
    Returns:
        Extracted text from last \boxed{} occurrence, or stripped input text
    """
    pattern = r'\\boxed\{(.*?)\}'
    matches = re.findall(pattern, text)
    if matches:
        return matches[-1].strip()
    return text.strip()

def extract_answer_from_text(text: str) -> Optional[int]:
    """
    Extract numerical answer from text and apply modulo 1000
    
    Args:
        text: Text containing the answer
    
    Returns:
        Integer answer modulo 1000, or None if extraction fails
    """
    # First try to extract from \boxed{}
    boxed_text = extract_boxed_text(text)
    
    # Try to convert to integer
    try:
        # Handle potential mathematical expressions
        answer_text = boxed_text if boxed_text != text.strip() else text.strip()
        
        # Simple evaluation for basic expressions
        if '+' in answer_text or '-' in answer_text or '*' in answer_text or '/' in answer_text:
            # Only evaluate if it looks like a simple math expression
            if all(c in '0123456789+-*/ ()' for c in answer_text):
                answer = eval(answer_text)
            else:
                answer = int(answer_text)
        else:
            answer = int(answer_text)
        
        return answer % 1000
    except (ValueError, SyntaxError, NameError):
        return None

def select_answer_by_voting(answers: List[int]) -> int:
    """
    Select final answer using majority voting with random tiebreaker
    
    Args:
        answers: List of candidate answers
    
    Returns:
        Most common answer, or 210 as fallback
    """
    if not answers:
        return 210
    
    counter = Counter()
    for answer in answers:
        try:
            if isinstance(answer, (int, float)) and int(answer) == float(answer):
                # Add small random value for tiebreaking
                counter[int(answer)] += 1 + random.random() / 1_000
        except:
            pass
    
    if not counter:
        return 210
    
    # Get the answer with highest count
    _, best = sorted([(v, k) for k, v in counter.items()], reverse=True)[0]
    return best % 1000

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """
    Load data from JSONL file
    
    Args:
        file_path: Path to JSONL file
    
    Returns:
        List of dictionaries from the file
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Error parsing line: {e}")
                    continue
    return data

def save_jsonl(data: List[Dict[str, Any]], file_path: str):
    """
    Save data to JSONL file
    
    Args:
        data: List of dictionaries to save
        file_path: Path to output file
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def plot_q_value_distribution(q_values: List[float], title: str = "Q-Value Distribution"):
    """
    Plot histogram of Q-values for visualization
    
    Args:
        q_values: List of Q-values to plot
        title: Title for the plot
    """
    plt.figure(figsize=(10, 6))
    plt.hist(q_values, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=np.mean(q_values), color='red', linestyle='--', 
                label=f'Mean: {np.mean(q_values):.3f}')
    plt.axvline(x=np.median(q_values), color='green', linestyle='--', 
                label=f'Median: {np.median(q_values):.3f}')
    plt.title(title)
    plt.xlabel("Q-Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string (e.g., "2h 15m 30s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if seconds > 0 or not parts:
        parts.append(f"{seconds}s")
    
    return " ".join(parts)

def get_gpu_memory_info() -> Dict[str, float]:
    """
    Get GPU memory usage information
    
    Returns:
        Dictionary with memory info in GB
    """
    if not torch.cuda.is_available():
        return {"error": "CUDA not available"}
    
    memory_info = {}
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        
        memory_info[f"gpu_{i}"] = {
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
            "total_gb": round(total, 2),
            "free_gb": round(total - reserved, 2)
        }
    
    return memory_info

def create_system_prompt(variant: int = 0) -> str:
    """
    Create system prompt for the model
    
    Args:
        variant: Variant of system prompt (0-15)
    
    Returns:
        System prompt string
    """
    prompts = [
        "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. "
        "You should think step-by-step. Return final answer within \\boxed{}, after taking modulo 1000.",
        
        "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. "
        "You should think step-by-step. After you get your final answer, take modulo 1000, "
        "and return the final answer within \\boxed{}.",
        
        "You are an expert mathematical problem solver. Think through the problem systematically "
        "and show all your work. Return your final answer modulo 1000 within \\boxed{}.",
        
        "Solve this mathematical problem step by step. Be thorough in your reasoning. "
        "The final answer should be given modulo 1000 within \\boxed{}."
    ]
    
    # Extend with variations
    base_prompts = prompts[:2]
    for _ in range(12):
        prompts.append(base_prompts[0])
    for _ in range(2):
        prompts.append(base_prompts[1])
    
    return prompts[variant % len(prompts)]

def batch_process_items(items: List[Any], batch_size: int = 32) -> List[List[Any]]:
    """
    Split items into batches for processing
    
    Args:
        items: List of items to batch
        batch_size: Size of each batch
    
    Returns:
        List of batches
    """
    batches = []
    for i in range(0, len(items), batch_size):
        batches.append(items[i:i + batch_size])
    return batches

def safe_division(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Perform safe division with default value for division by zero
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value if denominator is zero
    
    Returns:
        Division result or default value
    """
    if denominator == 0:
        return default
    return numerator / denominator

def log_metrics(metrics: Dict[str, Any], step: Optional[int] = None):
    """
    Log metrics in a formatted way
    
    Args:
        metrics: Dictionary of metrics to log
        step: Optional step number
    """
    header = f"Step {step}" if step is not None else "Metrics"
    print(f"\n{'='*50}")
    print(f"{header:^50}")
    print(f"{'='*50}")
    
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:30}: {value:.4f}")
        else:
            print(f"{key:30}: {value}")
    print(f"{'='*50}\n")