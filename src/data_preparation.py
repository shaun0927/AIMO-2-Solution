"""
Data Preparation Module for AIMO 2 Solution
Handles dataset loading, preprocessing, and data collation for training
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Optional, Tuple
from transformers import AutoTokenizer
import pandas as pd
from tqdm import tqdm

from .utils import load_jsonl, save_jsonl

class SFTDataset(Dataset):
    """
    Dataset for Supervised Fine-Tuning (SFT)
    Loads query-response pairs for training the model on mathematical reasoning
    """
    
    def __init__(self, file_path: str, max_samples: Optional[int] = None):
        """
        Initialize SFT Dataset
        
        Args:
            file_path: Path to JSONL file containing training data
            max_samples: Maximum number of samples to load (for debugging)
        """
        self.samples = []
        
        print(f"Loading SFT data from {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if max_samples and idx >= max_samples:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    sample = json.loads(line)
                    # Validate sample structure
                    if self._validate_sample(sample):
                        self.samples.append(sample)
                except Exception as e:
                    print(f"Error loading line {idx}: {e}")
        
        print(f"Loaded {len(self.samples)} valid samples")
    
    def _validate_sample(self, sample: Dict[str, Any]) -> bool:
        """
        Validate that sample has required fields
        
        Args:
            sample: Sample dictionary to validate
        
        Returns:
            True if valid, False otherwise
        """
        required_fields = ["query", "response"]
        return all(
            field in sample and sample[field] and sample[field].strip()
            for field in required_fields
        )
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]

class MCTSDataset(Dataset):
    """
    Dataset for MCTS (Monte Carlo Tree Search) data
    Contains tree-structured reasoning paths with Q-values and visit counts
    """
    
    def __init__(self, file_path: str):
        """
        Initialize MCTS Dataset
        
        Args:
            file_path: Path to JSONL file containing MCTS data
        """
        self.records = []
        
        print(f"Loading MCTS data from {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    record = json.loads(line)
                    if "rstar" in record:
                        self.records.append(record)
                except Exception as e:
                    print(f"Error loading MCTS record: {e}")
        
        print(f"Loaded {len(self.records)} MCTS records")
    
    def __len__(self) -> int:
        return len(self.records)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]
    
    def get_high_value_paths(self, q_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Extract high-value reasoning paths from MCTS trees
        
        Args:
            q_threshold: Minimum Q-value threshold for path selection
        
        Returns:
            List of high-value paths
        """
        high_value_paths = []
        
        for record in self.records:
            rstar = record.get("rstar", {})
            for node_id, node in rstar.items():
                if node_id == "0":  # Skip root
                    continue
                    
                q_value = node.get("q_value", -float('inf'))
                if q_value >= q_threshold:
                    high_value_paths.append({
                        "text": node.get("text", ""),
                        "q_value": q_value,
                        "visit_count": node.get("visit_count", 0),
                        "question": record.get("question", "")
                    })
        
        return high_value_paths

class SFTDataCollator:
    """
    Data collator for SFT training
    Handles tokenization and padding for batch processing
    """
    
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        max_length: int = 1300,
        mask_query: bool = True
    ):
        """
        Initialize data collator
        
        Args:
            tokenizer: Tokenizer for text encoding
            max_length: Maximum sequence length
            mask_query: Whether to mask query tokens in loss computation
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_query = mask_query
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate batch of samples
        
        Args:
            batch: List of sample dictionaries
        
        Returns:
            Dictionary with input_ids, attention_mask, and labels tensors
        """
        # Filter valid samples
        valid_samples = [
            sample for sample in batch
            if isinstance(sample, dict) and 
            sample.get("query", "").strip() and 
            sample.get("response", "").strip()
        ]
        
        if len(valid_samples) == 0:
            # Return dummy batch if no valid samples
            return self._create_dummy_batch()
        
        # Combine query and response
        texts = [
            sample["query"].strip() + "\n" + sample["response"].strip()
            for sample in valid_samples
        ]
        
        # Get query lengths for masking
        query_lengths = [
            len(self.tokenizer.encode(sample["query"].strip(), add_special_tokens=False))
            for sample in valid_samples
        ]
        
        # Tokenize batch
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        
        # Create labels (masked for query if specified)
        labels = tokenized["input_ids"].clone()
        
        if self.mask_query:
            for i, q_len in enumerate(query_lengths):
                if q_len < labels.size(1):
                    labels[i, :q_len] = -100  # Mask query tokens
                else:
                    labels[i] = -100  # Query exceeds max length
        
        tokenized["labels"] = labels
        return tokenized
    
    def _create_dummy_batch(self) -> Dict[str, torch.Tensor]:
        """
        Create dummy batch for edge cases
        
        Returns:
            Dictionary with dummy tensors
        """
        dummy_input = self.tokenizer.encode(
            self.tokenizer.pad_token or self.tokenizer.eos_token,
            add_special_tokens=False
        )
        dummy_tensor = torch.tensor([dummy_input])
        
        return {
            "input_ids": dummy_tensor,
            "labels": dummy_tensor.clone(),
            "attention_mask": torch.ones_like(dummy_tensor)
        }

def prepare_competition_data(
    reference_path: str = "/kaggle/input/ai-mathematical-olympiad-progress-prize-2/reference.csv",
    test_path: str = "/kaggle/input/ai-mathematical-olympiad-progress-prize-2/test.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load competition data files
    
    Args:
        reference_path: Path to reference problems
        test_path: Path to test problems
    
    Returns:
        Tuple of (reference_df, test_df)
    """
    try:
        reference_df = pd.read_csv(reference_path)
        print(f"Loaded {len(reference_df)} reference problems")
    except FileNotFoundError:
        print(f"Reference file not found at {reference_path}")
        reference_df = pd.DataFrame()
    
    try:
        test_df = pd.read_csv(test_path)
        print(f"Loaded {len(test_df)} test problems")
    except FileNotFoundError:
        print(f"Test file not found at {test_path}")
        test_df = pd.DataFrame()
    
    return reference_df, test_df

def create_training_data_from_mcts(
    mcts_data_path: str,
    output_path: str,
    q_threshold: float = 0.0,
    min_visit_count: int = 1
) -> int:
    """
    Convert MCTS tree data into training samples
    
    Args:
        mcts_data_path: Path to MCTS data file
        output_path: Path to save training data
        q_threshold: Minimum Q-value for sample selection
        min_visit_count: Minimum visit count for sample selection
    
    Returns:
        Number of training samples created
    """
    dataset = MCTSDataset(mcts_data_path)
    training_samples = []
    
    for record in tqdm(dataset.records, desc="Processing MCTS records"):
        question = record.get("question", "")
        if not question:
            continue
        
        rstar = record.get("rstar", {})
        
        # Find best path in tree
        best_q = -float('inf')
        best_text = ""
        
        for node_id, node in rstar.items():
            if node_id == "0":  # Skip root
                continue
            
            q_value = node.get("q_value", -float('inf'))
            visit_count = node.get("visit_count", 0)
            
            if q_value >= q_threshold and visit_count >= min_visit_count:
                if q_value > best_q:
                    best_q = q_value
                    best_text = node.get("text", "")
        
        if best_text:
            training_samples.append({
                "query": question,
                "response": best_text,
                "q_value": best_q
            })
    
    # Save training data
    save_jsonl(training_samples, output_path)
    print(f"Created {len(training_samples)} training samples")
    
    return len(training_samples)

def augment_training_data(
    data_path: str,
    output_path: str,
    augmentation_factor: int = 2
) -> int:
    """
    Augment training data with variations
    
    Args:
        data_path: Path to original training data
        output_path: Path to save augmented data
        augmentation_factor: How many variations to create per sample
    
    Returns:
        Number of augmented samples
    """
    original_data = load_jsonl(data_path)
    augmented_data = []
    
    system_prompts = [
        "Think step-by-step to solve this problem.",
        "Approach this systematically and show all work.",
        "Break down the problem into smaller parts.",
        "Use mathematical reasoning to find the solution."
    ]
    
    for sample in tqdm(original_data, desc="Augmenting data"):
        # Add original
        augmented_data.append(sample)
        
        # Create variations
        for i in range(augmentation_factor - 1):
            augmented_sample = sample.copy()
            # Add system prompt variation
            prompt_idx = i % len(system_prompts)
            augmented_sample["query"] = (
                system_prompts[prompt_idx] + "\n\n" + sample["query"]
            )
            augmented_data.append(augmented_sample)
    
    save_jsonl(augmented_data, output_path)
    print(f"Created {len(augmented_data)} augmented samples")
    
    return len(augmented_data)