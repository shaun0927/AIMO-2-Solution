"""
Training Module for AIMO 2 Solution
Implements SFT (Supervised Fine-Tuning) with QLoRA and reward model training
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any, List

from .config import TrainingConfig, ModelConfig, SystemConfig
from .data_preparation import SFTDataset, SFTDataCollator, MCTSDataset
from .model_architecture import RewardModelWithValueHead, load_reward_model
from .utils import seed_everything, log_metrics, plot_q_value_distribution

class CustomTrainer(Trainer):
    """
    Custom trainer with CosineAnnealingLR scheduler and AdamW optimizer
    Extends HuggingFace Trainer for specific optimization strategy
    """
    
    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """
        Create optimizer and learning rate scheduler
        
        Args:
            num_training_steps: Total number of training steps
        
        Returns:
            Tuple of (optimizer, scheduler)
        """
        if self.optimizer is None:
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay
            )
        
        self.lr_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_training_steps,
            eta_min=self.args.learning_rate * 0.1
        )
        
        return self.optimizer, self.lr_scheduler

class SFTTrainer:
    """
    Supervised Fine-Tuning trainer with QLoRA
    Implements efficient 4-bit quantized training for large language models
    """
    
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None
    ):
        """
        Initialize SFT trainer
        
        Args:
            model_config: Model configuration
            training_config: Training configuration
        """
        self.model_config = model_config or ModelConfig()
        self.training_config = training_config or TrainingConfig()
        
        # Set up system configuration
        self.system_config = SystemConfig()
        seed_everything(self.system_config.seed)
        
        self.model = None
        self.tokenizer = None
        self.trainer = None
    
    def setup_model_and_tokenizer(self):
        """Setup model with QLoRA and tokenizer"""
        print("Loading model and tokenizer...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_config.sft_model_path,
            use_fast=True
        )
        
        # Setup quantization config for QLoRA
        quant_config = BitsAndBytesConfig(
            load_in_4bit=self.model_config.load_in_4bit,
            bnb_4bit_use_double_quant=self.model_config.bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=self.model_config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=torch.float16,
        )
        
        # Add compatibility fix if needed
        if not hasattr(quant_config, "get_loading_attributes"):
            quant_config.get_loading_attributes = lambda: {}
        
        # Setup LoRA configuration
        lora_config = LoraConfig(
            r=self.model_config.lora_r,
            lora_alpha=self.model_config.lora_alpha,
            target_modules=self.model_config.lora_target_modules,
            lora_dropout=self.model_config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Load model with quantization
        print("Loading base model with 4-bit quantization...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_config.sft_model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            quantization_config=quant_config
        )
        
        # Apply LoRA
        print("Applying LoRA adapters...")
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        # Check vocabulary size consistency
        current_vocab_size = self.model.config.vocab_size
        new_vocab_size = len(self.tokenizer)
        print(f"Model vocab size: {current_vocab_size}, Tokenizer vocab size: {new_vocab_size}")
        
        if new_vocab_size != current_vocab_size:
            print("Warning: Vocabulary size mismatch, resizing embeddings...")
            self.model.resize_token_embeddings(new_vocab_size)
    
    def prepare_dataset(self) -> SFTDataset:
        """
        Prepare training dataset
        
        Returns:
            SFT dataset instance
        """
        print(f"Loading SFT data from {self.training_config.sft_data_file}")
        dataset = SFTDataset(self.training_config.sft_data_file)
        print(f"Dataset size: {len(dataset)} samples")
        return dataset
    
    def train(self):
        """Run SFT training with QLoRA"""
        # Setup model if not already done
        if self.model is None:
            self.setup_model_and_tokenizer()
        
        # Prepare dataset
        train_dataset = self.prepare_dataset()
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=self.training_config.output_dir,
            num_train_epochs=self.training_config.num_train_epochs,
            per_device_train_batch_size=self.training_config.per_device_train_batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            fp16=self.training_config.fp16,
            max_grad_norm=self.training_config.max_grad_norm,
            warmup_ratio=self.training_config.warmup_ratio,
            logging_steps=self.training_config.logging_steps,
            evaluation_strategy=self.training_config.evaluation_strategy,
            save_strategy=self.training_config.save_strategy,
            dataloader_num_workers=self.training_config.dataloader_num_workers,
            run_name="SFT_QLoRA_Training",
            report_to="tensorboard",
            remove_unused_columns=False,
            save_total_limit=2,
            load_best_model_at_end=False,
        )
        
        # Setup data collator
        data_collator = SFTDataCollator(
            self.tokenizer,
            max_length=self.training_config.max_length
        )
        
        # Create trainer
        self.trainer = CustomTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )
        
        # Start training
        print("Starting SFT training with QLoRA...")
        train_result = self.trainer.train()
        
        # Save model
        print(f"Saving model to {self.training_config.output_dir}")
        self.trainer.save_model(self.training_config.output_dir)
        self.tokenizer.save_pretrained(self.training_config.output_dir)
        
        # Log metrics
        log_metrics(train_result.metrics)
        
        return train_result

class RewardModelTrainer:
    """
    Trainer for reward model used in rStar algorithm
    Trains a value head to estimate Q-values for reasoning paths
    """
    
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None
    ):
        """
        Initialize reward model trainer
        
        Args:
            model_config: Model configuration
            training_config: Training configuration
        """
        self.model_config = model_config or ModelConfig()
        self.training_config = training_config or TrainingConfig()
        self.reward_model = None
        self.tokenizer = None
    
    def setup_model(self):
        """Setup reward model with value head"""
        print("Setting up reward model...")
        
        self.reward_model, self.tokenizer = load_reward_model(
            self.model_config.sft_model_path,
            self.model_config.reward_checkpoint_path,
            self.model_config.hidden_size
        )
        
        # Enable training for value head only
        for param in self.reward_model.base_model.parameters():
            param.requires_grad = False
        
        for param in self.reward_model.value_head.parameters():
            param.requires_grad = True
    
    def update_mcts_tree(
        self,
        input_file: str,
        output_file: str,
        visualize: bool = True
    ) -> int:
        """
        Update MCTS tree with Q-values from reward model
        Part of the self-evolution process in rStar algorithm
        
        Args:
            input_file: Path to MCTS data
            output_file: Path to save updated data
            visualize: Whether to plot Q-value distribution
        
        Returns:
            Number of updated records
        """
        if self.reward_model is None:
            self.setup_model()
        
        print(f"Updating MCTS tree from {input_file}")
        
        updated_records = []
        all_q_values = []
        
        self.reward_model.eval()
        device = next(self.reward_model.parameters()).device
        
        # Load MCTS data
        with open(input_file, "r", encoding="utf-8") as fin:
            lines = fin.readlines()
        
        # Process each record
        for line in tqdm(lines, desc="Updating MCTS records"):
            record = json.loads(line)
            rstar = record.get("rstar", {})
            
            for key in rstar:
                if key == "0":  # Skip root node
                    continue
                
                node = rstar[key]
                text = node.get("text", "")
                
                if not text.strip():
                    continue
                
                # Tokenize and compute Q-value
                encoding = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )
                
                input_ids = encoding["input_ids"].to(device)
                attention_mask = encoding["attention_mask"].to(device)
                
                with torch.no_grad():
                    q_value = self.reward_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                
                q_value = q_value.item()
                
                # Update node
                node["q_value"] = q_value
                node["visit_count"] = node.get("visit_count", 1) + 1
                all_q_values.append(q_value)
            
            record["rstar"] = rstar
            updated_records.append(record)
        
        # Save updated records
        with open(output_file, "w", encoding="utf-8") as fout:
            for rec in updated_records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        
        print(f"Updated {len(updated_records)} records and saved to {output_file}")
        
        # Visualize Q-value distribution
        if visualize and all_q_values:
            plot_q_value_distribution(all_q_values, "MCTS Q-Value Distribution")
        
        return len(updated_records)

def main():
    """Main training pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="AIMO 2 Training Pipeline")
    parser.add_argument(
        "--mode",
        choices=["sft", "reward", "mcts_update"],
        default="sft",
        help="Training mode"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    if args.mode == "sft":
        # Run SFT training
        trainer = SFTTrainer()
        trainer.train()
        
    elif args.mode == "reward":
        # Train reward model
        print("Reward model training not yet implemented")
        # TODO: Implement reward model training
        
    elif args.mode == "mcts_update":
        # Update MCTS tree with reward model
        trainer = RewardModelTrainer()
        trainer.update_mcts_tree(
            TrainingConfig().mcts_input_file,
            TrainingConfig().mcts_output_file
        )

if __name__ == "__main__":
    main()