"""
Model Architecture for AIMO 2 Solution
Implements the Reward Model with Value Head for Q-value computation
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
import warnings

warnings.filterwarnings('ignore')

class ValueHead(nn.Module):
    """
    Value head for reward model
    Transforms hidden states into scalar reward values
    
    This is inspired by RLHF approaches where a value head is added
    to estimate the quality/reward of generated sequences
    """
    
    def __init__(self, hidden_size: int, summary_dropout_prob: float = 0.1):
        """
        Initialize Value Head
        
        Args:
            hidden_size: Size of hidden states from base model
            summary_dropout_prob: Dropout probability for regularization
        """
        super().__init__()
        self.dropout = nn.Dropout(summary_dropout_prob)
        self.summary = nn.Linear(hidden_size, 1)
        
        # Initialize weights using Xavier uniform for better gradient flow
        nn.init.xavier_uniform_(self.summary.weight)
        nn.init.constant_(self.summary.bias, 0.0)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through value head
        
        Args:
            hidden_states: Hidden states from base model [batch_size, hidden_size]
        
        Returns:
            Scalar values for each item in batch [batch_size, 1]
        """
        output = self.dropout(hidden_states)
        output = self.summary(output)
        return output

class RewardModelWithValueHead(nn.Module):
    """
    Reward Model combining a pretrained language model with a value head
    Used for estimating Q-values of generated mathematical solutions
    
    This architecture follows the rStar paper's approach where a reward model
    guides the search process by evaluating intermediate reasoning steps
    """
    
    def __init__(self, base_model: nn.Module, hidden_size: int, summary_dropout_prob: float = 0.1):
        """
        Initialize Reward Model
        
        Args:
            base_model: Pretrained language model (e.g., Qwen-7B)
            hidden_size: Hidden size of the base model
            summary_dropout_prob: Dropout probability for value head
        """
        super().__init__()
        self.base_model = base_model
        self.value_head = ValueHead(hidden_size, summary_dropout_prob)
        
        # Freeze base model parameters for efficient training
        for param in self.base_model.parameters():
            param.requires_grad = False
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass through reward model
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            **kwargs: Additional arguments for base model
        
        Returns:
            Q-values for each sequence in batch [batch_size]
        """
        # Use automatic mixed precision for efficiency
        with torch.amp.autocast(device_type='cuda'):
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                **kwargs
            )
        
        # Extract last hidden state
        last_hidden_state = outputs.hidden_states[-1]
        
        # Get the hidden state of the last token for each sequence
        # This represents the model's understanding of the complete sequence
        last_token_idx = attention_mask.sum(dim=-1, keepdim=True) - 1
        batch_idx = torch.arange(
            last_hidden_state.size(0), 
            device=last_hidden_state.device
        ).unsqueeze(-1)
        
        # Extract last token hidden states
        last_token_hidden = last_hidden_state[batch_idx, last_token_idx].squeeze(1)
        
        # Convert to float32 for value head computation
        last_token_hidden = last_token_hidden.contiguous().float()
        
        # Compute Q-values
        value = self.value_head(last_token_hidden).squeeze(-1)
        
        return value
    
    def compute_rewards(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute normalized rewards for sequences
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            normalize: Whether to normalize rewards to [-1, 1]
        
        Returns:
            Reward values [batch_size]
        """
        rewards = self.forward(input_ids, attention_mask)
        
        if normalize:
            # Normalize using tanh to bound rewards
            rewards = torch.tanh(rewards)
        
        return rewards

def load_reward_model(
    sft_model_path: str,
    reward_ckpt_path: str,
    hidden_size: int = 3584,
    attn_impl: str = "eager",
    device: str = "cuda:0",
    torch_dtype: torch.dtype = torch.float16
) -> Tuple[RewardModelWithValueHead, AutoTokenizer]:
    """
    Load pretrained model and attach reward head
    
    Args:
        sft_model_path: Path to base SFT model
        reward_ckpt_path: Path to reward head checkpoint
        hidden_size: Hidden size of the model
        attn_impl: Attention implementation type
        device: Device to load model on
        torch_dtype: Data type for model weights
    
    Returns:
        Tuple of (reward_model, tokenizer)
    """
    print(f"Loading base model from {sft_model_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        sft_model_path,
        use_fast=True,
        padding_side="right"
    )
    
    # Load base model with quantization for memory efficiency
    base_model = AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
        use_cache=False,  # Disable KV cache for training
        device_map={"": device}
    )
    
    # Create reward model
    reward_model = RewardModelWithValueHead(base_model, hidden_size)
    
    # Load reward head checkpoint if available
    if reward_ckpt_path:
        print(f"Loading reward checkpoint from {reward_ckpt_path}")
        
        # Load checkpoint to CPU first to avoid OOM
        state_dict = load_file(reward_ckpt_path, device="cpu")
        
        # Extract value head parameters
        v_head_state = {}
        for name, param in state_dict.items():
            if name.startswith("value_head.") or name.startswith("v_head."):
                # Remove prefix to get parameter name
                if name.startswith("value_head."):
                    subname = name[len("value_head."):]
                else:
                    subname = name[len("v_head."):]
                v_head_state[subname] = param
        
        # Load value head weights
        if "summary.weight" in v_head_state and "summary.bias" in v_head_state:
            reward_model.value_head.summary.weight.data.copy_(
                v_head_state["summary.weight"].to(device)
            )
            reward_model.value_head.summary.bias.data.copy_(
                v_head_state["summary.bias"].to(device)
            )
            print("Successfully loaded reward head checkpoint")
        else:
            print("Warning: Reward checkpoint does not contain expected parameters")
    
    # Resize token embeddings if needed
    reward_model.base_model.resize_token_embeddings(len(tokenizer))
    
    # Move model to device
    reward_model.to(device)
    
    print(f"Model loaded successfully on {device}")
    print(f"Model parameters: {sum(p.numel() for p in reward_model.parameters()) / 1e9:.2f}B")
    print(f"Trainable parameters: {sum(p.numel() for p in reward_model.parameters() if p.requires_grad) / 1e6:.2f}M")
    
    return reward_model, tokenizer

class ProxyValueModel(nn.Module):
    """
    Lightweight proxy model for fast Q-value estimation
    Used during inference for efficient candidate evaluation
    """
    
    def __init__(self, input_dim: int = 384, hidden_dim: int = 256):
        """
        Initialize proxy value model
        
        Args:
            input_dim: Input dimension (from sentence transformer)
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute Q-values from embeddings
        
        Args:
            embeddings: Input embeddings [batch_size, input_dim]
        
        Returns:
            Q-values [batch_size]
        """
        return self.mlp(embeddings).squeeze(-1)