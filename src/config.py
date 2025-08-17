"""
Configuration file for AIMO 2 Solution
Contains all hyperparameters and paths used throughout the project
"""

import os
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class ModelConfig:
    """Model configuration parameters"""
    # Base model paths
    sft_model_path: str = "/kaggle/input/m/huikang/deepseek-r1/transformers/deepseek-r1-distill-qwen-7b-awq-casperhansen/1"
    reward_checkpoint_path: str = "/kaggle/input/r1-distill-qwen-7b-awq-reward2/transformers/default/1/model.safetensors"
    proxy_model_path: str = "/kaggle/input/qvalue_proxy/pytorch/default/2/model (1).safetensors"
    proxy_base_model: str = "/kaggle/input/sentence-transformer-package/ST-all-MiniLM-L6-v2-trained/ST-all-MiniLM-L6-v2-trained"
    
    # Model architecture
    hidden_size: int = 3584  # Qwen-7B hidden size
    vocab_size: int = 151936
    summary_dropout_prob: float = 0.1
    
    # Quantization settings
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    
    # LoRA configuration
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: list = None
    
    def __post_init__(self):
        if self.lora_target_modules is None:
            self.lora_target_modules = ["q_proj", "v_proj"]

@dataclass
class TrainingConfig:
    """Training configuration parameters"""
    # Basic training params
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 1e-5
    
    # Optimization
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    fp16: bool = True
    
    # Logging and saving
    logging_steps: int = 50
    save_strategy: str = "epoch"
    evaluation_strategy: str = "no"
    output_dir: str = "./sft_model_output"
    
    # Data processing
    max_length: int = 1300
    dataloader_num_workers: int = 0
    
    # SFT data paths
    sft_data_file: str = "/kaggle/input/sft-data/sft_data_candidates_filtered.jsonl"
    mcts_input_file: str = "/kaggle/input/converted-reward/converted_reward_format_with_q.jsonl"
    mcts_output_file: str = "./updated_self_evolution_data.jsonl"

@dataclass
class InferenceConfig:
    """Inference configuration parameters"""
    # vLLM settings
    max_num_seqs: int = 32
    max_model_len: int = (8192 * 3) // 2
    tensor_parallel_size: int = 4
    gpu_memory_utilization: float = 0.8
    
    # Sampling parameters
    temperature: float = 1.0
    top_p: float = 0.90
    min_p: float = 0.05
    seed: int = 777
    
    # Generation settings
    max_tokens: Optional[int] = None  # Will be set to max_model_len
    stop_tokens: list = None
    
    # Pruning parameters for rStar search
    prune_interval: int = 1500
    q_value_threshold: float = -3.0
    max_candidates_limit: int = 128
    min_valid_candidates: int = 10
    
    # Time management
    submission_timeout: int = 30 * 60  # 30 minutes per problem
    initial_load_timeout: int = 15 * 60  # 15 minutes for initial load
    
    def __post_init__(self):
        if self.max_tokens is None:
            self.max_tokens = self.max_model_len
        if self.stop_tokens is None:
            self.stop_tokens = ["</think>"]

@dataclass
class SystemConfig:
    """System and environment configuration"""
    # GPU settings
    cuda_visible_devices: str = "0,1,2,3"
    pytorch_cuda_alloc_conf: str = "expandable_segments:True"
    tokenizers_parallelism: str = "false"
    triton_ptxas_path: str = "/usr/local/cuda/bin/ptxas"
    
    # Random seed
    seed: int = 42
    
    # Kaggle competition specific
    is_competition_rerun: bool = os.getenv('KAGGLE_IS_COMPETITION_RERUN', False)
    
    # Device settings
    device: str = "cuda:0"
    device_map: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.device_map is None:
            self.device_map = {"": self.device}
        
        # Set environment variables
        os.environ["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = self.pytorch_cuda_alloc_conf
        os.environ["TOKENIZERS_PARALLELISM"] = self.tokenizers_parallelism
        os.environ["TRITON_PTXAS_PATH"] = self.triton_ptxas_path

# Create default configurations
model_config = ModelConfig()
training_config = TrainingConfig()
inference_config = InferenceConfig()
system_config = SystemConfig()

def get_config(config_type: str):
    """
    Get configuration by type
    
    Args:
        config_type: One of 'model', 'training', 'inference', 'system'
    
    Returns:
        Corresponding configuration object
    """
    configs = {
        'model': model_config,
        'training': training_config,
        'inference': inference_config,
        'system': system_config
    }
    return configs.get(config_type)

def update_config(config_type: str, **kwargs):
    """
    Update configuration parameters
    
    Args:
        config_type: One of 'model', 'training', 'inference', 'system'
        **kwargs: Parameters to update
    """
    config = get_config(config_type)
    if config:
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
            else:
                print(f"Warning: {config_type} config has no attribute '{key}'")