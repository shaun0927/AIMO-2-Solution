"""
Inference Module for AIMO 2 Solution
Implements the main prediction pipeline using vLLM and rStar search
"""

import os
import time
import random
import torch
import pandas as pd
import polars as pl
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
from vllm import LLM, SamplingParams
import kaggle_evaluation.aimo_2_inference_server

from .config import InferenceConfig, ModelConfig, SystemConfig
from .utils import (
    extract_boxed_text,
    extract_answer_from_text,
    select_answer_by_voting,
    create_system_prompt,
    seed_everything
)
from .model_architecture import load_reward_model

class InferenceEngine:
    """
    Main inference engine for mathematical problem solving
    Implements batched generation with vLLM and rStar-based candidate evaluation
    """
    
    def __init__(
        self,
        model_path: str,
        config: Optional[InferenceConfig] = None,
        use_reward_model: bool = True
    ):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to model checkpoint
            config: Inference configuration
            use_reward_model: Whether to use reward model for Q-value computation
        """
        self.config = config or InferenceConfig()
        self.model_path = model_path
        self.use_reward_model = use_reward_model
        
        # Time management
        self.cutoff_time = time.time() + self.config.submission_timeout
        self.cutoff_times = [
            time.time() + self.config.submission_timeout * 0.8,
            time.time() + self.config.submission_timeout * 0.9
        ]
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize vLLM and optionally reward model"""
        print("Initializing vLLM engine...")
        
        self.llm = LLM(
            self.model_path,
            max_num_seqs=self.config.max_num_seqs,
            max_model_len=self.config.max_model_len,
            trust_remote_code=True,
            tensor_parallel_size=self.config.tensor_parallel_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            seed=self.config.seed,
        )
        
        self.tokenizer = self.llm.get_tokenizer()
        
        if self.use_reward_model:
            print("Loading reward model for Q-value computation...")
            model_config = ModelConfig()
            self.reward_model, self.reward_tokenizer = load_reward_model(
                model_config.sft_model_path,
                model_config.reward_checkpoint_path
            )
            self.reward_model.eval()
    
    def compute_q_value(self, candidate_text: str) -> float:
        """
        Compute Q-value for a candidate solution using reward model
        
        Args:
            candidate_text: Generated solution text
        
        Returns:
            Q-value score
        """
        if not self.use_reward_model:
            return 0.0
        
        device = next(self.reward_model.parameters()).device
        
        # Tokenize input
        inputs = self.reward_tokenizer(
            candidate_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Compute Q-value
        with torch.no_grad():
            q_value = self.reward_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )
        
        q_value = q_value.mean().item()
        return q_value
    
    def create_starter_messages(self, question: str, index: int) -> List[Dict[str, str]]:
        """
        Create initial messages for generation
        
        Args:
            question: Math problem text
            index: Index for prompt variation
        
        Returns:
            List of message dictionaries
        """
        system_content = create_system_prompt(index % 16)
        
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": question}
        ]
    
    def batch_message_generate(
        self,
        list_of_messages: List[List[Dict[str, str]]],
        speedrun: bool = False
    ) -> List[List[Dict[str, str]]]:
        """
        Generate responses for batch of message sequences
        
        Args:
            list_of_messages: Batch of message sequences
            speedrun: Whether to use reduced token limit
        
        Returns:
            Updated message sequences with generated responses
        """
        max_tokens = self.config.max_model_len
        if speedrun or time.time() > self.cutoff_times[-1]:
            print("Speedrun mode: reducing max tokens")
            max_tokens = 2 * self.config.max_model_len // 3
        
        sampling_params = SamplingParams(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            min_p=self.config.min_p,
            skip_special_tokens=True,
            max_tokens=max_tokens,
            stop=self.config.stop_tokens,
            seed=self.config.seed,
        )
        
        # Convert messages to prompts
        list_of_texts = [
            self.tokenizer.apply_chat_template(
                conversation=messages,
                tokenize=False,
                add_generation_prompt=True
            )
            for messages in list_of_messages
        ]
        
        # Generate with vLLM
        request_output = self.llm.generate(
            prompts=list_of_texts,
            sampling_params=sampling_params,
        )
        
        # Process outputs and sort by length
        sort_keys_and_list_of_messages = []
        for messages, single_request_output in zip(list_of_messages, request_output):
            generated_text = single_request_output.outputs[0].text
            messages.append({'role': 'assistant', 'content': generated_text})
            
            # Sort by token count for efficient processing
            token_count = len(single_request_output.outputs[0].token_ids)
            sort_keys_and_list_of_messages.append((token_count, messages))
        
        sort_keys_and_list_of_messages.sort(key=lambda x: x[0])
        return [messages for _, messages in sort_keys_and_list_of_messages]
    
    def generate_candidate_with_pruning(
        self,
        initial_message: List[Dict[str, str]],
        prune_interval: int = 1500,
        q_value_threshold: float = -3.0
    ) -> Optional[List[Dict[str, str]]]:
        """
        Generate candidate solution with intermediate pruning based on Q-values
        Implements the rStar approach of evaluating partial solutions
        
        Args:
            initial_message: Starting message sequence
            prune_interval: Tokens between pruning checks
            q_value_threshold: Minimum Q-value to continue generation
        
        Returns:
            Complete message sequence or None if pruned
        """
        candidate = {"messages": initial_message.copy(), "finished": False}
        current_token_count = 0
        
        while current_token_count < self.config.max_model_len and not candidate["finished"]:
            # Generate next chunk
            sampling_params = SamplingParams(
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                min_p=self.config.min_p,
                skip_special_tokens=True,
                max_tokens=prune_interval,
                stop=self.config.stop_tokens,
                seed=random.randint(0, 100000)
            )
            
            prompt = self.tokenizer.apply_chat_template(
                conversation=candidate["messages"],
                tokenize=False,
                add_generation_prompt=True
            )
            
            request_output = self.llm.generate(
                prompts=[prompt],
                sampling_params=sampling_params
            )
            generated_chunk = request_output[0].outputs[0].text
            
            # Update candidate
            candidate["messages"].append({'role': 'assistant', 'content': generated_chunk})
            
            # Check current progress
            full_text = " ".join([
                msg["content"] for msg in candidate["messages"]
                if msg["role"] == "assistant"
            ])
            current_token_count = len(self.tokenizer.encode(full_text, add_special_tokens=False))
            
            print(f"[Pruning] Token count: {current_token_count}")
            
            # Evaluate Q-value for pruning decision
            if self.use_reward_model:
                q_val = self.compute_q_value(full_text)
                print(f"[Pruning] Q-value: {q_val:.4f}")
                
                if q_val <= q_value_threshold:
                    print("[Pruning] Candidate pruned due to low Q-value")
                    return None
            
            # Check if generation is complete
            if "</think>" in full_text or current_token_count >= self.config.max_model_len:
                candidate["finished"] = True
                break
        
        return candidate["messages"]
    
    def predict_for_question(self, question: str) -> int:
        """
        Main prediction function for a single question
        Implements the complete rStar-based solution pipeline
        
        Args:
            question: Mathematical problem in LaTeX format
        
        Returns:
            Integer answer (0-999)
        """
        # Check time limit
        if time.time() > self.cutoff_time:
            print("Time limit exceeded, returning default answer")
            return 210
        
        print(f"Question: {question[:100]}...")
        
        # Determine number of sequences based on time
        num_seqs = self.config.max_num_seqs
        if time.time() > self.cutoff_times[-1]:
            num_seqs = 2 * self.config.max_num_seqs // 3
        
        # Generate initial candidates
        if self.use_reward_model and self.config.max_candidates_limit > 0:
            # Use pruning-based generation
            valid_candidates = []
            candidate_index = 0
            
            while (candidate_index < self.config.max_candidates_limit and 
                   len(valid_candidates) < self.config.min_valid_candidates):
                
                initial_msg = self.create_starter_messages(question, candidate_index)
                print(f"Generating candidate {candidate_index}...")
                
                candidate = self.generate_candidate_with_pruning(
                    initial_msg,
                    self.config.prune_interval,
                    self.config.q_value_threshold
                )
                
                if candidate is not None:
                    valid_candidates.append(candidate)
                    print(f"[Candidate {candidate_index}] Accepted")
                else:
                    print(f"[Candidate {candidate_index}] Pruned")
                
                candidate_index += 1
            
            if not valid_candidates:
                print("No valid candidates generated")
                return 210
            
            list_of_messages = valid_candidates
        else:
            # Use standard batch generation
            list_of_messages = [
                self.create_starter_messages(question, idx)
                for idx in range(num_seqs)
            ]
            list_of_messages = self.batch_message_generate(list_of_messages)
        
        # Extract and evaluate candidates
        candidate_answers = []
        candidate_rewards = []
        
        for messages in list_of_messages:
            candidate_text = messages[-1]["content"]
            
            # Compute Q-value if using reward model
            if self.use_reward_model:
                q_val = self.compute_q_value(candidate_text)
                candidate_rewards.append((q_val, candidate_text))
                print(f"Candidate Q-value: {q_val:.4f}")
            
            # Extract answer
            answer = extract_answer_from_text(candidate_text)
            if answer is not None:
                candidate_answers.append(answer)
        
        # Select final answer
        if self.use_reward_model and candidate_rewards:
            # Sort by Q-value and select best valid answer
            candidate_rewards.sort(key=lambda x: x[0], reverse=True)
            
            for q_val, candidate_text in candidate_rewards:
                answer = extract_answer_from_text(candidate_text)
                if answer is not None:
                    print(f"Selected answer: {answer} (Q-value: {q_val:.4f})")
                    return answer
        
        # Fallback to voting if reward model not used or no valid answer
        if candidate_answers:
            final_answer = select_answer_by_voting(candidate_answers)
            print(f"Selected answer by voting: {final_answer}")
            return final_answer
        
        print("No valid answer found, returning default")
        return 210

def predict(id_: pl.DataFrame, question: pl.DataFrame) -> pl.DataFrame:
    """
    Kaggle competition interface function
    
    Args:
        id_: Problem ID DataFrame
        question: Problem text DataFrame
    
    Returns:
        DataFrame with ID and answer
    """
    global inference_engine
    
    id_val = id_.item(0)
    question_val = question.item(0)
    
    answer = inference_engine.predict_for_question(question_val)
    
    return pl.DataFrame({'id': id_val, 'answer': answer})

# Global inference engine instance
inference_engine = None

def initialize_inference(model_path: str, use_reward_model: bool = True):
    """
    Initialize global inference engine
    
    Args:
        model_path: Path to model checkpoint
        use_reward_model: Whether to use reward model
    """
    global inference_engine
    inference_engine = InferenceEngine(model_path, use_reward_model=use_reward_model)

def run_kaggle_inference():
    """Run inference in Kaggle competition environment"""
    # Initialize model
    model_config = ModelConfig()
    initialize_inference(model_config.sft_model_path, use_reward_model=True)
    
    # Create inference server
    inference_server = kaggle_evaluation.aimo_2_inference_server.AIMO2InferenceServer(predict)
    
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        # Competition environment
        inference_server.serve()
    else:
        # Local testing
        pd.read_csv(
            '/kaggle/input/ai-mathematical-olympiad-progress-prize-2/reference.csv'
        ).drop('answer', axis=1).to_csv('reference.csv', index=False)
        
        inference_server.run_local_gateway(('reference.csv',))