"""
AIMO 2 Solution Package
AI Mathematical Olympiad Progress Prize 2 Competition Solution

This package implements an rStar-Math algorithm variation for solving
mathematical olympiad problems using deep learning models.
"""

__version__ = "1.0.0"
__author__ = "Shaun"
__email__ = "shaun0927@example.com"

from .model_architecture import ValueHead, RewardModelWithValueHead
from .utils import extract_boxed_text, seed_everything
from .inference import predict_for_question, predict

__all__ = [
    'ValueHead',
    'RewardModelWithValueHead',
    'extract_boxed_text',
    'seed_everything',
    'predict_for_question',
    'predict'
]