"""
AI FaceShield — pytest configuration
"""
import sys
import os

# Make backend and utils importable from test files
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
