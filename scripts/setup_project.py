"""
Setup script to create the complete project directory structure.
Run once at the beginning.
"""

from pathlib import Path

def create_project_structure(base_path: str = "."):
    """Create all necessary directories for the project."""
    
    base = Path(base_path).resolve()
    
    directories = [
        # Configs
        "configs/dataset",
        "configs/model",
        "configs/training",
        "configs/experiment",
        
        # Datasets
        "datasets",
        
        # Models
        "models/components",
        "models/architectures",
        
        # Trainers
        "trainers",
        
        # Utils
        "utils",
        
        # Scripts (already exists, but ensure subdirs)
        "scripts",
        
        # Experiments
        "experiments/runs",
        "experiments/checkpoints",
        "experiments/logs",
        "experiments/results",
        
        # Optional
        "notebooks",
        "tests",
    ]
    
    for dir_path in directories:
        full_path = base / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        
        # Create __init__.py for Python packages
        if dir_path.startswith(('datasets', 'models', 'trainers', 'utils', 'tests')):
            init_file = full_path / '__init__.py'
            if not init_file.exists():
                init_file.touch()
        
        print(f"✓ Created: {full_path}")
    
    print("\n✅ Project structure created successfully!")

if __name__ == "__main__":
    create_project_structure()