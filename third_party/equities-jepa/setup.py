from setuptools import setup, find_packages

setup(
    name="equitiesjepa",
    version="1.0.0",
    description="Self-supervised learning of market regimes via JEPA",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "zarr>=2.16.0",
        "pandas>=2.0.0",
        "polars>=0.19.0",
        "pyarrow>=14.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "scikit-learn>=1.0.0",
        "hmmlearn>=0.3.0",
        "joblib>=1.3.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "wandb>=0.15.0",
            "huggingface_hub>=0.20.0",
        ],
    },
)



