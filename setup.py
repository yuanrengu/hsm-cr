from setuptools import setup, find_packages

setup(
    name="hsm-cr",
    version="1.0.0",
    description="Hierarchical Symbolic Memory with Conflict Resolution for Persistent LLM-based Agents",
    author="HSM-CR Team",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[],
    extras_require={
        "llm": ["anthropic>=0.40", "openai>=1.0"],
        "embedding": ["sentence-transformers>=2.2"],
        "nli": ["transformers>=4.30", "torch>=2.0"],
        "all": [
            "anthropic>=0.40",
            "openai>=1.0",
            "sentence-transformers>=2.2",
            "transformers>=4.30",
            "torch>=2.0",
        ],
        "dev": ["pytest", "pyyaml"],
    },
)
