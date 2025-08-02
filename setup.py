from setuptools import setup, find_packages

setup(
    name="culinary-recommender",
    version="0.1.0",
    description="Local Culinary Recommender System for Chennai",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.5.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.2.0",
        "spacy>=3.5.0",
        "nltk>=3.8.0",
        "fastapi>=0.95.0",
        "uvicorn>=0.20.0",
        "requests>=2.28.0",
        "beautifulsoup4>=4.11.0",
        "python-dotenv>=1.0.0",
        "tqdm>=4.64.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.2.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "jupyter>=1.0.0",
        ]
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)