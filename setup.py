from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="deep-nonlinear-causality",
    version="1.3.0",
    author="Dr. Abdullah Mohammad Ghazi Al khatib",
    author_email="abduall.kh.foas@aspu.edu.sy",
    maintainer_email="genius.275@hotmail.com",
    description="Calibrated Multivariate and Panel Nonlinear Granger Causality with Effect Sizes, Parallel Inference, and Publication Figures",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ABDULLAH-AL-KHATIB/deep-nonlinear-causality",
    license="MIT",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Financial and Insurance Industry",
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "joblib>=1.1.0",
        "matplotlib>=3.5.0",
    ],
    extras_require={
        "all": [
            "tensorflow>=2.6.0",
            "xgboost>=1.5.0",
            "lightgbm>=3.3.0",
            "pytest>=7.0.0",
        ]
    },
)
