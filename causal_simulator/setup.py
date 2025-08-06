from setuptools import setup, find_packages

setup(
    name="causal_simulator",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "networkx",
        "scipy"
    ]
) 