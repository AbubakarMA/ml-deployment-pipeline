from setuptools import setup, find_packages
setup(
    name="ml-deployment-pipeline",
    version="0.1.0",
    author="Abubakar Mamudu Alutiba",
    author_email="Alutiba04@gmail.com",
    description="Production ML pipeline: MLflow tracking, FastAPI serving, drift monitoring",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24","pandas>=2.0","scikit-learn>=1.3","xgboost>=1.7",
        "mlflow>=2.8","fastapi>=0.104","uvicorn>=0.24","pydantic>=2.0","joblib>=1.3",
    ],
    extras_require={"dev":["pytest>=7.4","httpx>=0.25","matplotlib>=3.7"]},
)
