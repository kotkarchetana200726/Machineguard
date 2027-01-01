# MachinaGuard

MachinaGuard is a learning project for predictive maintenance. Its long-term
goal is to use industrial sensor data to predict machine failures and eventually
serve a trained model through a low-latency FastAPI API.

The initial focus is deliberately smaller: set up the project and prepare for
dataset exploration and machine-learning training. No dataset, trained model,
or prediction endpoint is included yet.

## Project structure

```text
MachinaGuard/
|-- data/
|   |-- raw/                 # Original datasets; keep source files unchanged
|   `-- processed/           # Cleaned or transformed datasets
|-- notebooks/               # Exploratory analysis and experiments
|-- src/
|   `-- machinaguard/        # Reusable project Python code
|-- tests/                   # Automated tests added as the project grows
|-- .gitignore               # Files and local data Git should ignore
|-- README.md                # Project overview and setup instructions
`-- requirements.txt         # Python libraries for exploration and training
```

The `.gitkeep` files are placeholders so the empty data, notebook, and test
directories can be tracked before they contain project files.

## Setup on Windows (PowerShell)

From the project root, create a virtual environment if you do not already have
one, activate it, and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell activation is unavailable, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Verify the setup

Run this command from the project root. It imports the main data and machine
learning libraries and prints their installed versions:

```powershell
python -c "import numpy, pandas, matplotlib, seaborn, sklearn; print('Setup OK'); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__)"
```

When using the direct-Python alternative above, replace `python` with
`.\.venv\Scripts\python.exe`.

## Next step

Choose a suitable machine sensor dataset, document its source and columns, and
begin exploring it in a notebook before building a training pipeline.
