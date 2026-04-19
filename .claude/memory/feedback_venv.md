---
name: Python venv path
description: The virtualenv to activate before running any Python scripts in this project
type: feedback
---

Always use the venv at `/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate`.

Run scripts as:
```
source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate && python <script>
```

**Why:** Project dependencies (pandas, xgboost, etc.) are installed in this venv, not in the system Python.

**How to apply:** Any time a Python script needs to be run in this project, prefix with the source activate command.
