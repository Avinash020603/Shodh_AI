# Lending Club: Default Prediction & Profit Policy Analysis

This project analyzes the Lending Club dataset to build and compare two different types of loan approval models:

1.  **Default Prediction (MLP):** A deep learning (MLP) model built with PyTorch to predict the *probability of a loan defaulting*.
2.  **Profit Maximization (XGBoost):** A contextual-bandit model built with XGBoost that directly predicts the *expected financial reward (profit/loss)* of approving a loan.

The script trains both models and then compares the financial outcomes of three different loan approval policies on a time-held test set (data from 2018):

* **Policy 1: Contextual Bandit (CB):** Approves a loan only if its predicted reward is > $0.
* **Policy 2: DL @ 0.50:** A standard policy that approves loans if the MLP-predicted default probability is < 50%.
* **Policy 3: DL @ Optimal:** A profit-optimized policy that finds the MLP default probability threshold that maximizes overall profit on the test set.

## Requirements

* Python 3.8+
* A Kaggle Account & API Key (for downloading the data)

## How to Reproduce Findings

Follow these steps to set up the environment, download the data, and run the complete analysis.

### 1. Setup Python Environment

1.  Download the project files (`shodh.py` and this `README.md`).
2.  Create and activate a Python virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```
3.  Install all required packages from the `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```

### 2. Download Dataset from Kaggle

1.  You must have a Kaggle API key (`kaggle.json`). You can get this from your Kaggle account settings page.
2.  Place the `kaggle.json` file in its default location (`~/.kaggle/kaggle.json` on Linux/macOS or `C:\Users\<Your-Username>\.kaggle\kaggle.json` on Windows).
3.  Create a new folder to hold the data:
    ```bash
    mkdir data
    ```
4.  Use the Kaggle CLI to download the dataset into this `data/` folder:
    ```bash
    kaggle datasets download -d wordsforthewise/lending-club -p data/
    ```
5.  Unzip the downloaded file. The script needs the `.csv.gz` file inside the zip.
    ```bash
    unzip data/lending-club.zip -d data/
    ```
    This will extract `accepted_2007_to_2018Q4.csv.gz` into the `data/` folder.

### 3. Modify `shodh.py` for Local Paths

The original script is hard-coded to read from a `/kaggle/input/` directory, which won't exist on your local machine. You must change one line to point to the `data/` folder you just created.

1.  Open `shodh.py` in a text editor.
2.  Find the following line (around line 28):
    ```python
    df = pd.read_csv("/kaggle/input/lending-club/accepted_2007_to_2018Q4.csv.gz", low_memory=False)
    ```
3.  **Change it** to point to your new `data` folder:
    ```python
    df = pd.read_csv("data/accepted_2007_to_2018Q4.csv.gz", low_memory=False)
    ```
4.  (Optional) You can also safely delete the first two cells (lines 10-24) from `shodh.py`, as they are specific to the Kaggle notebook environment and are not needed for this local run.

### 4. Run the Analysis

You can now run the entire pipeline from your terminal:

```bash
python shodh.py
```

## Expected Output

When the script runs, you will see:
* Console output showing data preprocessing steps.
* MLP training progress for each epoch (e.g., `Epoch 01 | VAL AUC=...`).
* Final test results (AUC and F1) for the default prediction model.
* A comparison of the Estimated Policy Value (average profit per applicant) for the three policies (CB, DL@0.50, DL@Optimal).
* A new folder named `artifacts/` will be created, containing all the saved models (`.pt`), preprocessor (`.pkl`), and predictions (`.npy`).
* Several plot windows will appear at the end, visually comparing the performance and reward distributions of the different policies.
