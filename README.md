# Placement Prediction System Setup

## ✅ GOOD NEWS: Python is already installed!
I found a compatible Python version on your system at:
`C:\Users\Baby Mumthas\AppData\Local\Programs\Python\Python311\python.exe`

You don't need to download anything new if you use this specific python.

## 🚀 How to Run (The Easy Way)

I have set up a virtual environment for you in the `venv` folder. To run the code, simply use these commands in your terminal:

1.  **Install Dependencies** (only needed once):
    ```powershell
    & ".\venv\Scripts\pip" install numpy pandas tensorflow scikit-learn
    ```

2.  **Run the Prediction**:
    ```powershell
    & ".\venv\Scripts\python" placement_prediction.py
    ```

## 🛠️ Option 2: Fix your Global Python (If you prefer)
If you want `python` to work everywhere in your terminal without typing the full path:

1.  Press `Win + R` and type `sysdm.cpl`, then hitting Enter.
2.  Go to the **Advanced** tab -> **Environment Variables**.
3.  Under **User variables** for Baby Mumthas, find `Path` and click **Edit**.
4.  Click **New** and add these two lines:
    *   `C:\Users\Baby Mumthas\AppData\Local\Programs\Python\Python311\`
    *   `C:\Users\Baby Mumthas\AppData\Local\Programs\Python\Python311\Scripts\`
5.  Move them to the **TOP** of the list (above `C:\msys64\...`).
6.  Click OK, OK, OK.
7.  Restart your terminal.

Now `python` will refer to the standard Python 3.11!
