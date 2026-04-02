# Vocal-PD-Classifier: Run Instructions (Windows PowerShell)

This guide covers the entire lifecycle of the project, from starting the MLflow tracking server to training the models and spinning up the web application.

## Prerequisites

Before starting, ensure:

1. **Docker Desktop** is open and running on your machine.
2. Your Python virtual environment (`.venv`) is created and requirements are installed.
3. Your audio files and metadata Excel sheet are placed in the correct subdirectories inside the `data/` folder.

---

## Step 1: Allow PowerShell Scripts (One-Time Setup)

By default, Windows blocks custom scripts from running. Open your PowerShell terminal in the `Vocal_PD_Project` root directory and run this command to allow scripts for your current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Step 2: Start the MLflow Tracking Server

Because the training scripts log their metrics and hyperparameters to MLflow, the MLflow container must be running before you start training.

```powershell
docker compose up -d mlflow
```

Wait about 5–10 seconds after running this to ensure MLflow has fully initialized on port 5000.

## Step 3: Train the Models

Run the training script. This will use your local Python virtual environment to execute both Pipeline 1 (Machine Learning) and Pipeline 2 (Deep Learning). It will read your audio data, train the models, generate SHAP/Grad-CAM artifacts, and export the registries to the `outputs/` folder.

```powershell
.\\scripts\\train.ps1
```

**Note:** This step will take some time depending on the size of your dataset and your computer's processing power. Wait until the console prints `[OK] All models have been successfully trained.`

## Step 4: Launch the API and Frontend

Once the models are trained and your `outputs/` folder is populated, run the setup script to build and start the API and Frontend containers.

```powershell
.\\scripts\\full_stack_setup.ps1
```

Under the hood, this script safely creates any missing directories and runs:

```powershell
docker compose up --build -d fastapi frontend
```

## Step 5: Access Your Application

Everything is now networked and running. Open your web browser and navigate to the following URLs:

- **React Dashboard:** `http://localhost:3000`  
  Use this to upload WAVs and test the models.
- **MLflow Tracking UI:** `http://localhost:5000`  
  Use this to review your training metrics and fold comparisons.
- **FastAPI Backend Swagger:** `http://localhost:8000/docs`  
  Use this to see the raw API schemas.

## How to Shut Everything Down

When you are finished working on the project for the day, you can stop all running Docker containers to free up memory:

```powershell
docker compose down
```

## Future Retraining

If you add more WAV files to your `data/` folder in the future, you only need to run these three commands to update the entire application:

```powershell
docker compose up -d mlflow

.\\scripts\\train.ps1

docker compose up --build -d fastapi frontend
```

This rebuilds the API so it loads the newest timestamped output folder.

And to restart fastapi to enable new model train, 

```powershell
docker compose restart fastapi
