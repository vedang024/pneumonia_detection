# Healthcare AI

Follow these steps to set up and run the Chest X-ray Pneumonia Detection application on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/vedang024/REPOSITORY_NAME.git
cd REPOSITORY_NAME
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv health
```

**Windows (PowerShell):**
```powershell
.\health\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source health/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Application

Before starting the application:

- Ensure the trained model and required model artifacts are available in their expected project directories.
- Verify the configuration file paths in `config.yaml`.
- Ensure the backend and frontend API URL configurations point to the correct local backend address.

> **Note:** The repository must include the trained model artifacts required for inference. Training the model again is not necessary to run predictions.

### 5. Start the FastAPI Backend

Open a terminal from the project root directory, activate the virtual environment and run:

```bash
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

The backend will be available at:

- API Base URL: http://127.0.0.1:8000
- Interactive API Documentation: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/api/health

Keep this terminal running.

### 6. Start the Streamlit Frontend

Open a **second terminal**, navigate to the project root and activate the same virtual environment.

Run:

```bash
streamlit run streamlit_app.py
```

The Streamlit interface will open in your browser, typically at:

http://localhost:8501

### 7. Using the Application

1. Open the Streamlit application in your browser.
2. Upload a chest X-ray image.
3. Submit the image for prediction.
4. View the predicted classification: NORMAL or PNEUMONIA.
5. Examine the prediction confidence and Grad-CAM visualization, where available.

The Streamlit frontend communicates with the FastAPI backend, which loads the saved trained model and performs inference.

### Application Architecture

```text
             User
              |
              v
      Streamlit Frontend
        (Port 8501)
              |
              | HTTP Request
              v
       FastAPI Backend
        (Port 8000)
              |
              v
      Prediction Pipeline
              |
              v
       Saved Trained Model
              |
              v
       Prediction Response
              |
              v
      Streamlit Interface
```

### Troubleshooting

- **ModuleNotFoundError:** Ensure the virtual environment is activated and all dependencies are installed.
- **Backend connection error:** Verify that the FastAPI server is running on port 8000 and that the frontend uses the correct API URL.
- **Model file not found:** Ensure the required trained model artifacts are present at the configured paths.
- **Port already in use:** Stop the process occupying the port or configure the application to use another available port.

