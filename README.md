# Healthcare AI
### Chest X-Ray Classification Using Deep Learning and Explainable AI

**Project status:** Project initiation and planning

## 1. Project Overview

Healthcare AI is an educational and research project that aims to explore the classification of chest X-ray images into two dataset-defined categories:

- **NORMAL**
- **PNEUMONIA**

The project will investigate deep learning and computer vision techniques for medical-image classification, alongside Explainable AI (XAI) methods that help visualize which image regions influenced a model's prediction.

The planned application will provide an image-upload interface, an experimental prediction, and a Grad-CAM visualization where supported.

> **Important disclaimer:** This is an educational/research prototype, not a certified medical device or clinically validated diagnostic system. It must not be used to diagnose, rule out, or treat disease, or to make patient-care decisions.

## 2. Problem Statement

Reviewing large volumes of chest X-ray images can be time-consuming. Relevant visual patterns may be subtle, image quality can vary, and different conditions can have overlapping appearances.

This project explores whether a deep-learning model can learn patterns in a selected chest X-ray dataset and perform an initial image-classification task. It will also investigate how visual explanation methods can help examine model behaviour.

## 3. Proposed Solution

The proposed system will:

1. Accept a chest X-ray image.
2. Validate the uploaded file.
3. Preprocess the image using a consistent pipeline.
4. Pass the image to a trained deep-learning model.
5. Predict one of the dataset-defined classes: NORMAL or PNEUMONIA.
6. Display the model output score with appropriate caution.
7. Generate a Grad-CAM heatmap when supported.
8. Present the result through a web interface.
9. Provide prediction functionality through a REST API.

## 4. Project Objectives

- Explore and prepare a suitable, permitted chest X-ray dataset.
- Perform exploratory data analysis and image-quality checks.
- Build a reproducible image-preprocessing pipeline.
- Train a baseline Convolutional Neural Network (CNN).
- Experiment with suitable transfer-learning architectures.
- Evaluate models on held-out data.
- Implement Grad-CAM as an exploratory explainability method.
- Develop an inference API using FastAPI.
- Build an interactive interface using Streamlit.
- Add automated tests and document limitations.

## 5. System Architecture

The proposed architecture separates dataset preparation, model development, inference, explainability, and application delivery.

```mermaid
flowchart TD
    A["Chest X-ray Dataset"] --> B["Data Exploration"]
    B --> C["Image Validation and Preprocessing"]
    C --> D["Training / Validation / Test Splits"]
    D --> E["Deep Learning Model"]
    E --> F["Model Evaluation"]
    E --> G["Prediction Engine"]
    G --> H["Grad-CAM Explanation"]
    G --> I["FastAPI Backend"]
    H --> I
    I --> J["Streamlit Web Application"]
    J --> K["Prediction and Visualization"]
```

## 6. Machine Learning Workflow

```mermaid
flowchart LR
    A["Dataset"] --> B["Data Cleaning"]
    B --> C["Preprocessing"]
    C --> D["Model Training"]
    D --> E["Validation"]
    E --> F["Held-out Testing"]
    F --> G["Performance Evaluation"]
```

## 7. Planned Features

| Feature | Description |
|---|---|
| Image Upload | Upload a chest X-ray image |
| Input Validation | Check file type, size, and readability |
| Image Preprocessing | Resize and normalize images consistently |
| AI Classification | Predict NORMAL or PNEUMONIA |
| Output Score | Display the model's output score with a caution |
| Explainable AI | Generate Grad-CAM heatmaps where supported |
| Web Interface | Upload images and view results |
| REST API | Provide model inference through FastAPI |
| Model Evaluation | Report classification metrics and errors |
| Automated Testing | Test preprocessing, prediction, and API behaviour |

## 8. Technology Stack

| Category | Planned Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, OpenCV |
| Deep Learning | TensorFlow/Keras or PyTorch |
| Model Architectures | Baseline CNN, selected transfer-learning models |
| Explainable AI | Grad-CAM |
| Backend | FastAPI |
| Frontend | Streamlit |
| Testing | pytest |
| Version Control | Git and GitHub |
| Containerization | Docker (optional) |

Final framework and model choices will be confirmed during implementation and recorded with their versions.

## 9. Proposed Project Structure

```text
healthcare-ai/
│
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .env.example
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/
│   └── healthcare_ai/
│       ├── config.py
│       ├── data/
│       │   ├── load_data.py
│       │   └── preprocess.py
│       ├── models/
│       │   ├── train.py
│       │   ├── predict.py
│       │   └── evaluate.py
│       └── explainability/
│           └── gradcam.py
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── app/
│   └── streamlit_app.py
│
├── tests/
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   └── test_api.py
│
├── models/
├── reports/
└── docs/
    ├── DATASET.md
    ├── METHODOLOGY.md
    ├── API.md
    └── LIMITATIONS.md
```

This is the proposed structure. Directories and files will be added as implementation progresses. Large datasets and model artifacts should not be committed to Git unless an approved storage approach is selected.

## 10. Dataset Plan

A candidate dataset for initial investigation is:

**Chest X-Ray Images (Pneumonia) — Kaggle**

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Before using this dataset, review and document:

- Licence and terms of use.
- Dataset source and version/access date.
- Class labels and class distribution.
- Image formats, dimensions, and quality.
- Known dataset limitations and potential bias.
- Whether the permitted use matches this project's purpose.

The dataset is a candidate, not an automatically approved source. Do not commit the full dataset or any private, restricted, or identifiable patient images to GitHub.

## 11. Data Preparation Requirements

The data pipeline is planned to:

- Read and inspect the documented dataset structure.
- Count images in each class.
- Identify corrupt, unreadable, or unexpected files.
- Check for duplicate images where feasible.
- Apply consistent resizing, channel handling, and normalization.
- Create reproducible training, validation, and test partitions.
- Apply data augmentation only to training data.
- Prevent data leakage between partitions.

If patient identifiers or grouping metadata are available, partitions should be created by patient/group. If such metadata is unavailable, that limitation must be documented.

## 12. Model Development Plan

### 12.1 Baseline model

Develop a Convolutional Neural Network (CNN) as the initial baseline.

### 12.2 Transfer learning

Experiment with suitable pretrained architectures, such as ResNet or DenseNet, depending on framework compatibility, dataset constraints, and available computing resources.

### 12.3 Experiment tracking

For each experiment, record:

- Model architecture and version.
- Dataset source/version and split method.
- Preprocessing configuration.
- Random seed and hyperparameters.
- Training hardware and duration.
- Model-selection method.
- Validation and held-out test results.

## 13. Model Evaluation

The project will evaluate models using multiple metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Reliability of positive predictions |
| Recall / Sensitivity | Ability to identify positive cases |
| Specificity | Ability to identify negative cases |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Breakdown of prediction errors |
| ROC-AUC | Class separation, where appropriate |

Evaluation will include class-wise results and discussion of false positives, false negatives, class imbalance, potential bias, and generalization limitations. Accuracy alone is not sufficient evidence of model quality.

The held-out test set must not be used for model tuning or selection.

## 14. Explainable AI — Grad-CAM

Grad-CAM is planned to provide a visual indication of image regions that influence a model's prediction.

Planned work:

- Implement Grad-CAM for the selected supported model.
- Generate heatmaps for selected predictions.
- Display the heatmap alongside the original image.
- Check that heatmaps are correctly aligned with the input.
- Document examples and limitations.

Grad-CAM is an exploratory visualization. It does not prove that the model is reasoning correctly, identify a disease with certainty, or establish clinical validity.

## 15. Backend and API Plan

The planned backend will use FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Basic service health check |
| POST | `/predict` | Accept an image and return model output |

The prediction response is expected to include:

- Predicted dataset class.
- Model output score.
- Model version.
- Research-use disclaimer.
- Optional Grad-CAM image or reference.

The implementation must handle unsupported file types, empty uploads, corrupt images, oversized files, missing model artifacts, and inference errors. Exact request/response schemas and status codes will be documented when implemented.

## 16. Frontend Plan

The planned Streamlit interface will provide:

1. Project introduction and research-only disclaimer.
2. Supported file formats and upload guidance.
3. Chest X-ray image upload.
4. Uploaded-image preview.
5. Prediction action and loading state.
6. Predicted dataset class and model output score.
7. Grad-CAM visualization when available.
8. Clear error messages.
9. Explanation of model limitations.

The interface must not tell a user that they have pneumonia or provide treatment advice.

## 17. Functional Requirements

| ID | Requirement |
|---|---|
| FR-01 | Load images from the documented dataset structure. |
| FR-02 | Report dataset class counts and basic image properties. |
| FR-03 | Detect and report unreadable or unsupported images. |
| FR-04 | Apply consistent preprocessing during training and inference. |
| FR-05 | Create reproducible data partitions and prevent leakage where possible. |
| FR-06 | Train and record a baseline CNN experiment. |
| FR-07 | Evaluate at least one transfer-learning candidate if resources permit. |
| FR-08 | Generate the agreed model evaluation metrics. |
| FR-09 | Load a selected model artifact and return a prediction. |
| FR-10 | Generate Grad-CAM output for a supported model, if included in final scope. |
| FR-11 | Provide an image-prediction API. |
| FR-12 | Return clear errors for invalid input and inference failures. |
| FR-13 | Provide a web interface for upload and result display. |
| FR-14 | Display research-use limitations in the API/UI. |
| FR-15 | Document setup, dataset acquisition, training, evaluation, and inference. |

## 18. Non-Functional Requirements

- **Reproducibility:** Record data versions, configurations, seeds, and dependencies.
- **Reliability:** Handle invalid uploads and inference failures safely.
- **Security:** Validate uploaded files and protect secrets.
- **Privacy:** Avoid storing uploaded images by default; document any temporary storage and cleanup.
- **Maintainability:** Keep data, model, API, UI, and tests modular.
- **Usability:** Provide clear instructions, feedback, and error messages.
- **Portability:** Document environment setup and dependencies.
- **Performance:** Measure inference latency on documented hardware rather than assuming a speed target.
- **Observability:** Log operational errors without logging image contents or sensitive data.

## 19. Testing Plan

Planned testing includes:

**Unit tests**
- Image loading and validation.
- Preprocessing consistency.
- Class mapping.
- Model output shape and values.
- Grad-CAM output generation.

**Integration tests**
- API health endpoint.
- Valid prediction request.
- Invalid upload handling.
- Missing model handling.
- UI-to-API flow, if applicable.

**Model validation**
- Evaluation on held-out data.
- Correct metric computation.
- No overlap between recorded data partitions.
- Inference preprocessing matches training preprocessing.

## 20. Security, Privacy and Limitations

- Do not commit patient-identifiable, private, or restricted medical data.
- Do not commit API keys, passwords, or credentials.
- Keep secrets in environment variables and commit only an example configuration.
- Validate file content, file type, and upload size.
- Use safe temporary-file handling and cleanup.
- Do not log image contents or sensitive information.
- Document dataset bias, label quality, and generalization limits.
- Model scores are not the same as clinical certainty.
- Do not use model output for diagnosis or treatment.

## 21. Standards and Quality Considerations

The project may consult selected concepts from:

- **ISO 13485:** Quality-management concepts relevant to medical devices.
- **ISO 14971:** Medical-device risk-management concepts.
- **ISO/IEC 27001:** Information-security management.
- **ISO/IEC 25010:** Software product quality model.

Referencing these standards does not mean this project is ISO-certified, compliant, clinically validated, or approved for medical use. Formal conformity would require an appropriate scope, evidence, and assessment.

## 22. Implementation Roadmap

| Phase | Planned Work | Expected Evidence |
|---|---|---|
| 1 | Project initiation and repository setup | Project baseline |
| 2 | Dataset source and terms review | Dataset documentation |
| 3 | Data exploration and quality checks | EDA notebook/report |
| 4 | Preprocessing and data splitting | Tested data pipeline |
| 5 | Baseline CNN training | Experiment record |
| 6 | Transfer-learning experiments | Model comparison |
| 7 | Model evaluation | Held-out evaluation report |
| 8 | Grad-CAM implementation | Heatmap examples and tests |
| 9 | FastAPI backend | API and integration tests |
| 10 | Streamlit frontend | Working demonstration |
| 11 | Security, testing and documentation review | Release checklist |
| 12 | Optional deployment | Deployment guide and health check |

## 23. Acceptance Criteria

The initial research prototype may be considered ready for demonstration when:

- Dataset source and permitted-use review are documented.
- Data preparation and split logic are reproducible.
- A baseline model has been trained and evaluated on held-out data.
- Evaluation metrics and limitations are reported.
- The inference pipeline returns the expected class and score format.
- The API handles valid and invalid requests safely.
- The interface supports image upload and result display.
- Grad-CAM is implemented and tested if included in the final scope.
- Automated tests pass in the documented environment.
- No private data, secrets, or restricted files are committed.
- Setup and usage documentation is complete.
- Research-only disclaimers are visible.

These criteria establish software/research demonstration readiness only. They do not establish clinical safety or diagnostic performance.

## 24. Project Risks and Mitigation

| Risk | Mitigation |
|---|---|
| Dataset licence does not permit intended use | Review terms before use |
| Dataset bias or weak labels | Document limitations and avoid clinical claims |
| Data leakage | Use documented splits and patient grouping when possible |
| Model overfitting | Use validation and held-out testing |
| Class imbalance | Report class-wise metrics |
| Limited computing resources | Start with a small baseline and record hardware |
| Misleading heatmaps | Explain Grad-CAM limitations |
| Unsafe uploads | Validate file content and size |
| Accidental secret/data commit | Maintain `.gitignore` and review commits |
| Deployment misconfiguration | Use safe configuration, HTTPS, and controlled errors |

## 25. Current Project Status

**Status: Project Initiation and Planning**

- [ ] Project scope confirmed
- [ ] Dataset source and terms reviewed
- [ ] Exploratory data analysis completed
- [ ] Preprocessing pipeline implemented
- [ ] Baseline CNN trained
- [ ] Transfer-learning experiments completed
- [ ] Model evaluation completed
- [ ] Grad-CAM implemented and tested
- [ ] FastAPI backend implemented
- [ ] Streamlit interface implemented
- [ ] Automated tests passing
- [ ] Security and privacy review completed
- [ ] Documentation completed
- [ ] Demonstration checks passed

Only mark an item complete after the corresponding work has been implemented and verified.

## 26. License

A suitable open-source licence will be selected after reviewing the licences and terms of the datasets, pretrained weights, and third-party components used in the project.
