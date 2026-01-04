# Car Vision: Brand, Model, and Year Recognition

This project is a web service that can identify the brand, model, and year of a car from an image. It uses a deep learning model built with PyTorch and is served via a FastAPI application.

## Goals and Limitations

The primary goals of the Car Vision: Brand, Model, and Year Recognition project are:

* Automated Vehicle Identification
Provide an automated way to identify a car’s brand, model, and production year from a single image without relying on license plates or external databases.

* Hierarchical Classification
Leverage hierarchical structure (brand → model → year) to:

* Improve prediction consistency

* Reflect real-world relationships between classes

* Reduce logically invalid predictions (e.g., wrong model for a brand)

* Production-Ready Inference Service
Deliver a deployable ML service with:

* FastAPI-based REST interface

* Docker and Kubernetes support

* Clear health checks and predictable latency

* Extensibility and Experimentation
Enable future improvements such as:

* Adding more brands/models

* Re-training with additional datasets

* Swapping backbones or improving heads independently

## Features

*   **Hierarchical Car Classification**: Predicts the brand, model, and year of a car.
*   **FastAPI Web Service**: Provides a simple and fast REST API for predictions.
*   **Dockerized**: The application is containerized for easy deployment.
*   **Kubernetes-Ready**: Includes a Helm chart for deploying to a Kubernetes cluster.

## Project Structure

*   `src/`: Contains the source code for the FastAPI application.
    *   `app.py`: The main FastAPI application file.
    *   `model.py`: Defines the `HierCarNet` model.
    *   `service.py`: The `ModelService` class that handles model loading and prediction.
    *   `transform.py`: Image transformation pipeline.
*   `charts/`: Contains the Helm chart for Kubernetes deployment.
*   `data/`: Contains the dataset.
    *   `stanford_cars.zip`: The original dataset.
    *   `by_brand_model_year/`: The preprocessed dataset.
*   `Pytorch_model_training.ipynb`: Jupyter Notebook for model training.
*   `rerange_dataset.py`: Script for preprocessing the dataset.
*   `Dockerfile`: For building the Docker image.
*   `pyproject.toml`: Python project metadata and dependencies.
*   `best_model.pth`: The trained model checkpoint.

## Model

The model is a hierarchical neural network that uses a ResNet-50 backbone. It has three separate fully connected layers (heads) to predict the brand, model, and year of the car.

The model was trained on the [Stanford Cars Dataset](https://www.kaggle.com/datasets/jessicali9530/stanford-cars-dataset). The training process is documented in the `Pytorch_model_training.ipynb` notebook.

## Data Preprocessing

The original Stanford Cars dataset is not structured in a way that is convenient for training a hierarchical model. The `rerange_dataset.py` script is used to preprocess the dataset and organize it into a hierarchical directory structure: `brand/model/year/image.jpg`.

To run the script, you will need to download the dataset and place it in the `data` directory. Then, you can run the following command:

```bash
python rerange_dataset.py
```

This will create a new directory called `data/by_brand_model_year` with the preprocessed data.

## API

The application exposes the following endpoints:

*   `GET /health`: A health check endpoint. Returns `{"status": "ok"}`.
*   `POST /predict-image`: The main prediction endpoint.

### Prediction Endpoint (`/predict-image`)

*   **Method**: `POST`
*   **Form Data**: `file` (the image file to be classified, must be in JPEG or PNG format).
*   **Success Response (200)**:
    ```json
    {
      "brand": "Predicted Brand",
      "model": "Predicted Model",
      "year": "Predicted Year"
    }
    ```
*   **Error Response (400)**: If the file is not a JPEG or PNG image.

## Getting Started

To run the application locally, you will need Python 3.13 and `uv`.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repo-name.git
    cd your-repo-name
    ```

2.  **Install dependencies:**
    ```bash
    uv pip install --system --no-cache-dir -r pyproject.toml
    ```

3.  **Run the application:**
    ```bash
    export PYTHONPATH="/path/to/your/project/src"
    uvicorn src.app:app --host 0.0.0.0 --port 8000
    ```

The application will be available at `http://localhost:8000`.

## Deployment

### Docker

The application can be built and run as a Docker container.

1.  **Build the Docker image:**
    ```bash
    docker build -t car-vision:latest .
    ```

2.  **Run the Docker container:**
    ```bash
    docker run -p 8000:8000 car-vision:latest
    ```

### Kubernetes

A Helm chart is provided for deploying the application to a Kubernetes cluster.

1.  **Navigate to the chart directory:**
    ```bash
    cd charts/car-vision
    ```

2.  **Install the Helm chart:**
    ```bash
    helm install car-vision .
    ```

You can customize the deployment by editing the `values.yaml` file. For example, to enable GPU support, you would uncomment the `nvidia.com/gpu` line in the resources section.

## Future Work

*   Improve model accuracy.
*   Add support for more car models and years.
*   Create a web-based user interface for uploading images.
*   Add authentication to the API.
