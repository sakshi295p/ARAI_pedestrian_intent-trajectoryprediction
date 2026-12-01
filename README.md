 🚶 Pedestrian Intent & Trajectory Prediction

 An End-to-End Machine Learning Project
##1. Define the Business Problem

In real-world traffic environments, predicting pedestrian movement is a major challenge for autonomous vehicles and Advanced Driver Assistance Systems (ADAS).
 
Unexpected pedestrian movements, complex road conditions, and interactions between pedestrians and vehicles can increase the risk of road accidents.

**Problem Statement:**

Develop a machine learning-based approach to analyse pedestrian behaviour, identify their intentions, and predict their future trajectories using real-world traffic data.

**Business Objective:**
- Improve pedestrian safety in intelligent transportation systems.
- Anticipate pedestrian movement to support collision avoidance.
- Understand pedestrian interactions with surrounding objects and traffic environments.
- Explore predictive approaches that can assist autonomous driving systems.

## 2. Data Collection

The project uses the **IDD-PeD (Indian Driving Dataset – Pedestrian)** dataset.

IDD-PeD provides pedestrian-related data collected from real-world Indian traffic scenarios, capturing diverse road environments and pedestrian behaviours.

The dataset serves as the foundation for analysing pedestrian movements and developing trajectory prediction models.

**Data includes:**
- Pedestrian annotations.
- Pedestrian bounding boxes.
- Pedestrian identities (where available).
- Video sequences and associated frames.
- Temporal movement information.

## 3. Data Cleaning

Raw pedestrian data needs to be processed before it can be used for model development.

The cleaning process focuses on:
- Handling missing or incomplete annotations.
- Identifying inconsistent pedestrian IDs.
- Checking invalid or incorrect bounding box coordinates.
- Removing duplicate or corrupted records.
- Ensuring consistency across video frames.
- Organising sequential pedestrian observations.

## 4. Exploratory Data Analysis (EDA)

EDA helps understand pedestrian movement patterns and identify meaningful trends in the dataset.

**Key analysis areas:**
- Distribution of pedestrians across video sequences.
- Pedestrian movement patterns across frames.
- Analysis of pedestrian bounding box dimensions.
- Pedestrian trajectory visualisation.
- Identification of frequently observed movement patterns.
- Analysis of pedestrian interactions and surrounding traffic conditions.

**Visualisations:**
- Pedestrian trajectories across video frames.
- Bounding box distributions.
- Frame-wise pedestrian counts.
- Spatial distribution of pedestrian positions.

## 5. Feature Engineering

Feature engineering involves extracting meaningful information from raw pedestrian observations to improve prediction performance.

**Potential features include:**
- Bounding box coordinates.
- Pedestrian position (X, Y).
- Velocity and acceleration.
- Direction of movement.
- Historical trajectory sequences.
- Temporal information.
- Relative positions of neighbouring pedestrians.

These features can help models learn pedestrian movement patterns and predict future positions.

## 6. Model Training

Different machine learning and deep learning approaches are explored for pedestrian intention and trajectory prediction.

**Models and architectures explored:**
- Social-LSTM
- SGNet
- MTN
- BITRAP
- PIE-based prediction approaches

The models are studied to understand how temporal dependencies, pedestrian interactions, and historical movement patterns influence future trajectory prediction.

## 7. Model Evaluation

Model performance is evaluated using appropriate trajectory prediction metrics.

**Evaluation metrics:**

- **Average Displacement Error (ADE):** Measures the average distance between predicted and ground-truth pedestrian positions over the prediction horizon.
- **Final Displacement Error (FDE):** Measures the distance between the predicted and ground-truth positions at the final prediction timestep.

Model comparisons help identify the strengths and limitations of different prediction approaches.

## 8. Hyperparameter Tuning

Hyperparameter tuning aims to improve model performance by experimenting with different training configurations.

Parameters that can be explored include:
- Learning rate.
- Batch size.
- Number of training epochs.
- Hidden layer dimensions.
- Optimiser selection.
- Observation and prediction sequence lengths.

The objective is to identify configurations that improve prediction accuracy while maintaining efficient training.

## 9. Model Deployment

The deployment stage focuses on making trained models accessible for inference and prediction.

Potential deployment components include:
- Loading trained model checkpoints.
- Processing incoming pedestrian observations.
- Generating future trajectory predictions.
- Visualising predicted trajectories alongside observed movement.
- Integrating predictions into a demonstration pipeline.

## 10. Model Monitoring & Maintenance

Continuous monitoring helps ensure that deployed models remain reliable under changing real-world traffic conditions.

Key considerations include:
- Monitoring prediction errors over time.
- Evaluating performance on new traffic scenarios.
- Identifying changes in pedestrian movement patterns.
- Periodically retraining models with updated data.
- Improving model robustness and reliability.

---

## 🛠️ Technology Stack

- **Programming:** Python
- **Domain:** Machine Learning, Deep Learning, Computer Vision
- **Dataset:** IDD-PeD
- **Concepts:** Pedestrian Intention Recognition, Trajectory Prediction, Spatio-temporal Modelling
- **Evaluation:** ADE, FDE

## 📁 Repository Structure

```text
ARAI_pedestrian_intent-trajectoryprediction/
│
├── BITRAP/
├── Intention/
├── MTN/
├── PIEPredict/
├── SGNet/
├── social-lstm-master/
│
├── data/
│   └── IDDPedestrian/
│
├── envs/
├── outputs/
├── tests/
│
├── check_annotation.py
├── predict_demo.py
├── run_two_models_demo.py
│
└── README.md
```

## 🎯 Project Goal

To explore an end-to-end machine learning pipeline for understanding pedestrian behaviour and predicting future trajectories in complex Indian traffic environments.

**Maintained by:** Sakshi Patil
