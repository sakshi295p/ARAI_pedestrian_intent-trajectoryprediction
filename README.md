# 🚶 Pedestrian Intent & Trajectory Prediction
### Deep Learning | Computer Vision | Machine Learning | Intelligent Transportation Systems

## 📌 1. Project Overview

Pedestrian safety is a major challenge in intelligent transportation systems and autonomous driving. Predicting pedestrian behaviour and anticipating their future movements can help reduce potential road accidents and improve vehicle decision-making.

This project focuses on **Pedestrian Intention Recognition and Trajectory Prediction** using deep learning techniques and real-world traffic data.

The project explores two major tasks:

1. **Pedestrian Intention Prediction:** Identifying whether a pedestrian intends to cross the road or not.
2. **Pedestrian Trajectory Prediction:** Predicting the future positions of pedestrians based on their historical movement patterns.

The project uses the IDD-PeD (Indian Driving Dataset – Pedestrian) and explores multiple deep learning architectures to understand pedestrian behaviour in complex Indian traffic environments.

---

## 🎯 2. Business Problem Definition

In real-world traffic scenarios, pedestrians exhibit unpredictable movement patterns. Sudden changes in direction, road-crossing behaviour, and interactions with surrounding vehicles make pedestrian movement difficult to anticipate.

For autonomous vehicles and Advanced Driver Assistance Systems (ADAS), understanding pedestrian intentions and predicting their future trajectories are important for improving road safety.

**Problem Statement:**

Develop a deep learning-based approach to analyse pedestrian behaviour, recognise crossing intentions, and predict future pedestrian trajectories using real-world traffic data.

**Business Objectives:**

- Identify pedestrian crossing and non-crossing intentions.
- Predict future pedestrian movement using historical trajectories.
- Understand the influence of surrounding pedestrians on individual movement.
- Explore deep learning models for pedestrian behaviour analysis.
- Support safer decision-making in intelligent transportation systems.

---

## 📊 3. Data Collection

### Dataset: IDD-PeD

The project explores the IDD-PeD (Indian Driving Dataset – Pedestrian) dataset, which contains pedestrian-related information from real-world Indian traffic scenarios.

**Data components:**

- Pedestrian annotations.
- Bounding box coordinates.
- Pedestrian identities, where available.
- Video sequences and corresponding frames.
- Temporal information for analysing pedestrian movement.

**Data Requirements:**

For intention prediction:
- Video frames.
- Pedestrian observations.
- Crossing and non-crossing labels.

For trajectory prediction:
- Historical pedestrian positions.
- Pedestrian IDs.
- Frame-wise coordinates.
- Future ground-truth positions.

---

## 🧹 4. Data Cleaning & Preprocessing

Raw pedestrian data needs to be processed and organised before model training.

The preprocessing workflow focuses on:

- Understanding annotation formats.
- Handling missing or incomplete annotations.
- Identifying inconsistent pedestrian IDs.
- Checking invalid bounding box coordinates.
- Removing duplicate or corrupted records where applicable.
- Maintaining consistency across sequential video frames.
- Extracting pedestrian coordinates from annotations.
- Preparing sequential observations for trajectory prediction.

The objective is to convert raw pedestrian observations into structured inputs suitable for deep learning models.

---

## 🔍 5. Exploratory Data Analysis (EDA)

EDA helps understand the distribution and characteristics of pedestrian movement patterns.

**Key areas of analysis:**

- Distribution of pedestrians across video sequences.
- Frame-wise pedestrian counts.
- Pedestrian bounding box dimensions.
- Spatial distribution of pedestrian positions.
- Pedestrian movement patterns across consecutive frames.
- Crossing versus non-crossing class distribution.
- Historical trajectory visualisation.
- Analysis of pedestrian interactions.

**Suggested Visualisations:**

- Pedestrian bounding boxes on video frames.
- Pedestrian trajectory plots.
- Frame-wise pedestrian distribution.
- Crossing and non-crossing class distribution.
- Actual versus predicted trajectory plots.

---

## ⚙️ 6. Feature Engineering

Feature engineering involves extracting meaningful information from raw pedestrian observations.

**Potential features for trajectory prediction:**

| Feature | Description |
|---|---|
| X-coordinate | Horizontal pedestrian position |
| Y-coordinate | Vertical pedestrian position |
| Velocity | Rate of change in pedestrian position |
| Acceleration | Rate of change in velocity |
| Direction | Direction of pedestrian movement |
| Historical trajectory | Sequence of previous positions |
| Temporal information | Frame and timestep information |
| Social features | Relative positions of neighbouring pedestrians |

These features help models learn temporal movement patterns and pedestrian interactions.

For intention prediction, video-based spatial and temporal representations are used by the CNN-LSTM approach.

---

## 🧠 7. Model Training & Implementation

The project explores different deep learning architectures for pedestrian intention and trajectory prediction.

### A. Pedestrian Intention Prediction

**Architecture: CNN-LSTM with VGG16**

The intention prediction implementation uses a VGG16-based CNN-LSTM model.

- **CNN (VGG16):** Extracts spatial features from video frames.
- **LSTM:** Learns temporal dependencies from sequential information.
- **Classification Output:** Predicts whether a pedestrian intends to cross or not cross.

Checkpoint evaluated:

`cnnlstm2-vgg16-lausanne-noembedder_with_model.pt`

The reported results are from the saved Lausanne checkpoint at its highest validation accuracy.

### B. Pedestrian Trajectory Prediction

**Architecture: Social-LSTM**

Social-LSTM uses historical pedestrian trajectories and models interactions between neighbouring pedestrians to predict future movement.

The repository also includes implementations or experimental resources associated with:

- Social-LSTM
- Occupancy LSTM
- Vanilla LSTM
- SGNet
- MTN
- BITRAP
- PIE-based prediction approaches

These approaches provide different perspectives on modelling temporal dependencies and pedestrian interactions.

---

## 📈 8. Model Evaluation & Performance Metrics

Model evaluation is performed separately for intention classification and trajectory prediction because they are different machine learning tasks.

### A. Intention Prediction Evaluation

The intention prediction task is a binary classification problem.

**Evaluation Metrics:**

| Metric | Description |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | Percentage of predicted crossing cases that are actually crossing |
| Recall | Percentage of actual crossing cases correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion Matrix | Visualises correct and incorrect classifications |

**Reported Results – Lausanne Checkpoint**

| Evaluation Metric | Result |
|---|---:|
| Accuracy | **93.60%** |
| Precision | 79.07% |
| Recall | 89.47% |
| F1-score | 83.95% |

### Confusion Matrix

| Actual / Predicted | Not Crossing | Crossing |
|---|---:|---:|
| Not Crossing | 156 (TN) | 9 (FP) |
| Crossing | 4 (FN) | 34 (TP) |

**Interpretation:**

- 156 non-crossing cases were correctly classified.
- 34 crossing cases were correctly identified.
- 9 non-crossing cases were incorrectly classified as crossing.
- 4 crossing cases were incorrectly classified as non-crossing.

In pedestrian safety applications, false negatives are particularly important because they represent pedestrians intending to cross who were missed by the model.

**Observation:** The model achieved 93.60% validation accuracy and 89.47% recall, indicating that it identified a high proportion of actual crossing cases in the reported validation results.

### B. Trajectory Prediction Evaluation

Trajectory prediction is a sequence prediction problem in which the model estimates future pedestrian coordinates.

**Evaluation Metrics:**

| Metric | Description |
|---|---|
| ADE (Average Displacement Error) | Average Euclidean distance between predicted and actual positions across future timesteps |
| FDE (Final Displacement Error) | Euclidean distance between predicted and actual positions at the final timestep |
| Mean Error | Mean prediction error reported by the original implementation |
| minADE | Lowest ADE among multiple predicted trajectory samples |
| minFDE | Lowest FDE among multiple predicted trajectory samples |
| Miss Rate | Percentage of predictions exceeding a predefined displacement threshold |

**Mathematical Formulation**

Average Displacement Error:

\[
ADE=\frac{1}{T}\sum_{t=1}^{T}
\sqrt{(x_t-\hat{x}_t)^2+(y_t-\hat{y}_t)^2}
\]

Final Displacement Error:

\[
FDE=\sqrt{(x_T-\hat{x}_T)^2+(y_T-\hat{y}_T)^2}
\]

Where:
- \(x_t,y_t\) represent actual pedestrian coordinates.
- \(\hat{x}_t,\hat{y}_t\) represent predicted coordinates.
- \(T\) represents the prediction horizon.

### Social-LSTM Performance Comparison

The following values are reported in the original Social-LSTM repository's evaluation results.

| Metric | Social-LSTM | Occupancy-LSTM | Vanilla-LSTM |
|---|---:|---:|---:|
| ADE / Average Error | **1.3865** | 2.1105 | 2.1070 |
| FDE / Final Error | **2.0980** | 3.1200 | 3.1140 |
| Mean Error | **0.6750** | 1.1010 | 1.1000 |

**Observation:**

Social-LSTM reports lower ADE, FDE and mean error compared with Occupancy-LSTM and Vanilla-LSTM in the reported evaluation.

These are repository-reported TrajNet-style results and are not a direct evaluation on the IDD-PeD intention prediction validation set.

### Evaluation Limitations

- Intention classification metrics are available for the evaluated Lausanne checkpoint.
- Social-LSTM trajectory metrics are taken from its original repository-reported evaluation.
- The available workspace does not contain trained Social-LSTM checkpoints or precomputed Miss Rate, minADE and minFDE results.
- Intention classification metrics are not applicable to the Social-LSTM trajectory-only implementation.
- The reported results should not be treated as a direct comparison across different datasets and evaluation protocols.

---

## 🎛️ 9. Hyperparameter Tuning

Hyperparameter tuning is important for improving model performance and finding suitable training configurations.

**Parameters that can be explored:**

| Parameter | Purpose |
|---|---|
| Learning Rate | Controls the magnitude of model weight updates |
| Batch Size | Number of samples processed in one training iteration |
| Number of Epochs | Number of complete passes through the training dataset |
| Hidden Dimensions | Controls the size of hidden representations |
| Optimizer | Determines the weight update strategy |
| Observation Length | Number of historical frames used |
| Prediction Horizon | Number of future timesteps predicted |
| Dropout | Helps reduce overfitting |

Potential tuning approaches include grid search, random search and validation-based experimentation.

---

## 🚀 10. Model Deployment

The deployment stage focuses on making trained models accessible for inference.

Potential deployment workflow:

1. Load the trained model checkpoint.
2. Process incoming pedestrian observations.
3. Extract relevant spatial and temporal information.
4. Generate pedestrian intention predictions.
5. Generate future trajectory predictions.
6. Visualise predicted trajectories alongside observed movement.

The repository contains prediction demonstration scripts that can be used to explore model inference.

A complete production deployment pipeline is a future extension of this project.

---

## 🔄 11. Model Monitoring & Maintenance

For real-world applications, continuous monitoring is necessary to ensure model reliability.

Important considerations include:

- Monitoring prediction errors over time.
- Evaluating performance on new traffic scenarios.
- Identifying changes in pedestrian movement patterns.
- Analysing false positives and false negatives.
- Periodically retraining models with updated data.
- Improving robustness under different environmental conditions.

Real-time monitoring and automated retraining are potential future extensions.

---

## 🛠️ 12. Technology Stack

| Category | Technologies / Concepts |
|---|---|
| Programming Language | Python |
| Domain | Machine Learning, Deep Learning, Computer Vision |
| Dataset | IDD-PeD |
| Deep Learning | CNN, LSTM, Social-LSTM |
| CNN Architecture | VGG16 |
| Prediction Tasks | Binary Classification, Trajectory Prediction |
| Evaluation | Accuracy, Precision, Recall, F1-score, ADE, FDE |
| Visualisation | Trajectory Plots, Confusion Matrix, Prediction Comparisons |

---

## 📁 13. Repository Structure

```text
ARAI_pedestrian_intent-trajectoryprediction/
│
├── BITRAP/
├── Intention/
├── MTN/
├── PIEPredict/
├── Pedestrian-Intention-Prediction-master/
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
├── find_gp2.py
├── find_videos.py
├── iddped_interface_traj.py
├── predict_demo.py
├── run_two_models_demo.py
│
├── download_checkpoints.sh
├── download_videos.sh
│
└── README.md
```

---

## 💻 14. Getting Started

### Step 1: Clone the repository

```bash
git clone https://github.com/sakshi295p/ARAI_pedestrian_intent-trajectoryprediction.git
```

### Step 2: Navigate to the project directory

```bash
cd ARAI_pedestrian_intent-trajectoryprediction
```

### Step 3: Create a virtual environment

```bash
python -m venv myenv
```

Activate on Windows:

```bash
myenv\Scripts\activate
```

### Step 4: Install dependencies

Install the dependencies required by the respective model implementation. Refer to individual model directories for their specific environment and execution instructions.

### Step 5: Run the prediction demonstrations

Refer to the respective scripts and model documentation for checkpoint requirements, dataset paths and execution commands.

---

## ⚠️ 15. Challenges & Limitations

Some important challenges associated with pedestrian intention and trajectory prediction include:

- Handling complex and unpredictable pedestrian movement.
- Maintaining consistency across sequential pedestrian annotations.
- Modelling interactions between multiple pedestrians.
- Handling variations in traffic environments.
- Dealing with different coordinate systems and evaluation protocols.
- Ensuring generalisation across different datasets.
- Balancing prediction accuracy with computational efficiency.

The current reported results also have limitations due to differences in datasets, checkpoints and evaluation protocols.

---

## 🔮 16. Future Scope

Potential improvements and extensions include:

- Developing a unified pipeline for pedestrian intention and trajectory prediction.
- Experimenting with Transformer-based trajectory prediction models.
- Exploring multimodal trajectory prediction.
- Incorporating environmental context and vehicle-pedestrian interactions.
- Evaluating models on consistent IDD-PeD data splits.
- Comparing models using common evaluation metrics.
- Developing a real-time pedestrian prediction demonstration.
- Exploring deployment in intelligent transportation systems.

---

## 📚 17. References & Acknowledgements

This project explores existing research implementations and resources related to pedestrian intention recognition and trajectory prediction.

Acknowledgement is given to the original authors of the research papers, datasets, architectures and implementations used in this project.

Please refer to the respective original publications, repositories and licences for detailed technical information and usage conditions.

---

## 🎓 18. Learning Outcomes

Through this project, the following concepts are explored:

- Understanding real-world machine learning problems.
- Working with pedestrian video and annotation datasets.
- Data preprocessing and exploratory data analysis.
- Feature extraction and temporal modelling.
- Understanding CNN and LSTM architectures.
- Exploring pedestrian interaction modelling using Social-LSTM.
- Evaluating classification and trajectory prediction models.
- Analysing model performance and limitations.
- Understanding the end-to-end machine learning lifecycle.

---

## 👩‍💻 Author

**Sakshi Patil**

B.Tech – Electronics and Telecommunication Engineering

**Project Domain:** Machine Learning | Deep Learning | Computer Vision | Pedestrian Behaviour Analysis

**GitHub:** [sakshi295p](https://github.com/sakshi295p)

---

*Pedestrian Behaviour Understanding | Intention Recognition | Trajectory Prediction*
## 🎯 Project Goal

To explore an end-to-end machine learning pipeline for understanding pedestrian behaviour and predicting future trajectories in complex Indian traffic environments.

**Maintained by:** Sakshi Patil
