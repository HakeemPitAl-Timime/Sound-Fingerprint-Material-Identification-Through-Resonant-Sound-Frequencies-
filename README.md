# Sound Fingerprint - Material Identification Through Resonant Sound Frequencies

## Project Overview

This project combines physics, computer science and machine learning to identify materials based on the sound they produce when tapped.

Different materials have different acoustic properties depending on their density, elasticity, geometry and energy dissipation. By recording and analyzing these sounds, we can extract physical characteristics and use them to train a machine learning model capable of distinguishing between materials.

The current implementation classifies three materials: wood, plastic and glass.

## Methodology

Audio recordings are collected by tapping different objects and recording the resulting sound. The recordings are then processed in Python at a sampling rate of 16 kHz.

Four main features are extracted from each audio signal:

- Resonant frequency: the dominant frequency of the recorded sound.
- Spectral centroid: the distribution of energy across the frequency spectrum.
- Decay rate: how quickly the sound amplitude decreases over time.
- Attack strength: the relative intensity of the initial impact.

These features are stored in a labeled dataset and used to train a Random Forest classifier. The model uses stratified cross-validation and hyperparameter tuning to evaluate and improve classification performance.

Once trained, the model can predict the material of a new audio recording and return its associated confidence score.

## Technologies Used

- Python
- NumPy
- Pandas
- Librosa
- Scikit-learn
- Matplotlib
- Joblib
- Tkinter

## Project Structure

```
Audio/
Data/
    audio_list.csv
    dataset.csv
    features_dataset.csv
    model.pkl
src/
    audio_source.py
    extract_features.py
    train_model.py
    predict.py
    main.py
    gui.py
requirements.txt
README.md
```

- `audio_source.py`: Loads and processes audio files.
- `extract_features.py`: Extracts acoustic features from audio signals.
- `train_model.py`: Trains and evaluates the Random Forest classifier.
- `predict.py`: Predicts the material and calculates its confidence score.
- `main.py`: Connects dataset generation, model training and prediction.
- `gui.py`: Provides the graphical user interface.

## Installation

Make sure Python is installed before running the application.

Clone or download the repository and install the required libraries from the root directory:

```bash
pip install -r requirements.txt
```

## Running the Application

From the root directory, run:

```bash
python src/gui.py
```

The graphical interface allows the user to:

1. Select an MP3 recording of an object being tapped.
2. Refresh the dataset if necessary.
3. Predict the material using the trained model.
4. View the predicted material and confidence score.

A trained model is already included in the Data folder.

## Limitations and Future Improvements

The current dataset is relatively small and limited to three material categories. Factors such as background noise, tapping force, object geometry and microphone quality may affect classification accuracy.

Future improvements could include expanding the dataset, introducing additional material categories, improving noise filtering and implementing real-time microphone input.

## Contributors

- Aref Bimakr
- Christos Velmachos
- James Sollazzo
- Hakeem Pit Al-Timime

Developed as an interdisciplinary Physics and Computer Science project at Marianopolis College.
