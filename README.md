# Trustworthy AI for Welding Quality Detection
#Add dataset to the code file
## Project Overview

This project implements a complete trustworthy AI system for automated welding quality detection. The system classifies welding images as either OK (acceptable quality) or KO (defective) while incorporating comprehensive trustworthiness evaluation across six key attributes.

**Key Features:**
- Deep learning model based on ResNet-50 architecture
- Comprehensive trustworthiness evaluation framework
- Out-of-distribution (OOD) detection capabilities
- Uncertainty quantification using Monte Carlo Dropout
- Robustness testing against adversarial perturbations
- Interactive web interface for real-time predictions

## System Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended but not required)
- Minimum 8GB RAM
- Windows, Linux, or macOS

## Dataset Structure

The project expects the following dataset structure:

```
datasets/welding-detection-challenge-dataset/
├── c20/
│   ├── OK/
│   │   ├── expert/
│   │   └── operator/
│   └── KO/
│       ├── expert/
│       └── operator/
├── c33/
│   └── (same structure as c20)
└── c102/
    └── (same structure as c20)
```

**Dataset Details:**
- Three weld types: c20, c33, c102
- Two quality classes: OK (good quality), KO (defective)
- Two operator levels: expert, operator
- Images in PNG or JPEG format

## Installation

### Step 1: Clone or Extract the Project

Extract the project folder to your desired location.

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the virtual environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pandas numpy pillow opencv-python scikit-learn scipy matplotlib seaborn tqdm gradio
```

**Alternative:** If you have a requirements file:
```bash
pip install -r requirements.txt
```

**Note:** If you encounter issues with PyTorch installation, visit https://pytorch.org/ and select the appropriate installation command for your system.

## Quick Start Guide

The project follows a sequential pipeline. Each step must be executed in order.

### Step 1: Data Exploration

Analyze the dataset and generate metadata statistics.

```bash
python step1_explore_data.py
```

**What it does:**
- Scans the dataset directory structure
- Counts images per class, weld type, and operator
- Generates `data_metadata.json` with dataset statistics
- Creates `dataset_files.csv` with all image paths

**Expected output:**
- `data_metadata.json`: Dataset statistics
- `dataset_files.csv`: List of all image files

### Step 2: Preprocessing Analysis

Calculate normalization parameters from the dataset.

```bash
python step2_preprocess.py
```

**What it does:**
- Samples 500 random images from the dataset
- Calculates mean and standard deviation for RGB channels
- Saves preprocessing parameters for model training

**Expected output:**
- `preprocess_params.json`: Contains mean/std values and image size

### Step 3: Model Training

Train the deep learning model on the welding dataset.

```bash
python step3_train.py
```

**What it does:**
- Loads and preprocesses the dataset
- Splits data into training (70%) and validation (30%)
- Trains ResNet-50 model for 15 epochs
- Implements early stopping and learning rate scheduling
- Saves the best model based on validation accuracy

**Training details:**
- Architecture: ResNet-50 with modified classifier
- Optimizer: AdamW with learning rate 1e-4
- Batch size: 16
- Data augmentation: Random horizontal flips, rotation, brightness adjustment
- Early stopping: Patience of 5 epochs

**Expected output:**
- `best_model.pth`: Trained model weights
- Training progress printed to console

**Time estimate:** 15-30 minutes on GPU, 1-2 hours on CPU

### Step 4: Model Evaluation

Evaluate the trained model on the test set.

```bash
python step4_evaluate.py
```

**What it does:**
- Loads the trained model
- Evaluates on test set (30% holdout from training)
- Calculates classification metrics
- Generates confusion matrix visualization

**Expected output:**
- `test_results.json`: Accuracy, precision, recall, F1-score
- `test_split.csv`: List of test images used
- Console output showing detailed metrics

### Step 5: Trustworthy Evaluation

Run comprehensive trustworthiness assessment.

```bash
python step5_trustworthy_evaluation.py
```

**What it does:**
- Evaluates six trustworthiness attributes:
  1. **Performance**: Standard classification metrics
  2. **Uncertainty Assessment**: Confidence distribution analysis using Monte Carlo Dropout
  3. **Robustness**: Tests against adversarial perturbations (noise, blur, brightness changes)
  4. **OOD Monitoring**: Out-of-distribution detection capabilities
  5. **Generalization**: Cross-domain evaluation (expert vs. operator, different weld types)
  6. **Data Drift Handling**: Statistical analysis of distribution shifts

**Expected output:**
- `trustworthy_evaluation_results.json`: Comprehensive evaluation results
- `ood_distribution_stats.json`: OOD detection statistics
- Multiple visualization files in PNG format

**Time estimate:** 10-20 minutes depending on dataset size

### Step 6: Interactive Demo Interface

Launch the web-based prediction interface.

```bash
python demo_interface.py
```

**What it does:**
- Starts a Gradio web interface
- Provides real-time prediction for uploaded images
- Shows confidence scores and probability distributions

**Access the interface:**
- Opens automatically in your default browser
- Default URL: http://127.0.0.1:7860
- Upload any welding image to get instant quality prediction

**To stop the interface:** Press Ctrl+C in the terminal

## Project Structure

```
Projet Trustworthiness Evaluation/
├── step1_explore_data.py              # Dataset exploration
├── step2_preprocess.py                # Preprocessing parameter calculation
├── step3_train.py                     # Model training script
├── step4_evaluate.py                  # Model evaluation
├── step5_trustworthy_evaluation.py    # Trustworthiness framework
├── demo_interface.py                  # Web interface for predictions
├── inference_backend.py               # Prediction logic for interface
├── visualize_ood_distribution.py      # OOD visualization utilities
├── visualize_ood_single.py           # Single image OOD analysis
├── best_model.pth                     # Trained model (generated)
├── data_metadata.json                 # Dataset statistics (generated)
├── dataset_files.csv                  # Image file list (generated)
├── preprocess_params.json             # Normalization parameters (generated)
├── test_results.json                  # Evaluation metrics (generated)
├── test_split.csv                     # Test set images (generated)
├── trustworthy_evaluation_results.json # Trustworthiness results (generated)
├── ood_distribution_stats.json        # OOD statistics (generated)
└── datasets/                          # Dataset directory
    └── welding-detection-challenge-dataset/
```

## Understanding the Results

### Model Performance Metrics

Located in `test_results.json`:
- **Accuracy**: Overall classification accuracy
- **Precision**: Proportion of correct positive predictions
- **Recall**: Proportion of actual positives correctly identified
- **F1-Score**: Harmonic mean of precision and recall

### Trustworthiness Evaluation

Located in `trustworthy_evaluation_results.json`:

1. **Performance Score**: Based on accuracy, F1-score, and balanced performance
2. **Uncertainty Score**: Model confidence calibration and reliability
3. **Robustness Score**: Resistance to input perturbations
4. **OOD Monitoring Score**: Ability to detect out-of-distribution samples
5. **Generalization Score**: Performance across different domains and conditions
6. **Data Drift Score**: Handling of distribution shifts

Each attribute is scored from 0 to 100, with higher scores indicating better trustworthiness.

## Troubleshooting

### Issue: Dataset not found
**Solution:** Ensure the dataset is located at:
```
datasets/welding-detection-challenge-dataset/
```
Update the `DATASET_PATH` variable in `step1_explore_data.py` if your path differs.

### Issue: CUDA out of memory
**Solution:** Reduce batch size in `step3_train.py`:
```python
BATCH_SIZE = 8  # Change from 16 to 8
```

### Issue: Import errors
**Solution:** Ensure all dependencies are installed:
```bash
pip install --upgrade torch torchvision pandas numpy opencv-python scikit-learn matplotlib seaborn gradio
```

### Issue: Model training is very slow
**Solution:** 
- Check if GPU is being used (look for "Device: cuda" in console output)
- If on CPU, consider reducing epochs or using a smaller model
- Reduce image size in preprocessing parameters

### Issue: Demo interface won't start
**Solution:**
- Check if port 7860 is available
- Try specifying a different port in `demo_interface.py`
- Ensure `best_model.pth` exists (run steps 1-3 first)

## Additional Utilities

### Visualize OOD Distribution
Analyze OOD detection behavior across the dataset:
```bash
python visualize_ood_distribution.py
```

### Single Image OOD Analysis
Test OOD detection on a specific image:
```bash
python visualize_ood_single.py
```

## Technical Details

### Model Architecture
- **Base**: ResNet-50 pretrained on ImageNet
- **Classifier**: Custom fully connected layers with dropout
- **Input size**: 224x224 RGB images
- **Output**: Binary classification (OK/KO)

### Training Strategy
- Transfer learning with frozen early layers
- Data augmentation for robustness
- Class weight balancing for imbalanced datasets
- Early stopping to prevent overfitting
- Learning rate scheduling for optimization

### Trustworthiness Framework
The evaluation framework is based on industry best practices and research standards:
- Monte Carlo Dropout for uncertainty quantification
- FGSM-style perturbations for robustness testing
- Maximum softmax probability for OOD detection
- Cross-validation across domains for generalization
- Statistical tests for distribution shift detection

## Performance Benchmarks

Expected results on the welding dataset:
- **Accuracy**: 85-95% on test set
- **Training time**: 15-30 minutes (GPU), 1-2 hours (CPU)
- **Inference speed**: <100ms per image (GPU), <500ms (CPU)
- **Trustworthiness score**: 70-85/100 overall

## Citation and References

This project implements concepts from:
- Trustworthy AI evaluation frameworks
- Deep learning for industrial quality control
- Uncertainty quantification in neural networks
- Out-of-distribution detection methods

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify all steps were executed in order
3. Ensure dataset structure matches expected format
4. Check console output for specific error messages

## License

This project is for educational purposes. Dataset usage should comply with the original challenge terms and conditions.

---

**Last Updated:** December 2025
**Python Version:** 3.8+
**PyTorch Version:** 2.0+
