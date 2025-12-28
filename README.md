# Eye Disease Detection

This project implements a Deep Learning system to detect eye diseases using retial fundus images. It uses EfficientNet-B7 and can classify images into:
- Diabetic Retinopathy
- Glaucoma
- Cataract
- Normal

## 📂 Project Structure
- `data_loader.py`: Handles data loading and augmentation.
- `model.py`: Defines the EfficientNet-B7 based model.
- `train.py`: Training script (trains and saves model).
- `evaluate.py`: Evaluation script (generates metrics and confusion matrix).
- `create_mock_dataset.py`: Generates dummy data for testing the pipeline.
- `requirements.txt`: List of dependencies.

## 🚀 Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Data Preparation:
   - To use real data, organize it in `dataset/` folder with subfolders for each class.
   - For testing, generate mock data:
     ```bash
     python create_mock_dataset.py
     ```

## 🧠 Training
Run the training script:
```bash
python train.py --epochs_frozen 5 --epochs_finetune 5 --fine_tune
```
Arguments:
- `--data_dir`: Path to dataset (default: `dataset`)
- `--output_dir`: Path to save model and logs (default: `output`)
- `--features`: See `python train.py --help` for more.

## 📊 Evaluation
Evaluate a trained model:
```bash
python evaluate.py --model_path output/final_model.keras
```
