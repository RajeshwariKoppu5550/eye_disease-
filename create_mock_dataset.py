import os
import cv2
import numpy as np
import argparse

def create_mock_dataset(base_dir, num_samples=50):
    categories = ['Diabetic_Retinopathy', 'Glaucoma', 'Cataract', 'Normal']
    
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        
    for category in categories:
        path = os.path.join(base_dir, category)
        if not os.path.exists(path):
            os.makedirs(path)
            
        print(f"Generating {num_samples} images for {category}...")
        for i in range(num_samples):
            # Create a random noise image
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # Add some dummy simple structure to distinguish (visually, though model won't learn real features)
            if category == 'Diabetic_Retinopathy':
                cv2.circle(img, (112, 112), 50, (0, 0, 255), -1) # Redish center
            elif category == 'Glaucoma':
                cv2.circle(img, (112, 112), 30, (0, 255, 0), -1) # Greenish center
            elif category == 'Cataract':
                 img = cv2.GaussianBlur(img, (15, 15), 0) # Blur
            
            filename = os.path.join(path, f"{category}_{i}.jpg")
            cv2.imwrite(filename, img)
            
    print(f"Mock dataset created at {base_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create mock dataset for eye disease detection")
    parser.add_argument("--dir", type=str, default="dataset", help="Directory where dataset will be created")
    parser.add_argument("--samples", type=int, default=20, help="Number of samples per class")
    args = parser.parse_args()
    
    create_mock_dataset(args.dir, args.samples)
