import os
import random
import shutil
from pathlib import Path

def create_mini_dataset(source_train_dir, dest_train_dir, images_per_folder=10):
    """
    Creates a miniature version of the ImageNet train dataset by randomly 
    sampling a specific number of images from each class folder.
    """
    source_path = Path(source_train_dir)
    dest_path = Path(dest_train_dir)

    # Create the destination root folder if it doesn't exist
    dest_path.mkdir(parents=True, exist_ok=True)

    # Find all the class folders (directories starting with 'n')
    class_folders = [f for f in source_path.iterdir() if f.is_dir() and f.name.startswith('n')]
    
    print(f"Found {len(class_folders)} class folders. Starting copy...")
    
    total_copied = 0

    for class_folder in class_folders:
        # Create the matching class folder in the new destination
        new_class_folder = dest_path / class_folder.name
        new_class_folder.mkdir(exist_ok=True)

        # Get all image files in the current class folder
        images = [img for img in class_folder.iterdir() if img.is_file()]

        # Determine how many images to actually sample 
        # (prevents errors if a folder has fewer images than requested)
        sample_size = min(images_per_folder, len(images))

        # Randomly select the images
        selected_images = random.sample(images, sample_size)

        # Copy the selected images to the new folder
        for img in selected_images:
            shutil.copy2(img, new_class_folder / img.name)
            total_copied += 1

    print("--------------------------------------------------")
    print(f"Done! Successfully copied {total_copied} images to {dest_train_dir}")

# ==========================================
# Run the script
# ==========================================
if __name__ == "__main__":
    # Change these paths to match where your actual folders are
    SOURCE_DIRECTORY = "/Users/tejas/Desktop/Thesis/imagenet data/imagenet_val/Data/CLS-LOC/train"
    NEW_DIRECTORY = "/Users/tejas/Desktop/Thesis/imagenet data/train"
    
    # Set how many images you want from EACH folder
    IMAGES_PER_FOLDER = 10  

    create_mini_dataset(SOURCE_DIRECTORY, NEW_DIRECTORY, IMAGES_PER_FOLDER)