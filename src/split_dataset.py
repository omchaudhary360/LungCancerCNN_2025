import os
import shutil
import random
from tqdm import tqdm

# ========================
# CONFIGURATION
# ========================

# ⚠️ Correct dataset path (tumhare folder ke hisab se)
ORIGINAL_DATASET = "data/The IQ-OTHNCCD lung cancer dataset"

BASE_PATH = "data"
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
random.seed(42)


# ========================
# Helper Functions
# ========================

def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def split_and_copy_images(src_folder, dest_base, class_name):
    images = [f for f in os.listdir(src_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(images)

    n_total = len(images)
    n_train = int(TRAIN_SPLIT * n_total)
    n_val = int(VAL_SPLIT * n_total)

    splits = {
        'train': images[:n_train],
        'valid': images[n_train:n_train + n_val],
        'test': images[n_train + n_val:]
    }

    for split_name, files in splits.items():
        dest_folder = os.path.join(dest_base, split_name, class_name)
        make_dir(dest_folder)
        for f in tqdm(files, desc=f"{class_name} → {split_name}", unit="img"):
            shutil.copy(os.path.join(src_folder, f), os.path.join(dest_folder, f))


# ========================
# STAGE 1 : Normal vs Cancer
# ========================

def prepare_stage1():
    print("\n🩺 Preparing Stage 1: Normal vs Cancer ...")

    normal_path = os.path.join(ORIGINAL_DATASET, "Normal cases")
    benign_path = os.path.join(ORIGINAL_DATASET, "Bengin cases")
    malignant_path = os.path.join(ORIGINAL_DATASET, "Malignant cases")

    stage1_base = os.path.join(BASE_PATH, "stage1")

    split_and_copy_images(normal_path, stage1_base, "Normal")

    cancer_temp = os.path.join(BASE_PATH, "temp_cancer")
    make_dir(cancer_temp)

    for folder in [benign_path, malignant_path]:
        for f in os.listdir(folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                shutil.copy(os.path.join(folder, f), os.path.join(cancer_temp, f))

    split_and_copy_images(cancer_temp, stage1_base, "Cancer")
    shutil.rmtree(cancer_temp, ignore_errors=True)

    print("✅ Stage 1 folders ready!")


# ========================
# STAGE 2 : Benign vs Malignant
# ========================

def prepare_stage2():
    print("\n🧬 Preparing Stage 2: Benign vs Malignant ...")

    benign_path = os.path.join(ORIGINAL_DATASET, "Bengin cases")
    malignant_path = os.path.join(ORIGINAL_DATASET, "Malignant cases")

    stage2_base = os.path.join(BASE_PATH, "stage2")

    split_and_copy_images(benign_path, stage2_base, "Benign")
    split_and_copy_images(malignant_path, stage2_base, "Malignant")

    print("✅ Stage 2 folders ready!")


# ========================
# MAIN
# ========================

if __name__ == "__main__":
    print("\nDEBUG: Looking for folders in:", ORIGINAL_DATASET)
    print("Folders found:", os.listdir(ORIGINAL_DATASET))

    prepare_stage1()
    prepare_stage2()

    print("\n🎉 All dataset folders prepared successfully!")
