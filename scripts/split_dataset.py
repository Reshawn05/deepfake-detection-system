import os
import shutil
import random

def split_class(src_dir, train_dir, val_dir, test_dir, train_ratio=0.7, val_ratio=0.15):
    images = [f for f in os.listdir(src_dir) if f.lower().endswith('.jpg')]
    random.shuffle(images)
    n = len(images)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    splits = [
        (images[:train_end], train_dir),
        (images[train_end:val_end], val_dir),
        (images[val_end:], test_dir),
    ]
    for split_imgs, out_dir in splits:
        os.makedirs(out_dir, exist_ok=True)
        for img in split_imgs:
            shutil.copy(os.path.join(src_dir, img), os.path.join(out_dir, img))

if __name__ == "__main__":
    pre_real = r"A:\Domain Knowledge project\Project\data\preprocessed\real"
    pre_fake = r"A:\Domain Knowledge project\Project\data\preprocessed\fake"
    base_out = r"A:\Domain Knowledge project\Project\data\split_images"
    split_class(pre_real, os.path.join(base_out, "train/real"), os.path.join(base_out, "val/real"), os.path.join(base_out, "test/real"))
    split_class(pre_fake, os.path.join(base_out, "train/fake"), os.path.join(base_out, "val/fake"), os.path.join(base_out, "test/fake"))
    print("Splitting complete!")
