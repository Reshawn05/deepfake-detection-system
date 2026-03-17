import os
from PIL import Image

def preprocess_images(src_folder, dest_folder, size=(224, 224)):
    os.makedirs(dest_folder, exist_ok=True)
    images = [f for f in os.listdir(src_folder) if f.lower().endswith('.jpg')]
    print(f"Found {len(images)} .jpg images in {src_folder}.")
    for idx, img_name in enumerate(images):
        src_path = os.path.join(src_folder, img_name)
        dest_path = os.path.join(dest_folder, img_name)
        try:
            img = Image.open(src_path).convert('RGB')
            img = img.resize(size)
            img.save(dest_path)
        except Exception as e:
            print(f"Skipping {img_name}: {e}")
        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1} / {len(images)} images.")

if __name__ == "__main__":
    real_src = r"A:\Domain Knowledge project\Project\data\FaceForensics++_C23\real"
    fake_src = r"A:\Domain Knowledge project\Project\data\FaceForensics++_C23\fake"
    real_dst = r"A:\Domain Knowledge project\Project\data\preprocessed\real"
    fake_dst = r"A:\Domain Knowledge project\Project\data\preprocessed\fake"

    preprocess_images(real_src, real_dst, size=(224,224))
    preprocess_images(fake_src, fake_dst, size=(224,224))

    print("Preprocessing complete!")
