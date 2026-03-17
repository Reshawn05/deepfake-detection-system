import cv2
import os

video_folder = r"A:\Domain Knowledge project\Project\data\DFDC_originals"
output_folder = r"A:\Domain Knowledge project\Project\data\processed_images\real"
os.makedirs(output_folder, exist_ok=True)

for vid in os.listdir(video_folder):
    if not vid.endswith(".mp4"):
        continue
    vid_path = os.path.join(video_folder, vid)
    print(f"Processing: {vid_path}")

    try:
        cap = cv2.VideoCapture(vid_path)
        frame_num = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # Save every 10th frame to reduce disk usage
            if frame_num % 10 == 0:
                out_path = os.path.join(output_folder, f"{os.path.splitext(vid)[0]}_f{frame_num}.jpg")
                cv2.imwrite(out_path, frame)
                print(f"  Saved frame {frame_num} to {out_path}")
            frame_num += 1
        cap.release()
        print(f"Finished {vid}, total frames: {frame_num}\n")
    except Exception as e:
        print(f"Error processing {vid}: {str(e)}")


'''
import cv2
import os
from tqdm import tqdm
from pathlib import Path

def extract_frames_from_video(video_path, output_folder, frames_per_video=10):
    """
    Extract frames from a single video file
    
    Args:
        video_path: Path to video file
        output_folder: Where to save extracted frames
        frames_per_video: Number of frames to extract per video
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Open video
    vidcap = cv2.VideoCapture(video_path)
    total_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print(f"Warning: Could not read {video_path}")
        return 0
    
    # Calculate frame interval
    frame_interval = max(1, total_frames // frames_per_video)
    
    # Extract video name without extension
    video_name = Path(video_path).stem
    
    frame_count = 0
    extracted_count = 0
    
    while True:
        success, frame = vidcap.read()
        if not success:
            break
            
        # Save frame at intervals
        if frame_count % frame_interval == 0 and extracted_count < frames_per_video:
            frame_filename = f"{video_name}_frame_{extracted_count:04d}.jpg"
            frame_path = os.path.join(output_folder, frame_filename)
            cv2.imwrite(frame_path, frame)
            extracted_count += 1
            
        frame_count += 1
    
    vidcap.release()
    return extracted_count

def process_dataset(dataset_root, output_root, frames_per_video=10):
    """
    Process entire FaceForensics++ dataset
    
    Args:
        dataset_root: Path to FaceForensics++_C23 folder
        output_root: Path to processed_images folder
        frames_per_video: Number of frames to extract per video
    """
    # Define manipulation methods (fake videos)
    fake_folders = [
        'DeepFakeDetection',
        'Deepfakes',
        'Face2Face',
        'FaceShifter',
        'FaceSwap',
        'NeuralTextures'
    ]
    
    # Define real folder
    real_folder = 'original'
    
    # Output folders
    real_output = os.path.join(output_root, 'real')
    fake_output = os.path.join(output_root, 'fake')
    
    os.makedirs(real_output, exist_ok=True)
    os.makedirs(fake_output, exist_ok=True)
    
    # Process REAL videos
    print("=" * 60)
    print("Processing REAL videos from 'original' folder...")
    print("=" * 60)
    
    real_folder_path = os.path.join(dataset_root, real_folder)
    if os.path.exists(real_folder_path):
        video_files = [f for f in os.listdir(real_folder_path) if f.endswith('.mp4')]
        print(f"Found {len(video_files)} real videos")
        
        for video_file in tqdm(video_files, desc="Extracting real frames"):
            video_path = os.path.join(real_folder_path, video_file)
            extract_frames_from_video(video_path, real_output, frames_per_video)
    else:
        print(f"Warning: {real_folder_path} not found!")
    
    # Process FAKE videos
    print("\n" + "=" * 60)
    print("Processing FAKE videos from manipulation folders...")
    print("=" * 60)
    
    total_fake_videos = 0
    for fake_method in fake_folders:
        fake_folder_path = os.path.join(dataset_root, fake_method)
        
        if os.path.exists(fake_folder_path):
            video_files = [f for f in os.listdir(fake_folder_path) if f.endswith('.mp4')]
            total_fake_videos += len(video_files)
            print(f"\n{fake_method}: {len(video_files)} videos")
            
            for video_file in tqdm(video_files, desc=f"Extracting {fake_method}"):
                video_path = os.path.join(fake_folder_path, video_file)
                extract_frames_from_video(video_path, fake_output, frames_per_video)
        else:
            print(f"Warning: {fake_folder_path} not found!")
    
    # Summary
    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE!")
    print("=" * 60)
    
    real_frames = len([f for f in os.listdir(real_output) if f.endswith('.jpg')])
    fake_frames = len([f for f in os.listdir(fake_output) if f.endswith('.jpg')])
    
    print(f"Total real frames extracted: {real_frames}")
    print(f"Total fake frames extracted: {fake_frames}")
    print(f"Total frames: {real_frames + fake_frames}")
    print(f"\nFrames saved in: {output_root}")

if __name__ == "__main__":
    # MODIFY THESE PATHS according to your setup
    
    # Path to your FaceForensics++_C23 dataset folder
    DATASET_ROOT = r"A:\Domain Knowledge project\Project\data\FaceForensics++_C23"
    
    # Path to output folder for processed images
    OUTPUT_ROOT = r"A:\Domain Knowledge project\Project\data\FaceForensics++_C23"
    
    # Number of frames to extract per video (adjust as needed)
    FRAMES_PER_VIDEO = 10  # Increase for more frames, decrease for fewer
    
    print("Frame Extraction Script for FaceForensics++ Dataset")
    print("=" * 60)
    print(f"Dataset location: {DATASET_ROOT}")
    print(f"Output location: {OUTPUT_ROOT}")
    print(f"Frames per video: {FRAMES_PER_VIDEO}")
    print("=" * 60)
    
    # Check if paths exist
    if not os.path.exists(DATASET_ROOT):
        print(f"\nERROR: Dataset folder not found at {DATASET_ROOT}")
        print("Please update DATASET_ROOT path in the script!")
        exit(1)
    
    # Run extraction
    process_dataset(DATASET_ROOT, OUTPUT_ROOT, FRAMES_PER_VIDEO)
'''