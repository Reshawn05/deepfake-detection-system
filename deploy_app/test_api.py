import requests

url = "http://localhost:5000/predict"

image_path = r"A:\Domain Knowledge project\Project\deploy_app\fake4.jpg"  

with open(image_path, "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files)

print("Status code:", response.status_code)
print("Response JSON:", response.json())

