import base64
import json
import requests

# 1) Read local image and convert to base64
with open("test_passport.jpg", "rb") as f:
    passport_b64 = base64.b64encode(f.read()).decode("utf-8")

# 2) Build request body
payload = {
    "passportImageBase64": passport_b64,
    "boardingPassName": "ASANOV USON"
}

# 3) Call your local Azure Function
url = "http://localhost:7071/api/verifyNameMatch"

response = requests.post(
    url,
    headers={"Content-Type": "application/json"},
    data=json.dumps(payload)
)

print("Status code:", response.status_code)
print("Response text:")
print(response.text)