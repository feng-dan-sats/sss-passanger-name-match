import base64
import json
import requests

with open("passport_sample.jpg", "rb") as f:
    passport_b64 = base64.b64encode(f.read()).decode("utf-8")

with open("boarding_pass_sample.png", "rb") as f:
    boarding_b64 = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "passportBase64": passport_b64,
    "boardingPassBase64": boarding_b64
}

url = "http://localhost:7071/api/verifyNameMatch"

response = requests.post(
    url,
    headers={"Content-Type": "application/json"},
    data=json.dumps(payload)
)

print("Status code:", response.status_code)
print(response.text)
print(json.dumps(response.json(), indent=2))