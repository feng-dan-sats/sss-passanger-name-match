import base64

with open("passport_sample.jpg", "rb") as f:
    passport_b64 = base64.b64encode(f.read()).decode("utf-8")

print(passport_b64)


with open("boardingpass_pdf417_uson_asanov.png", "rb") as f:
    boarding_b64 = base64.b64encode(f.read()).decode("utf-8")

print(boarding_b64)