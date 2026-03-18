import os
import json
import base64
import azure.functions as func
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

app = func.FunctionApp()

def normalize_name(text: str) -> str:
    if not text:
        return ""
    text = text.upper()
    for ch in ["/", ",", ".", "-", "_"]:
        text = text.replace(ch, " ")
    return " ".join(text.split())

def make_passport_variants(surname: str, given_names: str):
    surname_n = normalize_name(surname)
    given_n = normalize_name(given_names)
    return {
        f"{surname_n} {given_n}".strip(),
        f"{given_n} {surname_n}".strip()
    }

@app.route(route="verifyNameMatch", methods=["POST"], auth_level=func.AuthLevel.FUNCTION)
def verify_name_match(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()

        passport_b64 = body.get("passportImageBase64")
        boarding_pass_name = body.get("boardingPassName")

        if not passport_b64 or not boarding_pass_name:
            return func.HttpResponse(
                json.dumps({"error": "passportImageBase64 and boardingPassName are required"}),
                status_code=400,
                mimetype="application/json"
            )

        # Remove base64 prefix if present
        if "," in passport_b64:
            passport_b64 = passport_b64.split(",", 1)[1]

        passport_bytes = base64.b64decode(passport_b64)

        endpoint = os.environ["DOCINTEL_ENDPOINT"]
        key = os.environ["DOCINTEL_KEY"]

        client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key)
        )

        poller = client.begin_analyze_document(
            "prebuilt-idDocument",
            body=passport_bytes
        )
        result = poller.result()

        surname = ""
        given_names = ""

        if result.documents:
            fields = result.documents[0].fields

            if "LastName" in fields and fields["LastName"] is not None:
                surname = getattr(fields["LastName"], "value_string", "") or ""
            if "FirstName" in fields and fields["FirstName"] is not None:
                given_names = getattr(fields["FirstName"], "value_string", "") or ""

        passport_variants = make_passport_variants(surname, given_names)
        bp_normalized = normalize_name(boarding_pass_name)

        matched = bp_normalized in passport_variants

        response = {
            "passportSurname": surname,
            "passportGivenNames": given_names,
            "passportVariants": list(passport_variants),
            "boardingPassName": boarding_pass_name,
            "boardingPassNormalized": bp_normalized,
            "status": "MATCH" if matched else "REVIEW"
        }

        return func.HttpResponse(
            json.dumps(response),
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            status_code=500,
            mimetype="application/json"
        )