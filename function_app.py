import os
import io
import re
import json
import base64
import azure.functions as func
import numpy as np
import cv2

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

app = func.FunctionApp()

# ZXing-CPP
_ZXING_OK = False
try:
    import zxingcpp
    _ZXING_OK = True
except Exception as _e:
    print("[INFO] zxing-cpp not available.", _e)


def normalize_name(text: str) -> str:
    if not text:
        return ""
    text = text.upper()
    text = re.sub(r"[^A-Z0-9/ ]+", " ", text)
    return " ".join(text.split())


def extract_passenger_name(decoded: str) -> str:
    """
    Extract the first SURNAME/GIVEN or GIVEN/SURNAME-like token from a BCBP-like string.
    Example:
      M1USON/ASANOV          EABC123 ...
    returns:
      USON/ASANOV
    """
    if not decoded:
        return ""

    decoded = normalize_name(decoded)

    # Most common BCBP-like start: optional letter+digits, then NAME/NAME
    m = re.search(r"^[A-Z]?\d*([A-Z]+/[A-Z]+)", decoded)
    if m:
        return m.group(1)

    # Fallback: first NAME/NAME token anywhere
    m = re.search(r"([A-Z]+/[A-Z]+)", decoded)
    if m:
        return m.group(1)

    return ""


def compare_names(bp_name: str, first_name: str, last_name: str) -> str:
    """
    Compare passenger name from boarding pass with passport first/last name.

    Supports both:
      - SURNAME/GIVEN
      - GIVEN/SURNAME

    Returns:
      "success" or "fail"
    """
    if not bp_name:
        return "fail"

    bp_name = normalize_name(bp_name)
    first_name = normalize_name(first_name)
    last_name = normalize_name(last_name)

    parts = bp_name.split("/")
    if len(parts) == 2:
        left = normalize_name(parts[0])
        right = normalize_name(parts[1])

        # Case 1: left=last, right=first
        if left == last_name and (
            right == first_name
            or right.startswith(first_name)
            or first_name.startswith(right)
        ):
            return "success"

        # Case 2: left=first, right=last
        if left == first_name and (
            right == last_name
            or right.startswith(last_name)
            or last_name.startswith(right)
        ):
            return "success"

    # Fallback compare with spaces
    bp_flat = bp_name.replace("/", " ")
    passport_flat_1 = f"{last_name} {first_name}".strip()
    passport_flat_2 = f"{first_name} {last_name}".strip()

    if bp_flat == passport_flat_1 or bp_flat == passport_flat_2:
        return "success"

    return "fail"


def find_barcode_candidates(image_bgr):
    """
    Find candidate barcode regions using simple morphology + contour heuristics.
    Returns a list of (name, crop_image, bbox_dict).
    """
    candidates = []

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Contrast enhancement
    gray = cv2.equalizeHist(gray)

    # Otsu threshold
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Invert so black barcode modules become white blobs
    inv = 255 - thresh

    # Merge nearby barcode structures
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    merged = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = image_bgr.shape[:2]

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        aspect = bw / float(bh) if bh > 0 else 0

        # Heuristics for wide barcode-like area
        if area < 0.01 * w * h:
            continue
        if aspect < 1.5:
            continue

        pad_x = int(bw * 0.08)
        pad_y = int(bh * 0.12)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        crop = image_bgr[y1:y2, x1:x2]
        bbox = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1, "h": y2 - y1}
        candidates.append((f"roi_{x1}_{y1}_{x2}_{y2}", crop, bbox))

    # Largest first
    candidates.sort(key=lambda t: t[2]["w"] * t[2]["h"], reverse=True)
    return candidates[:5]


def _decode_one_variant(im, variant_name):
    """
    Try decoding one OpenCV image variant with zxingcpp.
    Returns:
      results, attempt_info
    """
    attempt_info = {
        "variant": variant_name,
        "shape": list(im.shape[:2]) if hasattr(im, "shape") else []
    }

    try:
        results = zxingcpp.read_barcodes(
            im,
            formats=(
                zxingcpp.BarcodeFormat.PDF417
                | zxingcpp.BarcodeFormat.Aztec
                | zxingcpp.BarcodeFormat.QRCode
                | zxingcpp.BarcodeFormat.DataMatrix
            ),
            try_rotate=True,
            try_downscale=False,
            try_invert=True
        )

        attempt_info["num_results"] = len(results) if results else 0

        if results:
            attempt_info["results"] = [
                {
                    "format": str(getattr(r, "format", "")),
                    "text_preview": (getattr(r, "text", "") or getattr(r, "content", ""))[:120]
                }
                for r in results
            ]

        return results, attempt_info

    except Exception as e:
        attempt_info["error"] = str(e)
        attempt_info["num_results"] = 0
        return [], attempt_info


def decode_barcode_from_bytes(image_bytes: bytes) -> tuple[str, str, dict]:
    """
    Decode boarding-pass barcode using zxingcpp with ROI detection and multiple variants.

    Returns:
      decoded_text, barcode_format, debug_info
    """
    debug_info = {
        "zxing_available": _ZXING_OK,
        "attempts": []
    }

    if not _ZXING_OK:
        debug_info["error"] = "zxingcpp not available"
        return "", "", debug_info

    # Read image via OpenCV
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        debug_info["error"] = "Cannot decode image bytes with cv2"
        return "", "", debug_info

    h, w = img.shape[:2]
    debug_info["original_size"] = [w, h]

    variants = []

    # Full image variants
    variants.append(("original", img))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variants.append(("gray", gray))

    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    variants.append(("normalized", norm))

    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))

    _, otsu_inv = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("otsu_inv", otsu_inv))

    big = cv2.resize(img, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    variants.append(("big", big))

    big_gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    variants.append(("big_gray", big_gray))

    _, big_otsu = cv2.threshold(big_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("big_otsu", big_otsu))

    # Rotations of existing variants
    base_variants = list(variants)
    for name, im in base_variants:
        try:
            variants.append((f"{name}_rot90", cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)))
            variants.append((f"{name}_rot270", cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)))
        except Exception:
            pass

    # ROI detection
    roi_candidates = find_barcode_candidates(img)
    debug_info["num_roi_candidates"] = len(roi_candidates)
    debug_info["roi_candidates"] = [bbox for _, _, bbox in roi_candidates]

    for roi_name, roi_img, _bbox in roi_candidates:
        variants.append((roi_name, roi_img))

        roi_big = cv2.resize(roi_img, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        variants.append((f"{roi_name}_big", roi_big))

        roi_gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        variants.append((f"{roi_name}_gray", roi_gray))

        roi_norm = cv2.normalize(roi_gray, None, 0, 255, cv2.NORM_MINMAX)
        variants.append((f"{roi_name}_normalized", roi_norm))

        _, roi_otsu = cv2.threshold(roi_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append((f"{roi_name}_otsu", roi_otsu))

        _, roi_otsu_inv = cv2.threshold(roi_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        variants.append((f"{roi_name}_otsu_inv", roi_otsu_inv))

    # Try all variants
    for name, im in variants:
        results, attempt_info = _decode_one_variant(im, name)
        debug_info["attempts"].append(attempt_info)

        if results:
            best = results[0]
            decoded_text = getattr(best, "text", "") or getattr(best, "content", "")
            format_name = str(getattr(best, "format", ""))

            print(f"[DEBUG] Decode success on variant={name}")
            print(f"[DEBUG] Barcode format={format_name}")
            print(f"[DEBUG] Decoded text={decoded_text[:200]}")

            return decoded_text, format_name, debug_info

    print("[DEBUG] No barcode decoded in any variant")
    return "", "", debug_info


@app.route(route="verifyNameMatch", methods=["POST"], auth_level=func.AuthLevel.FUNCTION)
def verify_name_match(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()

        passport_b64 = body.get("passportBase64")
        boarding_b64 = body.get("boardingPassBase64")

        if not passport_b64 or not boarding_b64:
            return func.HttpResponse(
                json.dumps({"error": "passportBase64 and boardingPassBase64 are required"}),
                status_code=400,
                mimetype="application/json"
            )

        passport_bytes = base64.b64decode(passport_b64)
        boarding_bytes = base64.b64decode(boarding_b64)

        # 1) Passport extraction via Document Intelligence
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

        passport_first_name = ""
        passport_last_name = ""

        if result.documents:
            fields = result.documents[0].fields

            if "FirstName" in fields and fields["FirstName"] is not None:
                passport_first_name = getattr(fields["FirstName"], "value_string", "") or ""
            if "LastName" in fields and fields["LastName"] is not None:
                passport_last_name = getattr(fields["LastName"], "value_string", "") or ""

        print(f"[DEBUG] passport bytes length: {len(passport_bytes)}")
        print(f"[DEBUG] boarding pass bytes length: {len(boarding_bytes)}")
        print(f"[DEBUG] passport first name: {passport_first_name}")
        print(f"[DEBUG] passport last name: {passport_last_name}")

        # 2) Boarding pass barcode decode
        decoded_string, barcode_format, debug_info = decode_barcode_from_bytes(boarding_bytes)

        # 3) Extract passenger name
        passenger_name = extract_passenger_name(decoded_string)

        # 4) Compare names
        match_status = compare_names(
            passenger_name,
            passport_first_name,
            passport_last_name
        )

        print(f"[DEBUG] decoded string: {decoded_string}")
        print(f"[DEBUG] barcode format: {barcode_format}")
        print(f"[DEBUG] passenger name extracted: {passenger_name}")
        print(f"[DEBUG] match status: {match_status}")

        response = {
            "boarding_pass_decoded_string": decoded_string,
            "boarding_pass_passenger_name": passenger_name,
            "passport_first_name": passport_first_name,
            "passport_last_name": passport_last_name,
            "match_status": match_status,
            "barcode_format": barcode_format,
            "debug_info": debug_info
        }

        return func.HttpResponse(
            json.dumps(response),
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        print(f"[ERROR] {str(e)}")
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            status_code=500,
            mimetype="application/json"
        )