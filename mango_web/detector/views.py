import os
from django.shortcuts import render, get_object_or_404
from django.http import JsonResponse
from django.db.models import Count, Avg
from .models import MangoPrediction
from .ml_service import analyze_mango_image

def normalize_category(label):
    low = label.lower()
    if low in ["unripe", "mentah"]:
        return "mentah"
    elif low in ["ripe", "matang"]:
        return "matang"
    return "busuk"

def dashboard_view(request):
    if request.method == "POST" and request.FILES.get("mango_image"):
        uploaded_file = request.FILES["mango_image"]
        record = MangoPrediction.objects.create(
            original_image=uploaded_file,
            predicted_label="Processing",
            confidence=0.0
        )

        result = analyze_mango_image(record.original_image.path, os.path.basename(record.original_image.name))
        if result:
            record.predicted_label = result["label"]
            record.confidence = result["confidence"]
            record.segmented_image = result["segmented_rel_path"]
            record.prob_mentah = round(result["probs"].get("mentah", 0.0), 1)
            record.prob_matang = round(result["probs"].get("matang", 0.0), 1)
            record.prob_busuk = round(result["probs"].get("busuk", 0.0), 1)
            record.save()

            # Hitung ulang KPI terbaru untuk dikirim ke frontend
            history = MangoPrediction.objects.all()
            total_scans = history.count()
            avg_conf = round(history.aggregate(Avg("confidence"))["confidence__avg"] or 0.0, 1)
            
            c_mentah = sum(1 for h in history if normalize_category(h.predicted_label) == "mentah")
            c_matang = sum(1 for h in history if normalize_category(h.predicted_label) == "matang")
            c_busuk = sum(1 for h in history if normalize_category(h.predicted_label) == "busuk")

            return JsonResponse({
                "status": "success",
                "data": {
                    "id": record.id,
                    "label": record.predicted_label,
                    "norm_label": normalize_category(record.predicted_label),
                    "confidence": record.confidence,
                    "original_url": record.original_image.url,
                    "segmented_url": record.segmented_image.url,
                    "prob_mentah": record.prob_mentah,
                    "prob_matang": record.prob_matang,
                    "prob_busuk": record.prob_busuk,
                    "glcm": result["glcm"],
                    "created_at": record.created_at.strftime("%d %b %Y, %H:%M"),
                },
                "kpi": {
                    "total_scans": total_scans,
                    "avg_conf": avg_conf,
                    "count_mentah": c_mentah,
                    "count_matang": c_matang,
                    "count_busuk": c_busuk,
                }
            })

    history = MangoPrediction.objects.all()
    latest = history.first()

    total_scans = history.count()
    avg_conf = round(history.aggregate(Avg("confidence"))["confidence__avg"] or 0.0, 1)
    c_mentah = sum(1 for h in history if normalize_category(h.predicted_label) == "mentah")
    c_matang = sum(1 for h in history if normalize_category(h.predicted_label) == "matang")
    c_busuk = sum(1 for h in history if normalize_category(h.predicted_label) == "busuk")

    context = {
        "latest": latest,
        "history": history[:10],
        "total_scans": total_scans,
        "avg_conf": avg_conf,
        "count_mentah": c_mentah,
        "count_matang": c_matang,
        "count_busuk": c_busuk,
    }
    return render(request, "detector/dashboard.html", context)

def delete_prediction(request, pk):
    if request.method == "POST":
        obj = get_object_or_404(MangoPrediction, pk=pk)
        obj.delete()
        return JsonResponse({"status": "deleted"})
    return JsonResponse({"status": "error"}, status=400)