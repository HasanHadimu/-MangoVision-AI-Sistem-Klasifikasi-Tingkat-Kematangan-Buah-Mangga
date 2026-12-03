from django.db import models

class MangoPrediction(models.Model):
    original_image = models.ImageField(upload_to='uploads/')
    segmented_image = models.ImageField(upload_to='segmented/', blank=True, null=True)
    predicted_label = models.CharField(max_length=50)
    confidence = models.FloatField()
    prob_mentah = models.FloatField(default=0.0)
    prob_matang = models.FloatField(default=0.0)
    prob_busuk = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.predicted_label} ({self.confidence:.1f}%)"