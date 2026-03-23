from multimodal.diagnosis_engine import diagnose

# 🔁 Change this path to any test MRI image you have
image_path = "dataset/VeryMildDemented/sample.jpg"

result = diagnose(image_path)

print("\n🧠 Diagnosis:", result["diagnosis"])
print("📊 Confidence:", result["confidence"])

print("\n🧠 GradCAM saved at:")
print(result["gradcam_path"])

print("\n🔬 Supporting Research:")
for i, k in enumerate(result["knowledge"]):
    print(f"{i+1}. {k[:200]}...\n")