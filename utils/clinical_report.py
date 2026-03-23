def generate_clinical_report(pred_class, confidence):

    if pred_class == "NonDemented":

        return f"""
Diagnosis: No Alzheimer detected

Confidence: {confidence:.2f}

Interpretation:
MRI scan shows normal brain structure.

Recommendation:
Routine monitoring recommended.
"""

    elif pred_class == "VeryMildDemented":

        return f"""
Diagnosis: Very Mild Cognitive Impairment

Confidence: {confidence:.2f}

Interpretation:
Early Alzheimer patterns detected.

Recommendation:
Neurological consultation recommended.
"""

    elif pred_class == "MildDemented":

        return f"""
Diagnosis: Mild Alzheimer Stage

Confidence: {confidence:.2f}

Interpretation:
Moderate brain atrophy detected.

Recommendation:
Clinical evaluation recommended.
"""

    else:

        return f"""
Diagnosis: Moderate Alzheimer Stage

Confidence: {confidence:.2f}

Interpretation:
Significant brain degeneration detected.

Recommendation:
Urgent neurological treatment required.
"""