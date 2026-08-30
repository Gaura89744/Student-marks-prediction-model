from flask import Flask, render_template, request
import joblib


app = Flask(__name__)


# ==========================================
# LOAD MACHINE LEARNING MODEL
# ==========================================

model = joblib.load("model/student_model.pkl")


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    # --------------------------------------
    # Get values from HTML form
    # --------------------------------------

    study_hours = float(request.form["study_hours"])

    attendance = float(request.form["attendance"])

    previous_score = float(
        request.form["previous_score"]
    )

    assignment_score = float(
        request.form["assignment_score"]
    )

    sleep_hours = float(
        request.form["sleep_hours"]
    )

    extracurricular = float(
        request.form["extracurricular"]
    )


    # --------------------------------------
    # Prepare input for ML model
    # --------------------------------------

    features = [[

        study_hours,
        attendance,
        previous_score,
        assignment_score,
        sleep_hours,
        extracurricular

    ]]


    # --------------------------------------
    # Make prediction
    # --------------------------------------

    prediction = model.predict(features)[0]

    prediction = round(prediction, 2)


    # ======================================
    # PERFORMANCE CATEGORY
    # ======================================

    if prediction >= 80:

        performance = "Excellent"

    elif prediction >= 60:

        performance = "Good"

    elif prediction >= 40:

        performance = "Average"

    else:

        performance = "Needs Improvement"


    # ======================================
    # PERSONALIZED SUGGESTIONS
    # ======================================

    suggestions = []


    # Attendance suggestion

    if attendance < 75:

        suggestions.append(
            "Your attendance is relatively low. "
            "Try to maintain at least 75% attendance "
            "to stay consistent with your studies."
        )


    # Study hours suggestion

    if study_hours < 4:

        suggestions.append(
            "Your study time is relatively low. "
            "Consider increasing your focused study "
            "time gradually and maintain a consistent routine."
        )


    # Previous score suggestion

    if previous_score < 60:

        suggestions.append(
            "Your previous score indicates that you "
            "may benefit from revising your fundamentals "
            "and practicing more questions."
        )


    # Assignment suggestion

    if assignment_score < 60:

        suggestions.append(
            "Try to improve your assignment performance "
            "by completing assignments regularly and "
            "reviewing your mistakes."
        )


    # Sleep suggestion

    if sleep_hours < 6:

        suggestions.append(
            "You are getting relatively little sleep. "
            "Maintaining a healthy sleep routine can "
            "support concentration and learning."
        )


    # Extracurricular suggestion

    if extracurricular > 4:

        suggestions.append(
            "Make sure your extracurricular activities "
            "are balanced with your academic responsibilities."
        )


    # --------------------------------------
    # If everything looks good
    # --------------------------------------

    if not suggestions:

        suggestions.append(
            "Your academic profile looks balanced. "
            "Keep maintaining your current study, "
            "attendance and assignment habits."
        )


    # ======================================
    # SEND DATA TO RESULT PAGE
    # ======================================

    return render_template(

        "result.html",

        prediction=prediction,

        performance=performance,

        study_hours=study_hours,

        attendance=attendance,

        previous_score=previous_score,

        assignment_score=assignment_score,

        sleep_hours=sleep_hours,

        extracurricular=extracurricular,

        suggestions=suggestions

    )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)