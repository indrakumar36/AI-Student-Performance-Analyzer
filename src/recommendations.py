"""Personalized academic and career recommendation engine."""

from typing import Any, Dict, List, Optional


def generate_recommendations(
    student_data: Dict[str, Any],
    predicted_category: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Generate personalized, actionable recommendations for a student.

    Evaluates CGPA, attendance, weekly study hours, completed projects,
    certifications, internship experience, and performance category.

    Args:
        student_data: Dictionary containing student attributes.
        predicted_category: Predicted or actual performance category
            ('Low', 'Average', 'Good', 'Excellent').

    Returns:
        List of recommendation dicts with 'priority', 'area', 'issue', and 'action'.
    """
    recommendations: List[Dict[str, str]] = []

    cgpa = float(student_data.get("cgpa", 0.0))
    attendance = float(student_data.get("attendance", 0.0))
    study_hours = float(student_data.get("study_hours", 0.0))
    projects = int(float(student_data.get("projects_completed", 0)))
    certifications = int(float(student_data.get("certifications", 0)))
    internship = str(student_data.get("internship_experience", "No")).strip().lower()
    category = predicted_category or str(student_data.get("performance_category", "Average"))

    # 1. Low CGPA checks
    if cgpa < 6.0:
        recommendations.append(
            {
                "priority": "High",
                "area": "CGPA Recovery",
                "issue": f"Current CGPA ({cgpa:.2f}/10) is below the core academic benchmark (6.0).",
                "action": (
                    "Schedule weekly faculty office hours, prioritize high-credit core subjects, "
                    "and practice past exam papers to lift semester GPA steadily."
                ),
            }
        )
    elif cgpa < 7.5:
        recommendations.append(
            {
                "priority": "Medium",
                "area": "CGPA Enhancement",
                "issue": f"CGPA ({cgpa:.2f}/10) shows moderate standing with room to reach 8.0+.",
                "action": (
                    "Identify 1-2 lower-scoring courses and form a peer study group for regular "
                    "concept reviews and assignment feedback."
                ),
            }
        )

    # 2. Poor attendance checks
    if attendance < 75.0:
        recommendations.append(
            {
                "priority": "High",
                "area": "Attendance Compliance",
                "issue": f"Attendance ({attendance:.1f}%) is below the standard 75% threshold.",
                "action": (
                    "Commit to attending all upcoming lectures and labs for the next 4 weeks, "
                    "and set daily calendar reminders to avoid unexcused absences."
                ),
            }
        )
    elif attendance < 85.0:
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Attendance Consistency",
                "issue": f"Attendance ({attendance:.1f}%) can be strengthened above 85%.",
                "action": (
                    "Maintain consistent morning class attendance to capture in-class hints, "
                    "lab demonstrations, and continuous assessment marks."
                ),
            }
        )

    # 3. Less study hours checks
    if study_hours < 12.0:
        recommendations.append(
            {
                "priority": "High",
                "area": "Study Routine",
                "issue": f"Weekly self-study ({study_hours:.1f} hrs/wk) is below the recommended 12+ hrs/wk.",
                "action": (
                    "Adopt a structured daily 2-hour focused study block (Pomodoro 50/10) "
                    "outside class hours, adding up to at least 14-16 hours per week."
                ),
            }
        )
    elif study_hours < 18.0:
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Deep-Work Schedule",
                "issue": f"Weekly study time ({study_hours:.1f} hrs/wk) is moderate.",
                "action": (
                    "Add two 90-minute weekend revision sessions dedicated to problem solving "
                    "and summarizing weekly lecture notes."
                ),
            }
        )

    # 4. Fewer completed projects & practical profile checks
    if projects <= 1:
        recommendations.append(
            {
                "priority": "High",
                "area": "Hands-On Projects",
                "issue": f"Only {projects} project(s) completed, limiting practical portfolio strength.",
                "action": (
                    "Build 2 end-to-end mini projects this semester (hosted on GitHub with "
                    "documentation) to bridge classroom concepts with industry skills."
                ),
            }
        )
    elif projects <= 3:
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Portfolio Depth",
                "issue": f"{projects} completed projects form a good start.",
                "action": (
                    "Aim for 1 capstone-level applied project or open-source contribution "
                    "to stand out during internship technical interviews."
                ),
            }
        )

    if certifications == 0 or internship != "yes":
        missing_parts = []
        if internship != "yes":
            missing_parts.append("internship experience")
        if certifications == 0:
            missing_parts.append("industry certifications")
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Career & Internship Readiness",
                "issue": f"Profile currently lacks {' and '.join(missing_parts)}.",
                "action": (
                    "Complete one verified domain certification and apply to summer/virtual "
                    "internships via the Data Alcott Systems placement support portal."
                ),
            }
        )

    # 5. Category-level mentorship guidance
    if category == "Low":
        recommendations.append(
            {
                "priority": "High",
                "area": "Academic Intervention Plan",
                "issue": "Overall performance category is 'Low', indicating high academic risk.",
                "action": (
                    "Enroll in the Student Support mentorship track immediately, pair with a "
                    "senior peer mentor, and review bi-weekly progress checkpoints."
                ),
            }
        )
    elif category == "Average":
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Performance Acceleration",
                "issue": "Overall performance category is 'Average'.",
                "action": (
                    "Target incremental gains (+0.5 CGPA and +5% attendance) over the next term "
                    "to transition firmly into the 'Good' performance tier."
                ),
            }
        )
    elif category == "Good":
        recommendations.append(
            {
                "priority": "Positive",
                "area": "Excellence Pathway",
                "issue": "Strong 'Good' performance standing.",
                "action": (
                    "Maintain current study discipline while taking on leadership in team projects, "
                    "hackathons, or specialized technical certifications to reach 'Excellent'."
                ),
            }
        )
    else:  # Excellent
        recommendations.append(
            {
                "priority": "Positive",
                "area": "Top Performer Track",
                "issue": "Outstanding 'Excellent' performance tier achieved.",
                "action": (
                    "Consider mentoring junior peers, publishing a technical project/paper, or "
                    "targeting advanced research and flagship internship roles."
                ),
            }
        )

    return recommendations
