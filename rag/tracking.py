import json
from typing import Dict, Any
from rag.llm import ask_llm
from rag.prompt_loader import load_prompt
from rag.history import get_history_manager

class ProgressTracker:
    def __init__(self, data_path: str = "data/data.json"):
        """Initialize progress tracker with user data"""
        self.data_path = data_path
        self.user_data = self._load_data()

    def _load_data(self) -> Dict[str, Any]:
        """Load user progress data from JSON"""
        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON in {self.data_path}")

    def get_progress_context(self) -> str:
        """Build context string from user progress data"""
        user = self.user_data["user"]
        
        # Calculate statistics
        total_courses = len(user["courses"])
        completed_courses = sum(1 for c in user["courses"] if c["progress"] == 100)
        in_progress_courses = [c for c in user["courses"] if 0 < c["progress"] < 100]
        not_started = total_courses - completed_courses - len(in_progress_courses)
        
        # Calculate average progress
        avg_progress = sum(c["progress"] for c in user["courses"]) / total_courses if total_courses > 0 else 0
        
        context = f"""
DATA PROGRESS PENGGUNA:
- Nama: {user['name']}
- Learning Path: {user['learning_path']}

STATISTIK:
- Total Kursus: {total_courses}
- Selesai: {completed_courses} kursus ({completed_courses/total_courses*100:.0f}%)
- Sedang Berjalan: {len(in_progress_courses)} kursus
- Progress Rata-rata: {avg_progress:.0f}%

DETAIL KURSUS:
"""
        
        # Completed courses
        if completed_courses > 0:
            context += "\n✅ KURSUS SELESAI:\n"
            for course in user["courses"]:
                if course['progress'] == 100:
                    context += f"  - {course['course_name']}\n"
        
        # In progress courses
        if in_progress_courses:
            context += "\n⏳ SEDANG BERJALAN:\n"
            for course in in_progress_courses:
                context += f"  - {course['course_name']}: {course['progress']}%\n"
        
        # Not started
        if not_started > 0:
            context += f"\n📋 BELUM DIMULAI: {not_started} kursus\n"
        
        return context

    def answer_tracking_query(self, query: str, session_id: str = None) -> str:
        """Answer progress tracking questions using LLM with conversation history"""
        
        # ✅ FIX 1: Tambahkan history context
        history_context = ""
        if session_id:
            history_manager = get_history_manager()
            history_context = history_manager.get_conversation_context(session_id, last_n=3)
        
        context = self.get_progress_context()
        
        system_prompt = load_prompt("tracking")
        
        # ✅ FIX 2: Masukkan history ke prompt
        prompt = f"""
{history_context}

{context}

PERTANYAAN USER:
{query}

JAWABAN:
"""
        
        return ask_llm(prompt, system_prompt=system_prompt)


# Singleton instance
_tracker = None

def get_tracker() -> ProgressTracker:
    """Get or create ProgressTracker instance"""
    global _tracker
    if _tracker is None:
        _tracker = ProgressTracker()
    return _tracker