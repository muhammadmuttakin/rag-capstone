from typing import List, Dict, Optional
from rag.data_loader import get_data_loader
from rag.llm import ask_llm
from rag.prompt_loader import load_prompt
from rag.history import get_history_manager
import json

class RecommendationEngine:
    """Smart course recommendation based on user progress and learning path"""
    
    def __init__(self, user_data_path: str = "data/data.json"):
        self.user_data_path = user_data_path
        self.data_loader = get_data_loader()
        self.user_data = self._load_user_data()
    
    def _load_user_data(self) -> Dict:
        """Load user progress data"""
        try:
            with open(self.user_data_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"User data not found: {self.user_data_path}")
    
    def get_user_learning_path_id(self) -> Optional[int]:
        """Get user's learning path ID from learning_paths.json"""
        user_path_name = self.user_data["user"]["learning_path"]
        for path in self.data_loader.learning_paths:
            if path["learning_path_name"].lower() == user_path_name.lower():
                return path["learning_path_id"]
        return None
    
    def get_completed_courses(self) -> List[str]:
        """Get list of completed course names"""
        return [
            c["course_name"] 
            for c in self.user_data["user"]["courses"] 
            if c["progress"] == 100
        ]
    
    def get_in_progress_courses(self) -> List[Dict]:
        """Get courses currently in progress"""
        return [
            c for c in self.user_data["user"]["courses"] 
            if 0 < c["progress"] < 100
        ]
    
    def get_user_highest_level(self) -> int:
        """Determine user's highest completed level"""
        completed = self.get_completed_courses()
        if not completed:
            return 1
        
        completed_levels = []
        for course_name in completed:
            for course in self.data_loader.courses:
                if course["course_name"] == course_name:
                    completed_levels.append(course["course_level_str"])
                    break
        
        return max(completed_levels) if completed_levels else 1
    
    def get_recommended_courses(
        self, 
        limit: int = 5, 
        include_current_level: bool = True
    ) -> List[Dict]:
        """
        Get recommended courses based on user's progress and learning path
        
        ✅ FIX: Tampilkan semua course yang belum diambil, TANPA filter level
        """
        
        path_id = self.get_user_learning_path_id()
        if not path_id:
            return []
        
        # Get all courses in user's learning path
        path_courses = self.data_loader.get_courses_by_learning_path(path_id)
        
        # Get completed and in-progress course names
        completed_names = self.get_completed_courses()
        in_progress_names = [c["course_name"] for c in self.get_in_progress_courses()]
        
        # ✅ FIX: Filter HANYA yang belum diambil (NO level filter)
        available_courses = [
            c for c in path_courses 
            if c["course_name"] not in completed_names 
            and c["course_name"] not in in_progress_names
        ]
        
        # Sort by level (ascending) - prioritize lower levels
        available_courses.sort(key=lambda x: x["course_level_str"])
        
        # Enrich with metadata
        current_level = self.get_user_highest_level()
        recommendations = []
        
        for course in available_courses[:limit]:
            level_name = self.data_loader.get_level_name(course["course_level_str"])
            recommendations.append({
                "course_id": course["course_id"],
                "course_name": course["course_name"],
                "level_id": course["course_level_str"],
                "level_name": level_name,
                "learning_path_id": course["learning_path_id"],
                "reason": self._generate_reason(course, current_level)
            })
        
        return recommendations
    
    def _generate_reason(self, course: Dict, current_level: int) -> str:
        """Generate reason why this course is recommended"""
        level_id = course["course_level_str"]
        
        if level_id == current_level:
            return "Sesuai dengan level kamu saat ini, cocok untuk memperdalam skill"
        elif level_id == current_level + 1:
            return "Level berikutnya untuk meningkatkan kemampuan kamu"
        elif level_id < current_level:
            return "Untuk melengkapi fondasi atau course yang terlewat"
        else:
            return "Level advanced untuk tantangan lebih lanjut"
    
    def get_learning_strategy(self) -> str:
        """Generate personalized learning strategy"""
        in_progress = self.get_in_progress_courses()
        completed = self.get_completed_courses()
        
        strategy_parts = []
        
        if in_progress:
            strategy_parts.append("**📚 Kelas yang Sedang Berjalan:**")
            for course in in_progress:
                strategy_parts.append(
                    f"- {course['course_name']}: {course['progress']}% "
                    f"({'Hampir selesai! 🎉' if course['progress'] >= 80 else 'Keep going! 💪'})"
                )
        
        if completed:
            strategy_parts.append(f"\n**✅ Sudah Menyelesaikan: {len(completed)} kelas**")
        
        recommendations = self.get_recommended_courses(limit=3)
        if recommendations:
            strategy_parts.append("\n**🎯 Rekomendasi Kelas Berikutnya:**")
            for i, rec in enumerate(recommendations, 1):
                strategy_parts.append(
                    f"{i}. **{rec['course_name']}** ({rec['level_name']})\n"
                    f"   → {rec['reason']}"
                )
        
        return "\n".join(strategy_parts)
    
    def answer_recommendation_query(self, query: str, session_id: str = None) -> str:
        """Answer recommendation-related queries using LLM with conversation history"""
        
        history_context = ""
        if session_id:
            history_manager = get_history_manager()
            history_context = history_manager.get_conversation_context(session_id, last_n=3)
        
        user_name = self.user_data["user"]["name"]
        learning_path = self.user_data["user"]["learning_path"]
        
        # Get recommendations
        recommendations = self.get_recommended_courses(limit=10)  # ✅ Ambil lebih banyak
        strategy = self.get_learning_strategy()
        
        # Build context
        context = f"""
PROFIL USER:
- Nama: {user_name}
- Learning Path: {learning_path}

{strategy}

🎯 DETAIL REKOMENDASI (HANYA SEBUTKAN COURSE DARI LIST INI):
"""
        
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                context += f"""
{i}. Course: {rec['course_name']}
   Level: {rec['level_name']}
   Alasan: {rec['reason']}
"""
            context += "\n⚠️ PENTING: JANGAN sebutkan course lain di luar list di atas!\n"
        else:
            context += "\n(Tidak ada rekomendasi - user sudah menyelesaikan/sedang mengambil semua course)\n"
        
        system_prompt = load_prompt("recommendation")
        
        prompt = f"""
{history_context}

{context}

PERTANYAAN USER:
{query}

JAWABAN (hanya sebutkan course dari DETAIL REKOMENDASI):
"""
        
        return ask_llm(prompt, system_prompt=system_prompt)


# Singleton instance
_recommendation_engine = None

def get_recommendation_engine() -> RecommendationEngine:
    """Get or create RecommendationEngine instance"""
    global _recommendation_engine
    if _recommendation_engine is None:
        _recommendation_engine = RecommendationEngine()
    return _recommendation_engine