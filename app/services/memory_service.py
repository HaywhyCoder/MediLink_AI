import json
import os
import uuid
from datetime import datetime

DB_FILE = "demo_db.json"

class DummyDB:
    def __init__(self):
        self._load()

    def _load(self):
        if os.path.exists(DB_FILE):
            with open(DB_FILE, "r") as f:
                self.data = json.load(f)
        else:
            self.data = {"users": {}, "sessions": {}}

    def _save(self):
        with open(DB_FILE, "w") as f:
            json.dump(self.data, f, indent=2)

    def get_user(self, user_id: str):
        return self.data["users"].get(user_id)

    def create_user(self, user_id: str, name: str = "Guest", medical_data: dict = {}):
        user_id = str(uuid.uuid4())

        self.data["users"][user_id] = {
            "name": name,
            "joined_at": str(datetime.now()),
            "status": "new",
            "medical_profile": medical_data
        }
        self._save()
        return user_id, self.data["users"][user_id]

    def update_user_data(self, user_id: str, data: dict):
        if user_id in self.data["users"]:
            self.data["users"][user_id].update(data)
            self._save()

    def get_history(self, user_id: str):
        return self.data["sessions"].get(user_id, [])

    def add_message(self, user_id: str, role: str, content: str):
        if user_id not in self.data["sessions"]:
            self.data["sessions"][user_id] = []
        self.data["sessions"][user_id].append({"role": role, "content": content})
        self._save()

# Singleton instance
db = DummyDB()